"""Simulator anchors of the December observation-parity check (stdlib only).

Three anchors compare what every reader (D, W, P) shows the model with an expectation formed ONLY from the simulator's
own serialized battle (`Boundary.battle`: the December simulator's `State.serializeBattle`, including its `log`), the
seat requests the simulator sent (`Boundary.requests`) and the stable physical order (`Boundary.physical_species`).
No fold, hook, encoder or engine module is imported (a test enforces it), so an error shared by two readers, or by all
three, still shows as an anchor failure. Which cells exist, and how a cell that is not compared is classified, is
decided by the frozen predicates in `a2_applicability.py` / `a2_applicability_v2.py`; this module emits exactly those
cells (plus failure rows).

S-PP (extension 1 item 7; design v2 §3, §8):
  - `S-PP.effective`: maxpp - pp of the simulator's base slot against each reader's implied expenditure
    min(charged_uses, maxpp) (carry field `used`), its model-visible fraction column (float32 pp/maxpp) and exact
    binary validity bit (model fields `fraction`/`valid` across all 16 move buckets). An invalid candidate bucket
    (`raw_valid == 0.0`) is preserved and validated for encoding, never treated as a revealed move.
  - `S-PP.raw`: the cumulative prescribed raw charge against each reader's `charged_uses` (carry field `used`).
  - `S-PP.own_fraction`: the request's pp/maxpp against MOVE_PP_FRACTION on action lanes 13..16 (model field `fraction`).

S-ITEM (opponent role):
  - `S-ITEM.possession`: split at field level into carry `present` (not item_removed) and model `held_col` (ITEM_HELD);
  - `S-ITEM.removed`: carry `removed` (item_removed);
  - `S-ITEM.knocked`: carry `knocked` (knocked_mark ONLY, by capability);
  - `S-ITEM.revealed`: carry `revealed` (shown_item).

S-SLEEP:
  - `S-SLEEP.raw`: carry `counters` (count, skipped, rest);
  - `S-SLEEP.normalized`: model `value` (SLEEP_TURNS, REST_SLEEP, WAKE_KNOWN) + case-level hidden-timer leak check.

S-STATUS (amendment v2 §D):
  - `S-STATUS.token`: model `label` (PR only), decoded from each reader's emitted CATEGORY_SECONDARY id; OOV, absent or
    non-`status:` fails (never read as `none`); fainted own cleared, fainted opponent retains pre-faint status.
  - `S-STATUS.carry`: carry `status` (PR, PW, NT; {D, W} at NT), gated on `history.seen` for BOTH roles, compared
    against each reader's actual retained public status (retaining pre-faint status through a faint on both sides),
    never against a request-completed value.

Standing gaps (A2-TOOLING-DESIGN-v2-ADDENDA item 1):
  `STANDING_GAPS` is the closed table mapping each of the four deferred Part-1 reader gaps to the v4 token/column cells
  and anchor fields each reader feeds at the frozen tree. `standing_gaps_for_diff` and `standing_gaps_for_anchor` tag
  matching findings with the gap name(s); findings are never waived.
"""
import math
import struct

from . import a2_applicability as app
from . import a2_applicability_v2 as app_v2
from . import a2_records as records
from .a2_applicability import move_key, toid, attr

ANCHORS = app_v2.ANCHORS
STATUSES = app.STATUSES
STATUS_LABELS = frozenset(('none', 'slp', 'par', 'brn', 'psn', 'tox', 'frz'))
MOVE_BUCKET_COUNT = 16
CORRUPTIONS = ('timer_off_by_one', 'no_clamp', 'possession_from_shown', 'swap_physical', 'swap_seat')
MUST_PRESSURE = frozenset(('imprison', 'snatch', 'spikes'))   # Gen 3 moves with flags.mustpressure (data/moves.ts)
SELF_TARGETS = frozenset(('self', 'allies', 'allySide', 'allyTeam', 'adjacentAlly', 'adjacentAllyOrSelf'))
SPREAD_TARGETS = frozenset(('all', 'allAdjacent', 'allAdjacentFoes'))

# ---------------------------------------------------------------------------------------------------------------
# Closed standing-gaps table (A2-TOOLING-DESIGN-v2-ADDENDA item 1, derived from code at 8f8f7790).
# Every cell uses v4 physical numeric/categorical column indices (showdown.py V4_NUMERIC_LAYOUT_GROUPS).
# Matching findings are TAGGED with the gap name(s) and NEVER waived.

_OPP_BELIEF_NUMERIC_COLS = (
    (26, 'WAKE_KNOWN'),
    (43, 'CANDIDATE_SET_COUNT'),
    (44, 'UNCERTAINTY'),
    (45, 'POSSIBLE_ABILITY_COUNT'),
    (46, 'POSSIBLE_ITEM_COUNT'),
    (47, 'POSSIBLE_MOVE_COUNT'),
    (48, 'REVEALED_ABILITY'),
    *((c, f'EXPECTED_STAT_{c}') for c in range(53, 63)),
    *((c, f'OPP_MOVE_PP_{c - 63}') for c in range(63, 79)),
    *((c, f'OPP_MOVE_PP_VALID_{c - 79}') for c in range(79, 95)),
)
_OPP_BELIEF_CATEGORICAL_COLS = (
    *((c, f'BELIEF_ABILITY_{c - 9}') for c in range(9, 11)),
    *((c, f'BELIEF_ITEM_{c - 11}') for c in range(11, 17)),
    *((c, f'BELIEF_MOVE_{c - 17}') for c in range(17, 33)),
)
_FIELD_HAZARD_EXPECTED_COLS = (
    (117, 'SELF_HAZARD_EXPECTED'),
    (118, 'OPP_HAZARD_EXPECTED'),
)
_OPP_BELIEF_CELLS = (
    tuple(('opponent', 'numeric', c) for c, _ in _OPP_BELIEF_NUMERIC_COLS)
    + tuple(('opponent', 'categorical', c) for c, _ in _OPP_BELIEF_CATEGORICAL_COLS)
    + tuple(('field', 'numeric', c) for c, _ in _FIELD_HAZARD_EXPECTED_COLS)
)
_TAIL_CELLS = tuple(('tail', 'numeric', c) for c in range(132))
_OWN_PP_CELLS = (
    tuple(('own', 'numeric', c) for c in range(63, 79))
    + tuple(('own', 'numeric', c) for c in range(79, 95))
)

STANDING_GAPS = {
    'gap_public_abilities_transform_pressure': {
        'source': 'gpu_engine/public_abilities.py:167-169,205',
        'readers': ('W',),
        'summary': 'W public_abilities.transform retains stale state.running when donor ability is unknown; '
                   'arrive retains inactive running overrides; move_context reads running-else-original for '
                   'Pressure PP charges (public_context.py:604-618) and borrowing suppresses ability inference '
                   '(public_belief_lifecycle.py:165, public_mudshot.py:139, public_switch_evidence.py:213).',
        'cells': _OPP_BELIEF_CELLS + _TAIL_CELLS,
        'anchor_fields': (
            ('S-PP.effective', 'opponent', 'used', None),
            ('S-PP.effective', 'opponent', 'fraction', None),
            ('S-PP.raw', 'opponent', 'used', None),
            ('S-SLEEP.normalized', 'opponent', 'value', 'WAKE_KNOWN'),
        ),
    },
    'gap_belief_running_ability_pressure': {
        'source': 'src/pokezero/belief.py:688-695,1680-1685,1720-1726,1785-1786 (addenda part-1 lines 661-665,1653,1694,1737)',
        'readers': ('P',),
        'summary': 'P PublicBattleBeliefEngine retains stale _running_ability on unknown-donor Transform and across '
                   'inactive stints until return; _charge_move_use and _charge_called_pressure_pp read it for '
                   'Pressure PP charges (showdown.py:7178-7192) and lines 912,1097-1101,2058,2166,2226 read it '
                   'for ability-inference suppression. P emits tokens 0-22 only (no posterior tail).',
        'cells': _OPP_BELIEF_CELLS,
        'anchor_fields': (
            ('S-PP.effective', 'opponent', 'used', None),
            ('S-PP.effective', 'opponent', 'fraction', None),
            ('S-PP.raw', 'opponent', 'used', None),
            ('S-SLEEP.normalized', 'opponent', 'value', 'WAKE_KNOWN'),
        ),
    },
    'gap_own_moves_field_abilities': {
        'source': 'src/pokezero/own_moves.py:146-168 (FieldAbilities)',
        'readers': ('W', 'P'),
        'summary': 'own_moves.FieldAbilities omits Trace donor attribution, 3-field -endability handling, and '
                   'foe-faint clearing of foe_ability; feeds OwnMoveHistory._update_pp (:309-335) -> W '
                   'private_self_moves.py:144-208 and P local_showdown.py:2068-2085 / showdown.py:7103-7147. '
                   'D reads engine state own[pp] directly (engine_device_observation.py:581-596).',
        'cells': _OWN_PP_CELLS,
        'anchor_fields': (
            ('S-PP.effective', 'own', 'fraction', None),
            ('S-PP.effective', 'own', 'valid', None),
        ),
    },
    'gap_legacy_truant_proxy': {
        'source': 'src/pokezero/engine_search.py:8688-8692 (_truant_loaf_slots)',
        'readers': (),
        'summary': 'Legacy search-only Truant loaf proxy (engine_search.py:5072, informed_policy.py:150); gated off '
                   'under December clock_and_volatile (:8683-8684) and excluded from every A2 observation reader '
                   '(D, W, P) and scoring entry point.',
        'cells': (),
        'anchor_fields': (),
    },
}


def _diff_role(token):
    if token is None:
        return None
    t = int(token)
    if t == 0:
        return 'field'
    if 1 <= t <= 6:
        return 'own'
    if 7 <= t <= 12:
        return 'opponent'
    if 23 <= t <= 28:
        return 'tail'
    return None


def standing_gaps_for_diff(diff, *, readers=None):
    """Sorted tuple of standing-gap names whose reader set and cell set cover a D/W or P/W diff entry.
    Tagging only — never waives a finding."""
    role = _diff_role(diff.get('token'))
    kind = {'numeric_features': 'numeric', 'categorical_ids': 'categorical'}.get(diff.get('field'))
    col = diff.get('column')
    if role is None or kind is None or col is None:
        return ()
    coord = (role, kind, int(col))
    pair = diff.get('view_pair')
    active = set(readers) if readers is not None else (
        {'P', 'W'} if pair == 'PW' else {'D', 'W'} if pair == 'DW' else {'D', 'W', 'P'})
    out = []
    for name, spec in STANDING_GAPS.items():
        if active & set(spec['readers']) and coord in spec['cells']:
            out.append(name)
    return tuple(sorted(out))


def standing_gaps_for_anchor(row):
    """Sorted tuple of standing-gap names whose reader set and anchor fields cover a failed anchor row.
    Tagging only — never waives a finding."""
    if row.get('status') != 'fail':
        return ()
    anchor = row.get('anchor')
    role = row.get('role')
    key = row.get('key')
    fields = set(row.get('fields') or ())
    failed = set(row.get('failed') or row.get('readers') or ())
    out = []
    for name, spec in STANDING_GAPS.items():
        if not (failed & set(spec['readers'])):
            continue
        for ga, gr, gf, gk in spec['anchor_fields']:
            if ga != anchor or gr != role:
                continue
            if gk is not None and gk != key:
                continue
            if not fields or gf in fields:
                out.append(name)
                break
    return tuple(sorted(out))


def _binary_valid(raw_valid):
    """Exact binary validity before any bool conversion: True for 1.0, False for 0.0, None otherwise."""
    if isinstance(raw_valid, bool) or not isinstance(raw_valid, (int, float)) or not math.isfinite(raw_valid):
        return None
    if raw_valid == 1.0:
        return True
    if raw_valid == 0.0:
        return False
    return None


def _decode_status_token(st):
    """Strictly decode a reader's emitted CATEGORY_SECONDARY status token.
    Returns (ok, status_value_or_None): OOV, absent, id<=0, or non-'status:<valid>' label fails."""
    if not isinstance(st, dict):
        return False, None
    cid = st.get('id')
    label = st.get('label')
    if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
        return False, None
    if not isinstance(label, str) or not label.startswith('status:'):
        return False, None
    val = label[len('status:'):]
    if val not in STATUS_LABELS:
        return False, None
    return True, ('' if val == 'none' else val)


def fainted(m):
    return bool(m.raw.get('fainted')) or m.status == 'fnt'


def f32(value):
    """The float32 value of a number (bitwise column comparison); None stays None."""
    if value is None:
        return None
    return struct.unpack('<f', struct.pack('<f', float(value)))[0]


def _bucket_lookup(f, mk):
    """Look up move `mk` in `f.move_buckets` (all 16 raw buckets).
    Returns (fraction, valid_bool_or_None, error_reason_or_None).
    - Requires exact binary validity (0.0 or 1.0) before any bool conversion.
    - Duplicate valid buckets for `mk` return error 'DUPLICATE_VALID_MOVE_BUCKET'.
    - An invalid candidate (raw_valid == 0.0) returns valid=False (never treated as revealed)."""
    buckets = f.move_buckets
    if not isinstance(buckets, (list, tuple)) or len(buckets) != MOVE_BUCKET_COUNT:
        return None, None, 'BAD_MOVE_BUCKETS'
    hits = []
    for b in buckets:
        if not isinstance(b, dict):
            return None, None, 'BAD_MOVE_BUCKETS'
        label = b.get('label') or ''
        if label.startswith(('belief:possible_move:', 'move:')) and move_key(label.rsplit(':', 1)[-1]) == mk:
            hits.append(b)
    if not hits:
        return None, None, None
    bad = [b for b in hits if _binary_valid(b.get('raw_valid')) is None]
    if bad:
        return f32(bad[0].get('fraction')), None, 'NON_BINARY_PP_VALID'
    valids = [b for b in hits if _binary_valid(b.get('raw_valid')) is True]
    if len(valids) > 1:
        return None, None, 'DUPLICATE_VALID_MOVE_BUCKET'
    if len(valids) == 1:
        return f32(valids[0].get('fraction')), True, None
    # Only invalid candidate bucket(s) present (raw_valid == 0.0): never a revealed move.
    return f32(hits[0].get('fraction')), False, None


class AnchorTracker:
    """One per case (bridge pair or witness case): `observe` once per boundary in step order, `finish` once."""

    def __init__(self, case, manifest=None, *, capabilities=None, source='witness', fault=None, source_tree=None,
                 corrupt=None, own_pp_readers=None, route_readers=None, use_v2=False):
        if corrupt is not None and corrupt not in CORRUPTIONS:
            raise ValueError(f'unknown corruption {corrupt!r}')
        if capabilities is None:
            raise ValueError('the reader capability manifest is required')
        if own_pp_readers is None:
            if manifest is None:
                raise ValueError('the frozen manifest (or an explicit own_pp_readers) is required')
            own_pp_readers = app.own_pp_readers_from(manifest)
        self.own_pp_readers = tuple(own_pp_readers)
        self.route_readers = tuple(route_readers) if route_readers is not None else records.READERS
        self.use_v2 = bool(use_v2)
        self.case, self.manifest, self.capabilities, self.source = case, manifest, capabilities, source
        self.fault, self.source_tree, self.corrupt = fault, source_tree, corrupt
        self.history = app.History()
        self._prev = None
        self._sleep = {}             # (side, physical) -> sleep episode
        self._last_status = {}       # (side, physical) -> its status at the last moment it was alive
        self._status_cursor = 0      # the simulator log read so far for status events
        self._raw = {}               # (side, physical, move) -> cumulative raw charge, None once undetermined
        self._leak = {}
        self.identity_failures = 0
        self.stats = {}              # counts of the simulator events the identities were checked on (receipts)

    # ------------------------------------------------------------------ entry points
    def observe(self, b, *, kinds=None):
        mons, events = self.history.update(b)
        log = b.battle.get('log') or []
        self._follow_status(log[self._status_cursor:], mons)
        self._status_cursor = len(log)
        rows = []
        rows += self._update_sleep(b, events, mons)
        rows += self._update_pp(b, events, mons)
        v2 = kinds is not None or self.use_v2
        if v2:
            if kinds is None:
                if app.is_terminal(b):
                    kinds = ('NT', 'NT')
                else:
                    reqs = b.requests or (None, None)
                    kinds = tuple('PR' if records.sim_seat(reqs[s])[0] else 'PW' for s in (0, 1))
            cell_list = app_v2.cells(self.history, b, self.capabilities, self.own_pp_readers, kinds, self.route_readers)
        else:
            cell_list = app.cells(self.history, b, self.capabilities, self.own_pp_readers, self.route_readers)
        for cell in cell_list:
            rows += self._cell_rows(b, mons, cell)
        rows += self._reader_extra_rows(b, mons, kinds=kinds if v2 else None)
        for side_mons in mons:
            for m in side_mons:
                if not fainted(m):
                    self._last_status[(m.side, m.physical)] = m.status or ''
        self._prev = mons
        return rows

    def _follow_status(self, lines, mons):
        """A member's last status while alive follows the simulator's own status events between boundaries: its
        arrival condition, then each -status, -curestatus and -cureteam, up to its faint. A member poisoned mid-turn
        that faints to the poison before the next boundary is held at that status (the fainted-member rule), as the
        readers' public rule holds it."""
        names = [{m.name: m for m in mons[s]} for s in range(2)]
        fainted_now = set()
        for parts, _ in app.step_lines(lines, with_visibility=True):
            if len(parts) < 3:
                continue
            kind, args = parts[1], parts[2:]
            if kind == '-cureteam':
                found = app.ident(args[0])
                if found:
                    s = found[0]
                    for m in mons[s]:
                        key = (s, m.physical)
                        if key not in fainted_now and not fainted(m):
                            self._last_status[key] = ''
                continue
            found = app.ident(args[0])
            m = names[found[0]].get(found[1]) if found else None
            if m is None:
                continue
            key = (m.side, m.physical)
            if kind == 'faint':
                fainted_now.add(key)
                continue
            if key in fainted_now:
                continue
            if kind in ('switch', 'drag', 'replace') and len(args) > 2:
                tokens = args[2].split()
                self._last_status[key] = tokens[1] if len(tokens) > 1 and tokens[1] != 'fnt' else ''
            elif kind == '-status' and len(args) > 1:
                self._last_status[key] = args[1]
            elif kind == '-curestatus':
                self._last_status[key] = ''

    def finish(self):
        rows = []
        for (reader, role, column, key), values in sorted(self._leak.items(), key=lambda kv: repr(kv[0])):
            if len(values) > 1:
                rows.append(self._row(None, None, None, None, 'S-SLEEP.normalized', f'leak:{role}:{column}:{key}',
                    expected='one value per public key', values={reader: sorted(values)}, status='fail',
                    reason='HIDDEN_TIMER_LEAK', failed=[reader], readers=[reader]))
        return rows

    # ------------------------------------------------------------------ the expected-value source (corruptible)
    def _src(self, mons, side, physical):
        if self.corrupt == 'swap_seat':
            side = 1 - side
        if self.corrupt == 'swap_physical' and physical in (0, 1):
            physical = 1 - physical
        return mons[side][physical % len(mons[side])]

    # ------------------------------------------------------------------ S-SLEEP state
    def _update_sleep(self, b, events, mons):
        rows = []
        prev = self._prev
        for side in range(2):
            for m in mons[side]:
                key = (side, m.physical)
                ep = self._sleep.get(key)
                old = prev[side][m.physical] if prev is not None else None
                u = 2 if (old.ability if old is not None else m.ability) == 'earlybird' else 1
                was_active = old.active if old is not None else False
                step = dict(attempts=0, refund=0, new=False)
                pending = False
                for ev in (e for e in events if len(e) > 1 and e[1] is m):
                    if pending:
                        pending = False
                        if ep is not None:
                            usable = ev[0] == 'move' and attr(ev[4], '[from]') is None
                            ep['skipped'] = ep['skipped'] + 1 if usable else 0
                    if ev[0] == 'status_slp':
                        ep = dict(rest=ev[2], attempts=0, refunded=0, skipped=0, initial=None, time=None)
                        step = dict(attempts=0, refund=0, new=True)
                    elif ev[0] == 'cant_slp' and ep is not None:
                        ep['attempts'] += 1
                        step['attempts'] += 1
                        pending = True
                    elif ev[0] == 'cure_slp':
                        ep = None
                    elif ev[0] == 'faint' and ep is not None:
                        ep['fainted'] = True       # held at its pre-faint value from here on (fainted-member rule)
                if pending and ep is not None:
                    ep['skipped'] = 0      # blocked with no sleep-usable move after it (conditions.ts:39)
                if was_active and not m.active and m.status == 'slp' and ep is not None:
                    step['refund'] = ep['skipped']             # the departure refund (conditions.ts:20-23)
                    self._count('sleep_departures_asleep')
                    if ep['skipped']:
                        self._count('sleep_departure_refunds')
                    ep['refunded'] += ep['skipped']
                    ep['skipped'] = 0
                if ep is not None and ep.get('frozen'):
                    self._sleep[key] = ep          # frozen at the faint: statusState is stale after it, no further checks
                    continue
                if m.status != 'slp' and not (ep is not None and ep.get('fainted')):
                    self._sleep.pop(key, None)
                    continue
                state = m.get('statusState') or {}
                time, skipped = state.get('time'), state.get('skippedTime', 0) or 0
                problems = []
                if ep is None:
                    problems.append('asleep in the simulator with no -status slp line in this case')
                    ep = dict(rest=m.rest_sleep, attempts=0, refunded=0, skipped=skipped, initial=time, time=time)
                elif step['new']:
                    self._count('sleep_episodes_rest' if ep['rest'] else 'sleep_episodes_induced')
                    if step['attempts']:
                        self._count('sleep_attempts_in_application_step')
                    initial = time + u * step['attempts'] - step['refund'] if isinstance(time, int) else None
                    ep['initial'] = initial
                    rest_now = state.get('startTime') == 3      # read from statusState: valid on the faint turn too
                    if ep['rest'] != rest_now:
                        problems.append(f'Rest origin on the log {ep["rest"]} but startTime {state.get("startTime")!r}')
                    if ep['rest'] and initial != 3:
                        problems.append(f'Rest initial timer {initial!r} != 3')
                    if not ep['rest'] and (initial is None or not 2 <= initial <= 5):
                        problems.append(f'induced initial timer {initial!r} outside 2..5')
                else:
                    self._count('sleep_timer_deltas_checked')
                    if u == 2 and step['attempts']:
                        self._count('sleep_early_bird_attempts')
                    expected_time = ep['time'] - u * step['attempts'] + step['refund']
                    if time != expected_time:
                        problems.append(f'time {time!r} != {ep["time"]} - {u}x{step["attempts"]} + {step["refund"]}')
                if skipped != ep['skipped']:
                    problems.append(f'skippedTime {skipped!r} != counted {ep["skipped"]}')
                ep['time'] = time
                if ep.get('fainted'):
                    ep['frozen'] = True            # the faint-turn delta (same-turn attempts, application) checked above
                self._sleep[key] = ep
                for p in problems:
                    self.identity_failures += 1
                    rows.append(self._row(b, None, side, m.physical, 'S-SLEEP.raw', 'identity:timer', expected=p,
                        values={}, status='fail', reason='ANCHOR_IDENTITY', failed=[], readers=[]))
        return rows

    def _sleep_expected(self, m):
        ep = self._sleep.get((m.side, m.physical))
        if ep is None or (m.status != 'slp' and not ep.get('fainted')):
            return None
        count = ep['attempts'] - ep['refunded']
        if self.corrupt == 'timer_off_by_one' and ep['attempts']:
            count += 1
        remaining = ep['time'] if ep.get('fainted') else (m.get('statusState') or {}).get('time')
        return dict(count=count, skipped=ep['skipped'], rest=bool(ep['rest']), remaining=remaining)

    # ------------------------------------------------------------------ S-PP state
    def _pressure_extra(self, user, move, target, parts, mons, active_now, slot_targets):
        """(extra, determinate): the Pressure PP of one declaration."""
        if '[notarget]' in parts:
            return 0, True
        foe = active_now[1 - user.side]
        if foe is None:
            return 0, True
        post = mons[foe.side][foe.physical]
        hits_foe = target is not None and (target.side, target.physical) == (foe.side, foe.physical)
        if target is None and '[still]' in parts:
            # sim/battle.ts:3206-3210: a move with no animation has its logged target blanked; the move was still
            # aimed at its chosen target (the one foe in singles; a fainted target is [notarget], handled above)
            hits_foe = True
        ability = post.get('ability') if post.active else post.get('baseAbility')
        if toid(ability) != 'pressure':
            return 0, True       # no Pressure holder can be among the pressure targets
        if move in MUST_PRESSURE:
            return (1 if (post.get('hp') or 0) > 0 else 0), True
        if move == 'curse':
            ghost = 'ghost' in [toid(t) for t in (user.get('types') or [])]
            return (1 if ghost and hits_foe else 0), True
        tgt = slot_targets.get(move)
        if tgt is None:
            if target is not None and target.side == user.side:
                return 0, True
            return 0, False
        if tgt in SELF_TARGETS or tgt == 'foeSide':
            return 0, True
        if tgt in SPREAD_TARGETS:
            return 1, True
        return (1 if hits_foe else 0), True

    def _update_pp(self, b, events, mons):
        rows = []
        prev = self._prev
        if prev is None:
            for side in range(2):
                for m in mons[side]:
                    for ms in m.slots()[0]:
                        self._raw[(side, m.physical, move_key(ms.get('id')))] = (ms.get('maxpp') or 0) - (ms.get('pp') or 0)
            return rows
        active_now = [next((m for m in prev[s] if m.active), None) for s in range(2)]
        transformed = {(m.side, m.physical): bool(m.get('transformed')) for s in range(2) for m in prev[s]}
        rule, determinate, touched = {}, {}, set()
        for ev in events:
            if ev[0] == 'arrive':
                old = active_now[ev[1].side]
                if old is not None:
                    transformed[(old.side, old.physical)] = False
                active_now[ev[1].side] = ev[1]
            elif ev[0] == 'transform':
                transformed[(ev[1].side, ev[1].physical)] = True
            elif ev[0] == 'pp_event':
                if ev[1] is not None:
                    touched.add((ev[1].side, ev[1].physical, ev[2]))
            elif ev[0] == 'move':
                user, move, target, parts = ev[1], ev[2], ev[3], ev[4]
                if move == 'struggle' or transformed.get((user.side, user.physical)):
                    continue        # Struggle has no slot; a transformed user charges its copies (excluded)
                source = attr(parts, '[from]')
                copied_before = prev[user.side][user.physical].slots()[1]
                slot_targets = {move_key(ms.get('id')): ms.get('target')
                                for ms in (user.get('baseMoveSlots') or []) + (user.get('moveSlots') or [])}
                if source is None:
                    charge_to, base = move, 1
                elif 'move:' in source:
                    charge_to, base = move_key(source.split('move:', 1)[1]), 0
                elif toid(source) == 'pursuit':
                    charge_to, base = move, 1
                else:
                    continue        # [from]lockedmove, a reflected move: no charge (battle-actions.ts:336-345)
                if charge_to in copied_before:
                    continue
                extra, det = 0, True
                if source is None or 'move:' in source:
                    extra, det = self._pressure_extra(user, move, target, parts, mons, active_now, slot_targets)
                k = (user.side, user.physical, charge_to)
                rule[k] = rule.get(k, 0) + base + extra
                determinate[k] = determinate.get(k, True) and det
        for side in range(2):
            for m in mons[side]:
                base_old = {move_key(ms.get('id')): ms for ms in prev[side][m.physical].slots()[0]}
                for ms in m.slots()[0]:
                    mk = move_key(ms.get('id'))
                    k = (side, m.physical, mk)
                    before = base_old.get(mk)
                    if before is None:
                        self._raw.setdefault(k, 0)
                        continue
                    delta = (before.get('pp') or 0) - (ms.get('pp') or 0)
                    after = ms.get('pp') or 0
                    charge, det = rule.get(k, 0), determinate.get(k, True)
                    nonuse = (side, m.physical, mk) in touched or (side, m.physical, None) in touched
                    if self.corrupt == 'no_clamp':
                        step_raw = delta
                    elif nonuse:
                        step_raw = charge if det else None
                    elif after > 0:
                        step_raw = delta
                        if det and (charge or delta):
                            self._count('pp_rule_checked_unclamped')
                        if det and charge != delta:
                            rows.append(self._rule_failure(b, side, m.physical, mk, charge, delta))
                    else:
                        if charge > delta or not det:
                            self._count('pp_clamp_steps')
                        if det and charge < delta:
                            rows.append(self._rule_failure(b, side, m.physical, mk, charge, delta))
                        step_raw = max(charge, delta) if det else None
                    if delta < 0 and not nonuse:
                        rows.append(self._rule_failure(b, side, m.physical, mk, charge, delta))
                    cur = self._raw.get(k, 0)
                    self._raw[k] = None if cur is None or step_raw is None else cur + step_raw
        return rows

    def _writes_valid(self, role, reader):
        """Whether the frozen manifest writes the PP validity column for this role and reader (then a missing validity
        fails). Without a manifest (unit fixtures only) validity is checked when present."""
        if self.manifest is None:
            return False
        return bool(self.manifest.writes(role, 'numeric', 'OPP_MOVE_PP_VALID_OFFSET', reader))

    @staticmethod
    def _valid_ok(valid, required):
        if valid is None:
            return not required
        return valid is True

    def _count(self, name):
        self.stats[name] = self.stats.get(name, 0) + 1

    def _rule_failure(self, b, side, physical, move, charge, delta):
        self.identity_failures += 1
        return self._row(b, None, side, physical, 'S-PP.raw', f'identity:move:{move}',
            expected={'rule_charge': charge, 'simulator_delta': delta}, values={}, status='fail',
            reason='ANCHOR_RULE_SELF_CHECK', failed=[], readers=[])

    # ------------------------------------------------------------------ rows
    def _facts(self, b, observer, role, physical, covers):
        """{reader: MonFacts or None} for the covered readers; absent/refused readers are listed in `refused`."""
        out, refused = {}, []
        for reader in covers:
            pf = (b.facts or {}).get(reader, (None, None))[observer]
            if pf is None or pf.refusal is not None:
                refused.append(reader)
                continue
            out[reader] = (pf.own if role == 'own' else pf.opponent)[physical]
        return out, refused

    @staticmethod
    def _is_model_cell(cell):
        fields = set(cell.get('fields') or ())
        if not fields:
            return False
        model = set(app_v2.MODEL_FIELDS.get((cell['anchor'], cell['role']), ()))
        return bool(model) and fields <= model

    def _cell_rows(self, b, mons, cell):
        observer, side, physical, role = cell['observer'], cell['side'], cell['physical'], cell['role']
        anchor, key, cls, covers = cell['anchor'], cell['key'], cell['classification'], cell['readers']
        is_v2 = 'fields' in cell
        if anchor == 'S-PP.own_fraction':
            return [self._own_fraction_row(b, mons, cell)]
        facts, refused = self._facts(b, observer, role, physical, covers)
        src = self._src(mons, side, physical)
        mf_species = {r: f.species for r, f in facts.items() if f is not None}
        wrong_mon = [r for r, s in mf_species.items() if toid(s) != toid(physical_name(b, side, physical))]
        if anchor in ('S-PP.effective', 'S-PP.raw'):
            row = self._pp_row(b, cell, src, facts)
        elif anchor == 'S-SLEEP.raw':
            row = self._sleep_raw_row(b, cell, src, facts)
        elif anchor == 'S-SLEEP.normalized':
            row = self._sleep_column_row(b, cell, src, facts)
        elif anchor == 'S-STATUS.token':
            row = self._status_token_row(b, cell, src, facts)
        elif anchor == 'S-STATUS.carry':
            row = self._status_carry_row(b, cell, src, facts)
        else:
            row = self._item_row(b, cell, src, facts)
        if is_v2:
            row['fields'] = list(cell['fields'])
        if wrong_mon:
            row['failed'] = sorted(set(row['failed']) | set(wrong_mon))
            row['status'], row['reason'] = 'fail', 'READER_IDENTITY'
        if cls == app.ANCHORED and (self._is_model_cell(cell) or (not is_v2 and anchor in (
                'S-SLEEP.normalized', 'S-STATUS.token'))):
            amb = [r for r, f in facts.items() if f is not None and getattr(f, 'token_ambiguous', False)]
            if amb:
                row['failed'] = sorted(set(row['failed']) | set(amb))
                row['status'] = 'fail'
                if row['reason'] in (None, 'MISMATCH'):
                    row['reason'] = 'AMBIGUOUS_TOKEN_MAPPING'
        if refused:
            row['refused'] = sorted(refused)
            if is_v2 and cls == app.ANCHORED:
                # Amendment §A and §G: a reader's absence or refusal at an anchored PR/PW/NT cell FAILS.
                row['failed'] = sorted(set(row['failed']) | set(refused))
                row['status'] = 'fail'
                if row['reason'] is None:
                    row['reason'] = 'READER_ABSENT_OR_REFUSED'
        return [row]

    def _status_token_row(self, b, cell, m, facts):
        """S-STATUS.token (model, PR only): emitted secondary categorical status decoded per reader.
        Alive: simulator status. Fainted: own cleared (''), opponent retains pre-faint status.
        OOV, absent or a non-'status:*' label FAILS and is never read as 'none'."""
        is_v2 = 'fields' in cell
        if cell['classification'] != app.ANCHORED:
            values = {r: (None if f is None else f.status_token) for r, f in facts.items()}
            return self._classified(b, cell, values)
        if fainted(m):
            held = 'slp' if self.history.frozen_rest(m) is not None else self._last_status.get((m.side, m.physical), '')
            expected = '' if cell['role'] == 'own' else held
        else:
            expected = m.status or ''
        values, failed, bad_token = {}, [], []
        for r, f in facts.items():
            if f is None:
                values[r] = None
                failed.append(r)
                continue
            use_token = is_v2 or f.status_token is not None or f.move_buckets is not None
            if use_token:
                ok, decoded = _decode_status_token(f.status_token)
                values[r] = f.status_token if not ok else decoded
                if not ok:
                    failed.append(r)
                    bad_token.append(r)
                elif decoded != expected:
                    failed.append(r)
            else:
                # Legacy v1 fixture compatibility (no status_token emitted on v1 hand-built MonFacts).
                val = f.status or ''
                values[r] = val
                if val != expected:
                    failed.append(r)
        reason = None
        if failed:
            if all(facts.get(r) is None for r in failed):
                reason = 'READER_MISSING_MON'
            elif bad_token and len(bad_token) == len(failed):
                reason = 'INVALID_STATUS_TOKEN'
            else:
                reason = 'MISMATCH'
        return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                         expected=expected, values=values, status='fail' if failed else 'ok', reason=reason,
                         failed=failed, readers=cell['readers'])

    def _status_carry_row(self, b, cell, m, facts):
        """S-STATUS.carry (carry; PR, PW, NT): each reader's retained public status carry (never request-completed).
        Gated on history.seen for BOTH roles; seen fainted members expect their pre-faint public status on both sides."""
        if cell['classification'] != app.ANCHORED:
            values = {r: (None if f is None or not getattr(f, 'carry_present', True) else (f.status or ''))
                      for r, f in facts.items()}
            return self._classified(b, cell, values)
        if fainted(m):
            expected = 'slp' if self.history.frozen_rest(m) is not None else self._last_status.get((m.side, m.physical), '')
        else:
            expected = m.status or ''
        values, failed = {}, []
        for r, f in facts.items():
            if f is None or not getattr(f, 'carry_present', True):
                values[r] = None
                failed.append(r)
            else:
                val = f.status or ''
                values[r] = val
                if val != expected:
                    failed.append(r)
        reason = None
        if failed:
            reason = ('READER_MISSING_MON'
                      if all(facts.get(r) is None or not getattr(facts.get(r), 'carry_present', True) for r in failed)
                      else 'MISMATCH')
        return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                         expected=expected, values=values, status='fail' if failed else 'ok', reason=reason,
                         failed=failed, readers=cell['readers'])

    def _sleep_raw_row(self, b, cell, m, facts):
        """(count, skipped, rest) against each reader's carry. The expected dict also carries the simulator's hidden
        quantities for the authored-fact check (never model-visible): sleep.timer = statusState.time now,
        sleep.initial, sleep.attempts and sleep.units = initial - time (net timer units consumed)."""
        is_v2 = 'fields' in cell
        values = {r: (None if f is None or (is_v2 and not getattr(f, 'carry_present', True))
                      else {'count': int(f.sleep_raw[0]), 'skipped': int(f.sleep_raw[1]),
                            'rest': bool(f.sleep_raw[2])}) for r, f in facts.items()}
        exp = self._sleep_expected(m)
        if exp is None:
            return self._compare(b, cell, None, values, facts)
        ep = self._sleep.get((m.side, m.physical))
        public = {'count': exp['count'], 'skipped': exp['skipped'], 'rest': exp['rest']}
        expected = dict(public, **{'sleep.timer': exp['remaining'], 'sleep.initial': ep['initial'],
                                   'sleep.attempts': ep['attempts'],
                                   'sleep.units': None if ep['initial'] is None or exp['remaining'] is None
                                   else ep['initial'] - exp['remaining']})
        failed = [r for r, v in values.items() if v != public]
        reason = None
        if failed:
            reason = 'READER_MISSING_MON' if all(values[r] is None for r in failed) else 'MISMATCH'
        return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
            expected=expected, values=values, status='fail' if failed else 'ok', reason=reason, failed=failed,
            readers=cell['readers'])

    def _sleep_column_row(self, b, cell, m, facts):
        column = cell['key']
        index = app.SLEEP_COLUMNS.index(column)
        values = {r: (None if f is None else f32(f.sleep_cols[index])) for r, f in facts.items()}
        exp = self._sleep_expected(m)
        if cell['classification'] != app.ANCHORED:
            return self._classified(b, cell, values)
        if exp is not None and fainted(m) and cell['role'] == 'own':
            exp = None      # an own fainted member's encoded sleep columns are cleared (gated on alive); its raw carry
            #                 is held and checked separately (S-SLEEP.raw)
        if exp is None:
            expected = 0.0
        elif column == 'SLEEP_TURNS':
            expected = f32(min(exp['count'], 5) / 5.0)
        elif column == 'REST_SLEEP':
            expected = 1.0 if exp['rest'] else 0.0
        else:
            expected = app.wake_known(self.history, m, cell['role'], cell['observer'])[1]
        if exp is not None:
            revealed = (cell['observer'], m.side, m.physical) in self.history.ability_revealed
            public = (exp['count'], exp['rest']) if column != 'WAKE_KNOWN' else (exp['rest'], revealed)
            for r, v in values.items():
                if v is not None:
                    self._leak.setdefault((r, cell['role'], column, repr(public)), set()).add(v)
        return self._compare(b, cell, expected, values, facts)

    def _pp_row(self, b, cell, m, facts):
        mk = cell['key'].split(':', 1)[1]
        is_v2 = 'fields' in cell
        fields = set(cell.get('fields') or ())
        ledgers = {r: _ledger(f).get(mk) if f is not None else None for r, f in facts.items()}
        if cell['classification'] != app.ANCHORED:
            return self._classified(b, cell, {r: (None if v is None else list(v)) for r, v in ledgers.items()})
        base = {move_key(ms.get('id')): ms for ms in m.slots()[0]}
        ms = base.get(mk)
        if ms is None:
            return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                expected=None, values={r: (None if v is None else list(v)) for r, v in ledgers.items()}, status='fail',
                reason='ANCHOR_NO_SLOT', failed=sorted(facts), readers=cell['readers'])
        pp, maxpp = int(ms.get('pp') or 0), int(ms.get('maxpp') or 0)
        if cell['anchor'] == 'S-PP.effective':
            expected_frac = f32(pp / maxpp) if maxpp else None
            if is_v2 and fields == {'used'}:
                # Field-level split: opponent carry-only `used` (PR, PW, NT).
                expected = {'used': maxpp - pp, 'pp.remaining': pp, 'pp.max': maxpp}
                values, failed = {}, []
                for r, f in facts.items():
                    e = ledgers[r]
                    if f is None or not getattr(f, 'carry_present', True) or e is None:
                        values[r] = None
                        failed.append(r)
                        continue
                    v = dict(used=min(e[0], maxpp))
                    values[r] = v
                    if v['used'] != expected['used']:
                        failed.append(r)
                reason = None if not failed else ('READER_MISSING_MOVE' if all(values[r] is None for r in failed) else 'MISMATCH')
                return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                    expected=expected, values=values, status='fail' if failed else 'ok', reason=reason, failed=failed,
                    readers=cell['readers'])
            if is_v2 and fields == {'fraction', 'valid'}:
                # Field-level split: model-only `fraction`/`valid` (PR only, checked over all 16 buckets when present).
                expected = {'fraction': expected_frac, 'valid': True, 'pp.remaining': pp, 'pp.max': maxpp}
                values, failed, bucket_err = {}, [], None
                for r, f in facts.items():
                    if f is None:
                        values[r] = None
                        failed.append(r)
                        continue
                    need_valid = self._writes_valid(cell['role'], r)
                    if f.move_buckets is not None:
                        col, valid, err = _bucket_lookup(f, mk)
                        v = dict(fraction=col, valid=valid)
                        values[r] = v
                        if err is not None:
                            failed.append(r)
                            bucket_err = bucket_err or err
                        elif v['fraction'] != expected['fraction'] or not self._valid_ok(v['valid'], need_valid):
                            failed.append(r)
                    else:
                        e = ledgers[r]
                        if e is None:
                            values[r] = None
                            failed.append(r)
                            continue
                        _, col, valid = e
                        v = dict(fraction=None if col is None else f32(col), valid=None if valid is None else bool(valid))
                        values[r] = v
                        if v['fraction'] != expected['fraction'] or not self._valid_ok(v['valid'], need_valid):
                            failed.append(r)
                reason = None
                if failed:
                    if bucket_err is not None:
                        reason = bucket_err
                    elif all(values[r] is None for r in failed):
                        reason = 'READER_MISSING_MOVE'
                    else:
                        reason = 'MISMATCH'
                return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                    expected=expected, values=values, status='fail' if failed else 'ok', reason=reason, failed=failed,
                    readers=cell['readers'])
            # Legacy v1 unsplit S-PP.effective:
            expected = {'used': maxpp - pp, 'fraction': expected_frac, 'valid': True,
                        'pp.remaining': pp, 'pp.max': maxpp}
            values, failed = {}, []
            for r, e in ledgers.items():
                if e is None:
                    values[r] = None
                    failed.append(r)
                    continue
                cu, col, valid = e
                terminal = app.is_terminal(b)
                need_valid = not terminal and self._writes_valid(cell['role'], r)
                if cell['role'] == 'own':
                    v = dict(fraction=None if col is None else f32(col), valid=None if valid is None else bool(valid))
                    values[r] = v
                    if v['fraction'] != expected['fraction'] or not self._valid_ok(v['valid'], need_valid):
                        failed.append(r)
                    continue
                v = dict(used=min(cu, maxpp), fraction=None if col is None or terminal else f32(col),
                         valid=None if valid is None or terminal else bool(valid))
                values[r] = v
                if (v['used'] != expected['used'] or (v['fraction'] is not None and v['fraction'] != expected['fraction'])
                        or not self._valid_ok(v['valid'], need_valid)):
                    failed.append(r)
            reason = None if not failed else ('READER_MISSING_MOVE' if all(values[r] is None for r in failed) else 'MISMATCH')
            return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                expected=expected, values=values, status='fail' if failed else 'ok', reason=reason, failed=failed,
                readers=cell['readers'])
        raw = self._raw.get((m.side, m.physical, mk))
        values = {r: (None if e is None or (is_v2 and not getattr(facts.get(r), 'carry_present', True)) else e[0])
                  for r, e in ledgers.items()}
        if raw is None:
            return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                expected=None, values=values, status='fail', reason='RAW_RULE_UNDETERMINED', failed=[],
                readers=cell['readers'])
        return self._compare(b, cell, raw, values, facts)

    def _item_row(self, b, cell, m, facts):
        anchor = cell['anchor']
        is_v2 = 'fields' in cell
        fields = set(cell.get('fields') or ())
        determined = self.history.determined(m)
        shown = self.history.item_named.get((m.side, m.physical), '')
        held = bool(m.get('item'))
        if self.corrupt == 'possession_from_shown':
            held = bool(shown)
        if anchor == 'S-ITEM.possession':
            if is_v2 and fields == {'present'}:
                values = {r: (None if f is None or not getattr(f, 'carry_present', True)
                              else dict(present=not bool(f.item_removed))) for r, f in facts.items()}
                if cell['classification'] != app.ANCHORED:
                    return self._classified(b, cell, values)
                failed = [r for r, v in values.items() if v is None or v['present'] != held]
                return self._row(b, cell['observer'], cell['side'], cell['physical'], anchor, cell['key'],
                    expected={'held': held, 'present': held}, values=values, status='fail' if failed else 'ok',
                    reason='MISMATCH' if failed else None, failed=failed, readers=cell['readers'])
            if is_v2 and fields == {'held_col'}:
                values = {r: (None if f is None
                              else dict(held_col=None if f.item_held_col is None else f32(f.item_held_col)))
                          for r, f in facts.items()}
                if cell['classification'] != app.ANCHORED:
                    return self._classified(b, cell, values)
                failed = []
                for r, v in values.items():
                    writes = None if self.manifest is None else bool(self.manifest.writes('opponent', 'numeric', 'ITEM_HELD', r))
                    want_col = (1.0 if held else 0.0) if writes is not False else None
                    if v is None:
                        failed.append(r)
                    elif writes is None and v['held_col'] is not None and v['held_col'] != (1.0 if held else 0.0):
                        failed.append(r)
                    elif writes is not None and v['held_col'] != want_col:
                        failed.append(r)
                return self._row(b, cell['observer'], cell['side'], cell['physical'], anchor, cell['key'],
                    expected={'held': held, 'held_col': 1.0 if held else 0.0}, values=values,
                    status='fail' if failed else 'ok', reason='MISMATCH' if failed else None,
                    failed=failed, readers=cell['readers'])
            values = {r: (None if f is None else dict(held_col=None if f.item_held_col is None else f32(f.item_held_col),
                                                      present=not bool(f.item_removed))) for r, f in facts.items()}
            if cell['classification'] != app.ANCHORED:
                return self._classified(b, cell, values)
            failed = []
            terminal = app.is_terminal(b)
            for r, v in values.items():
                writes = None if self.manifest is None else bool(self.manifest.writes('opponent', 'numeric', 'ITEM_HELD', r))
                if terminal:
                    writes = False if v is None or v['held_col'] is None else None   # no observation: no column
                want_col = (1.0 if held else 0.0) if writes is not False else None
                if v is None or v['present'] != held:
                    failed.append(r)
                elif writes is None and v['held_col'] is not None and v['held_col'] != (1.0 if held else 0.0):
                    failed.append(r)
                elif writes is not None and v['held_col'] != want_col:
                    failed.append(r)
            return self._row(b, cell['observer'], cell['side'], cell['physical'], anchor, cell['key'],
                expected={'held': held, 'item.possession': held}, values=values, status='fail' if failed else 'ok',
                reason='MISMATCH' if failed else None, failed=failed, readers=cell['readers'])
        if anchor == 'S-ITEM.removed':
            removed = determined and not held
            return self._compare(b, cell, removed,
                {r: (None if f is None or (is_v2 and not getattr(f, 'carry_present', True)) else bool(f.item_removed))
                 for r, f in facts.items()}, facts)
        if anchor == 'S-ITEM.knocked':
            values = {r: (None if f is None or (is_v2 and not getattr(f, 'carry_present', True)) or f.knocked_mark is None
                          else bool(f.knocked_mark)) for r, f in facts.items()}
            if cell['classification'] != app.ANCHORED:
                extra = [r for r, f in facts.items() if f is not None and f.knocked_mark is not None]
                row = self._classified(b, cell, values)
                if extra:
                    row.update(status='fail', reason='CAPABILITY_MANIFEST_MISMATCH', failed=sorted(extra))
                return row
            return self._compare(b, cell, bool(m.get('itemKnockedOff')), values, facts)
        return self._compare(b, cell, shown,
            {r: (None if f is None or (is_v2 and not getattr(f, 'carry_present', True)) else toid(f.shown_item))
             for r, f in facts.items()}, facts)

    def _own_fraction_row(self, b, mons, cell):
        observer = cell['observer']
        is_v2 = 'fields' in cell
        lane = int(cell['key'].split(':')[1])
        mv = b.requests[observer]['active'][0]['moves'][lane]
        values, refused = {}, []
        for r in cell['readers']:
            pf = (b.facts or {}).get(r, (None, None))[observer]
            if pf is None or pf.refusal is not None:
                refused.append(r)
                continue
            fr = pf.own_move_pp_fraction
            values[r] = f32(fr[lane]) if lane < len(fr) and fr[lane] is not None else None
        if cell['classification'] != app.ANCHORED:
            row = self._classified(b, cell, values)
        else:
            active = self._src(mons, observer, cell['physical']) if cell['physical'] is not None else None
            slot = None
            if active is not None:
                slot = {move_key(ms.get('id')): ms for ms in (active.get('moveSlots') or [])}.get(cell['key'].split(':', 2)[2])
            if slot is not None and (slot.get('pp'), slot.get('maxpp')) != (mv.get('pp'), mv.get('maxpp')):
                self.identity_failures += 1
                row = self._row(b, observer, observer, cell['physical'], 'S-PP.own_fraction', cell['key'],
                    expected={'request': [mv.get('pp'), mv.get('maxpp')], 'battle': [slot.get('pp'), slot.get('maxpp')]},
                    values=values, status='fail', reason='ANCHOR_IDENTITY', failed=[], readers=cell['readers'])
            else:
                expected = f32(max(0.0, min(1.0, mv['pp'] / mv['maxpp'])))
                failed = [r for r, v in values.items() if v != expected]
                row = self._row(b, observer, observer, cell['physical'], 'S-PP.own_fraction', cell['key'],
                    expected=expected, values=values, status='fail' if failed else 'ok',
                    reason='MISMATCH' if failed else None, failed=failed, readers=cell['readers'])
        if is_v2:
            row['fields'] = list(cell['fields'])
        if refused:
            row['refused'] = sorted(refused)
            if is_v2 and cell['classification'] == app.ANCHORED:
                row['failed'] = sorted(set(row['failed']) | set(refused))
                row['status'] = 'fail'
                if row['reason'] is None:
                    row['reason'] = 'READER_ABSENT_OR_REFUSED'
        return row

    def _reader_extra_rows(self, b, mons, *, kinds=None):
        """Failures outside the enumerated cells:
        - a reader listing a move the simulator does not give this Pokemon (or, for an opponent, one never declared);
        - declaring a non-copied move as copied;
        - P materialising a law posterior tail (P has 23 tokens and no tail);
        - all-16 move bucket validation (exact binary validity, unique valid moves including bucket 15, invalid
          candidate fraction == 0.0, valid move in allowed set; invalid candidates are preserved and never treated
          as revealed moves)."""
        rows = []
        for observer in range(2):
            kind = kinds[observer] if kinds is not None else None
            if kind in ('NS', 'PD'):
                continue
            readers = self.route_readers
            if kind == 'NT':
                readers = tuple(r for r in readers if r in ('D', 'W'))
            for side in range(2):
                role = 'own' if side == observer else 'opponent'
                for m in mons[side]:
                    key = (side, m.physical)
                    if role == 'opponent' and key not in self.history.seen:
                        continue
                    base, copied = m.slots()
                    base_ids = {move_key(ms.get('id')) for ms in base}
                    ever = self.history.copied(m)
                    allowed = (base_ids | copied) if role == 'own' else self.history.declared.get(key, set()) & (base_ids | ever)
                    for r in readers:
                        pf = (b.facts or {}).get(r, (None, None))[observer]
                        if pf is None or pf.refusal is not None:
                            continue
                        f = (pf.own if role == 'own' else pf.opponent)[m.physical]
                        if f is None:
                            continue
                        if r == 'P' and f.law_posterior is not None:
                            rows.append(self._row(b, observer, side, m.physical, 'S-PP.effective', 'tail:forbidden',
                                expected=None, values={r: f.law_posterior}, status='fail',
                                reason='P_POSTERIOR_TAIL_FORBIDDEN', failed=[r], readers=[r]))
                        for mk in sorted(set(_ledger(f)) - allowed):
                            rows.append(self._row(b, observer, side, m.physical, 'S-PP.effective', 'move:' + mk,
                                expected=None, values={r: list(_ledger(f)[mk])}, status='fail',
                                reason='READER_UNKNOWN_MOVE', failed=[r], readers=[r]))
                        for mk in sorted({move_key(x) for x in f.copied_slots} - ever):
                            rows.append(self._row(b, observer, side, m.physical, 'S-PP.effective', 'copied:' + mk,
                                expected=False, values={r: True}, status='fail', reason='READER_OVER_DECLARES_COPIED',
                                failed=[r], readers=[r]))
                        if f.move_buckets is not None and kind in (None, 'PR'):
                            rows += self._check_move_buckets(b, observer, side, m.physical, r, f.move_buckets, allowed)
        return rows

    def _check_move_buckets(self, b, observer, side, physical, reader, buckets, allowed):
        rows = []
        if not isinstance(buckets, (list, tuple)) or len(buckets) != MOVE_BUCKET_COUNT:
            rows.append(self._row(b, observer, side, physical, 'S-PP.effective', 'buckets:count',
                expected=MOVE_BUCKET_COUNT, values={reader: len(buckets) if isinstance(buckets, (list, tuple)) else None},
                status='fail', reason='BAD_MOVE_BUCKETS', failed=[reader], readers=[reader]))
            return rows
        seen_valid = {}
        for k, entry in enumerate(buckets):
            if not isinstance(entry, dict):
                rows.append(self._row(b, observer, side, physical, 'S-PP.effective', f'bucket:{k}',
                    expected='bucket dict', values={reader: entry}, status='fail',
                    reason='BAD_MOVE_BUCKETS', failed=[reader], readers=[reader]))
                continue
            raw_valid = entry.get('raw_valid')
            bv = _binary_valid(raw_valid)
            if bv is None:
                rows.append(self._row(b, observer, side, physical, 'S-PP.effective', f'bucket:{k}',
                    expected='binary 0.0 or 1.0', values={reader: raw_valid}, status='fail',
                    reason='NON_BINARY_PP_VALID', failed=[reader], readers=[reader]))
                continue
            label = entry.get('label') or ''
            frac = entry.get('fraction')
            if bv is True:
                if not isinstance(label, str) or not label.startswith(('belief:possible_move:', 'move:')) or label.startswith('?'):
                    rows.append(self._row(b, observer, side, physical, 'S-PP.effective', f'bucket:{k}',
                        expected='belief:possible_move:<id>', values={reader: entry}, status='fail',
                        reason='BAD_VALID_MOVE_BUCKET', failed=[reader], readers=[reader]))
                    continue
                mk = move_key(label.rsplit(':', 1)[-1])
                if mk in seen_valid:
                    rows.append(self._row(b, observer, side, physical, 'S-PP.effective', f'bucket:{k}:move:{mk}',
                        expected='unique valid bucket', values={reader: {'first': seen_valid[mk], 'dup': k}},
                        status='fail', reason='DUPLICATE_VALID_MOVE_BUCKET', failed=[reader], readers=[reader]))
                else:
                    seen_valid[mk] = k
                if mk not in allowed:
                    rows.append(self._row(b, observer, side, physical, 'S-PP.effective', f'bucket:{k}:move:{mk}',
                        expected=None, values={reader: entry}, status='fail',
                        reason='READER_UNKNOWN_MOVE', failed=[reader], readers=[reader]))
            else:
                # Invalid candidate (raw_valid == 0.0): preserved, never treated as a revealed move; fraction must be 0.
                if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not math.isfinite(frac) or frac != 0.0:
                    rows.append(self._row(b, observer, side, physical, 'S-PP.effective', f'bucket:{k}',
                        expected=0.0, values={reader: frac}, status='fail',
                        reason='INVALID_BUCKET_NONZERO_FRACTION', failed=[reader], readers=[reader]))
        return rows

    def _classified(self, b, cell, values):
        return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
            expected=None, values=values, status=app_v2.status_of(cell['classification']), reason=cell['classification'],
            failed=[], readers=cell['readers'])

    def _compare(self, b, cell, expected, values, facts):
        if cell['classification'] != app.ANCHORED:
            return self._classified(b, cell, values)
        failed = [r for r, v in values.items() if facts.get(r) is None or v is None or v != expected]
        reason = None
        if failed:
            reason = 'READER_MISSING_MON' if all(facts.get(r) is None for r in failed) else 'MISMATCH'
        if expected is None:
            failed, reason = sorted(values), 'ANCHOR_NO_EXPECTATION'
        return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
            expected=expected, values=values, status='fail' if failed else 'ok', reason=reason, failed=failed,
            readers=cell['readers'])

    def _row(self, b, observer, side, physical, anchor, key, *, expected, values, status, reason, failed, readers):
        if anchor not in ANCHORS or status not in STATUSES:
            raise ValueError('unregistered anchor or status')
        row = dict(schema=records.SCHEMA_ANCHOR, source=self.source, case=self.case,
                   step=None if b is None else b.step, fault=self.fault, source_tree=self.source_tree,
                   observer=observer, side=side, physical=physical,
                   role=None if observer is None else ('own' if side == observer else 'opponent'),
                   anchor=anchor, key=key, expected=expected, status=status, reason=reason,
                   failed=sorted(failed), readers=sorted(readers))
        for r in records.READERS:
            row[r] = values.get(r)
        if self.corrupt is not None:
            row['corrupt'] = self.corrupt
        return row


def physical_name(b, side, physical):
    return b.physical_species[side][physical]


def _ledger(f):
    """{move key: (charged_uses, pp column, validity column)} of one reader's MonFacts."""
    out = {}
    for i, entry in enumerate(f.moves):
        out[move_key(entry[0])] = (int(entry[1]), f.pp_cols[i] if i < len(f.pp_cols) else None,
                                   f.pp_valid_cols[i] if i < len(f.pp_valid_cols) else None)
    return out


# ---------------------------------------------------------------------------------------------------- offline replay
def _tuple(value):
    return tuple(_tuple(v) for v in value) if isinstance(value, list) else value


def _buckets_from(value):
    if value is None:
        return None
    return tuple(dict(entry) if isinstance(entry, dict) else entry for entry in value)


def _active_facts_from(d):
    if d is None:
        return None
    return records.ActiveFacts(
        species_forme=d['species_forme'], types=_tuple(d['types']), volatiles=_tuple(d['volatiles']),
        encore_elapsed=d['encore_elapsed'], legal=_tuple(d['legal']), encore_col=d.get('encore_col'),
        carry_types=_tuple(d.get('carry_types')), token_ambiguous=bool(d.get('token_ambiguous', False)),
    )


def mon_facts_from(d):
    if d is None:
        return None
    return records.MonFacts(
        physical=d['physical'], species=d['species'],
        moves=tuple((m[0], int(m[1])) for m in d['moves']), pp_cols=_tuple(d['pp_cols']),
        pp_valid_cols=_tuple(d['pp_valid_cols']), copied_slots=_tuple(d['copied_slots']),
        item_held_col=d['item_held_col'], shown_item=d['shown_item'], item_removed=d['item_removed'],
        knocked_mark=d['knocked_mark'], sleep_raw=_tuple(d['sleep_raw']),
        sleep_cols=_tuple(d['sleep_cols']), status=d['status'],
        belief_hard=_tuple(d.get('belief_hard')), visible_hard=_tuple(d.get('visible_hard')),
        belief_effective=_tuple(d.get('belief_effective')), belief_pin=d.get('belief_pin'),
        visible_pin=d.get('visible_pin'), belief_conflicts=d.get('belief_conflicts'),
        law_posterior=d.get('law_posterior'),
        move_buckets=_buckets_from(d.get('move_buckets')), status_token=d.get('status_token'),
        token=d.get('token'), token_ambiguous=bool(d.get('token_ambiguous', False)),
        carry_present=bool(d.get('carry_present', True)),
    )


def public_facts_from(d):
    if d is None:
        return None
    active = d.get('active')
    if active is not None:
        active = tuple(_active_facts_from(a) for a in active)
    return records.PublicFacts(
        reader=d['reader'], observer=d['observer'],
        opponent=tuple(mon_facts_from(m) for m in d['opponent']),
        own=tuple(mon_facts_from(m) for m in d['own']),
        own_move_pp_fraction=_tuple(d['own_move_pp_fraction']), refusal=d['refusal'],
        active=active, sleep_clause=_tuple(d.get('sleep_clause')), kind=d.get('kind', 'view'),
    )


def boundary_from(d):
    """The inverse of a2_records.to_jsonable for a Boundary: the persisted serialized battle, requests and the replayed
    reader facts. No simulator process is involved."""
    facts = {reader: tuple(public_facts_from(p) for p in pair) for reader, pair in (d.get('facts') or {}).items()}
    return records.Boundary(source=d['source'], case=d['case'], step=d['step'], battle=d['battle'],
                            requests=tuple(d.get('requests') or (None, None)), owner_lines=_tuple(d.get('owner_lines') or ((), ())),
                            physical_species=_tuple(d['physical_species']), dev_rows=_tuple(d.get('dev_rows') or (False, False)),
                            dev_kind=_tuple(d.get('dev_kind') or (0, 0)), dev_legal=_tuple(d.get('dev_legal') or ((), ())),
                            facts=facts, divergence=d.get('divergence'))


def replay(boundaries, manifest=None, *, capabilities, own_pp_readers, source='witness', source_tree=None,
           kinds_by_case_step=None, route_readers=None, use_v2=False):
    """Anchor rows re-evaluated OFFLINE from persisted Boundaries (dicts, in any order): grouped by case, each case in
    step order, refused (ValueError) unless its steps are present without a gap from its first step."""
    by_case = {}
    for d in boundaries:
        by_case.setdefault(d['case'], []).append(d)
    rows = []
    for case, items in sorted(by_case.items()):
        items.sort(key=lambda d: d['step'])
        steps = [d['step'] for d in items]
        if steps != list(range(steps[0], steps[0] + len(steps))):
            raise ValueError(f'{case}: boundaries missing or repeated (steps {steps[:5]}...)')
        tracker = AnchorTracker(case, manifest, capabilities=capabilities, source=source, source_tree=source_tree,
                                own_pp_readers=own_pp_readers, route_readers=route_readers, use_v2=use_v2)
        for d in items:
            kinds = None if kinds_by_case_step is None else kinds_by_case_step.get((case, d['step']))
            rows += tracker.observe(boundary_from(d), kinds=kinds)
        rows += tracker.finish()
    return rows


def main(argv=None):
    import argparse
    import gzip
    import json as _json
    parser = argparse.ArgumentParser(description='Re-evaluate the A2 anchors offline from persisted boundaries.')
    parser.add_argument('--replay', required=True, help='boundaries.jsonl[.gz]: one a2_records.to_jsonable(Boundary) per line')
    parser.add_argument('--capabilities', required=True, help='reader_capabilities.json')
    parser.add_argument('--own-pp-readers', default='D,W,P', help='readers whose frozen manifest writes the own PP columns')
    parser.add_argument('--source', default='witness')
    parser.add_argument('--source-tree')
    parser.add_argument('--v2', action='store_true', help='evaluate under a2_applicability_v2')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    opener = gzip.open if args.replay.endswith('.gz') else open
    with opener(args.replay, 'rt') as fh:
        boundaries = [_json.loads(line) for line in fh if line.strip()]
    capabilities = _json.loads(open(args.capabilities).read())
    rows = replay(boundaries, capabilities=capabilities, own_pp_readers=tuple(x for x in args.own_pp_readers.split(',') if x),
                  source=args.source, source_tree=args.source_tree, use_v2=args.v2)
    with open(args.out, 'w') as fh:
        for row in rows:
            fh.write(records.canonical_line(row))
    print(_json.dumps({'boundaries': len(boundaries), 'rows': len(rows)}))
    return 0


if __name__ == '__main__':
    import sys as _sys
    _sys.exit(main())
