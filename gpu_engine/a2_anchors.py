"""Simulator anchors of the December observation-parity check (stdlib only).

Three anchors compare what every reader (D, W, P) shows the model with an expectation formed ONLY from the simulator's
own serialized battle (`Boundary.battle`: the December simulator's `State.serializeBattle`, including its `log`), the
seat requests the simulator sent (`Boundary.requests`) and the stable physical order (`Boundary.physical_species`).
No fold, hook, encoder or engine module is imported (a test enforces it), so an error shared by two readers, or by all
three, still shows as an anchor failure. Which cells exist, and how a cell that is not compared is classified, is
decided by the frozen predicates in `a2_applicability.py`; this module emits exactly those cells (plus failure rows).

S-PP (extension 1 item 7). The simulator clamps a deduction at zero (sim/pokemon.ts:909-922 `deductPP`); the public
ledgers accumulate nominal charges and clamp the resulting fraction. Kept apart:
  - `S-PP.effective`: maxpp - pp of the simulator's base slot against each reader's implied expenditure
    min(charged_uses, maxpp), its model-visible fraction column (float32 pp/maxpp) and the column's validity bit;
  - `S-PP.raw`: the cumulative prescribed raw charge against each reader's `charged_uses`. A step's raw charge is the
    simulator's own PP delta wherever nothing is clamped (pp after the step > 0). Only at a clamp step (pp == 0) does
    the prescribed rule supply it: one per declaration (sim/battle-actions.ts:336-347, none while locked:
    `[from]lockedmove`), plus one per Pressure holder among the pressure targets (data/mods/gen3/scripts.ts:196-209
    useMoveInner; sim/pokemon.ts:812-870 getMoveTargets; data/abilities.ts:3441-3444), charged to the CALLER slot for
    a move called by a move with PP (`[from]move: Sleep Talk`), never to the called move. The rule is SELF-CHECKED
    against the simulator delta on every unclamped step; a disagreement is ANCHOR_RULE_SELF_CHECK (an anchor identity
    failure), never absorbed. A clamp step the rule cannot decide fails as RAW_RULE_UNDETERMINED.
  - `S-PP.own_fraction`: the request's pp/maxpp against MOVE_PP_FRACTION on action lanes 13..16.
  Copied slots are decided by the SIMULATOR (virtual move slots); a reader that declares a non-copied move as copied
  fails (key `copied:<id>`, READER_OVER_DECLARES_COPIED).

S-ITEM (extension 1 item 8, extension 2, extension 3 item 2), for the observer's OPPONENT side, four separate facts:
  - `S-ITEM.possession`: the simulator's `item != ''` against ITEM_HELD (where the manifest writes it) and against the
    reader's "still held" (not item_removed);
  - `S-ITEM.removed`: the publicly lost item (possession determined and the simulator holds nothing) against
    item_removed (consumption removes without a knock; a knocked holder can receive an item);
  - `S-ITEM.knocked`: the simulator's `itemKnockedOff` against `knocked_mark` ONLY, for readers that retain one;
  - `S-ITEM.revealed`: the last item publicly named for this Pokemon against shown_item. The Gen 3 switch-in strip
    of a knocked holder's received item (sim/battle-actions.ts:162-166) prints no item line: the name survives as
    history while possession goes to 0, on a voluntary switch-in and on a drag-in alike.

S-SLEEP (extension 1 item 6). December data/mods/gen3/conditions.ts:
  - :12-14 induced sleep initialises `time` = random(2, 6), i.e. 2..5, and `skippedTime` = 0, with no `startTime`;
    data/moves.ts:14991-14992 Rest then sets `time` = 3 and `startTime` = 3 (the Rest origin);
  - :26-30 each move attempt while asleep consumes one timer unit, TWO with Early Bird; at time <= 0 it wakes;
  - :31-39 a blocked attempt prints `cant|X|slp`; a sleep-usable move (Sleep Talk, Snore) then runs and
    `skippedTime` += 1, one per ATTEMPT; any other move resets `skippedTime` to 0;
  - :20-23 at switch-out (a drag included) `time` += skippedTime and skippedTime = 0: the departure refund.
  Conversion between attempts and timer units: skippedTime counts attempts and is added to `time` as that many timer
  UNITS. Without Early Bird an attempt is one unit, so the public count (attempts - refunded attempts) equals the net
  units consumed, initial - time. With Early Bird an attempt consumes two units while the refund returns one unit per
  refunded attempt: net units = 2 x attempts - refunded, public count = attempts - refunded. The anchor therefore
  counts attempts (the simulator's `cant|X|slp` lines) and refunds (its own skippedTime count at the departure)
  separately, and verifies at every boundary time == previous time - u x attempts + refund (u = 2 with Early Bird,
  else 1) and skippedTime == its count; the initial timer is time + u x (attempts after the application in that step)
  - refund and must be 2..5 (induced) or 3 with startTime 3 (Rest). Any disagreement is ANCHOR_IDENTITY.
  - `S-SLEEP.raw`: (count, skipped, rest) against the reader's carry (sleep_turns, skipped, rest). `pending` has no
    simulator counterpart and is not anchored;
  - `S-SLEEP.normalized`: SLEEP_TURNS = min(count, 5)/5, REST_SLEEP and WAKE_KNOWN (a2_applicability.wake_known),
    0 when not asleep. `finish()` adds the case-level hidden-timer leak check: within one reader, role and column,
    one public key must give one value.

Rows: one per cell, schema `pokezero.a2.anchor.v1`, status `ok` | `fail` | `excluded` | `UNANCHORED_SIMULATOR` |
`NOT_REPRESENTED`, with the reason and the readers each row covers. Corrupted extraction and identity controls
(`CORRUPTIONS`, extension 2 item 1.1) are test-only switches of a tracker built with `corrupt=`; the cells stay those
of the uncorrupted predicates, only the expected values are corrupted.
"""
import struct

from . import a2_applicability as app
from . import a2_records as records
from .a2_applicability import move_key, toid, attr

ANCHORS = app.ANCHORS
STATUSES = app.STATUSES
CORRUPTIONS = ('timer_off_by_one', 'no_clamp', 'possession_from_shown', 'swap_physical', 'swap_seat')
MUST_PRESSURE = frozenset(('imprison', 'snatch', 'spikes'))   # Gen 3 moves with flags.mustpressure (data/moves.ts)
SELF_TARGETS = frozenset(('self', 'allies', 'allySide', 'allyTeam', 'adjacentAlly', 'adjacentAllyOrSelf'))
SPREAD_TARGETS = frozenset(('all', 'allAdjacent', 'allAdjacentFoes'))


def fainted(m):
    return bool(m.raw.get('fainted')) or m.status == 'fnt'


def f32(value):
    """The float32 value of a number (bitwise column comparison); None stays None."""
    if value is None:
        return None
    return struct.unpack('<f', struct.pack('<f', float(value)))[0]


class AnchorTracker:
    """One per case (bridge pair or witness case): `observe` once per boundary in step order, `finish` once."""

    def __init__(self, case, manifest=None, *, capabilities=None, source='witness', fault=None, source_tree=None,
                 corrupt=None, own_pp_readers=None):
        if corrupt is not None and corrupt not in CORRUPTIONS:
            raise ValueError(f'unknown corruption {corrupt!r}')
        if capabilities is None:
            raise ValueError('the reader capability manifest is required')
        if own_pp_readers is None:
            if manifest is None:
                raise ValueError('the frozen manifest (or an explicit own_pp_readers) is required')
            own_pp_readers = app.own_pp_readers_from(manifest)
        self.own_pp_readers = tuple(own_pp_readers)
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
    def observe(self, b):
        mons, events = self.history.update(b)
        log = b.battle.get('log') or []
        self._follow_status(log[self._status_cursor:], mons)
        self._status_cursor = len(log)
        rows = []
        rows += self._update_sleep(b, events, mons)
        rows += self._update_pp(b, events, mons)
        for cell in app.cells(self.history, b, self.capabilities, self.own_pp_readers, records.READERS):
            rows += self._cell_rows(b, mons, cell)
        rows += self._reader_extra_rows(b, mons)
        for side_mons in mons:
            for m in side_mons:
                if not fainted(m):
                    self._last_status[(m.side, m.physical)] = m.status or ''
        self._prev = mons
        return rows

    def _follow_status(self, lines, mons):
        """A member's last status while alive follows the simulator's own status events between boundaries: its
        arrival condition, then each -status and -curestatus, up to its faint. A member poisoned mid-turn that faints
        to the poison before the next boundary is held at that status (the fainted-member rule), as the readers'
        public rule holds it."""
        names = [{m.name: m for m in mons[s]} for s in range(2)]
        fainted_now = set()
        for parts, _ in app.step_lines(lines, with_visibility=True):
            if len(parts) < 3:
                continue
            kind, args = parts[1], parts[2:]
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
        """{reader: MonFacts or None} for the covered readers; refused readers are left out and listed separately."""
        out, refused = {}, []
        for reader in covers:
            pf = (b.facts or {}).get(reader, (None, None))[observer]
            if pf is None or pf.refusal is not None:
                refused.append(reader)
                continue
            out[reader] = (pf.own if role == 'own' else pf.opponent)[physical]
        return out, refused

    def _cell_rows(self, b, mons, cell):
        observer, side, physical, role = cell['observer'], cell['side'], cell['physical'], cell['role']
        anchor, key, cls, covers = cell['anchor'], cell['key'], cell['classification'], cell['readers']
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
            row = self._status_row(b, cell, src, facts)
        else:
            row = self._item_row(b, cell, src, facts)
        if wrong_mon:
            row['failed'] = sorted(set(row['failed']) | set(wrong_mon))
            row['status'], row['reason'] = 'fail', 'READER_IDENTITY'
        if refused:
            row['refused'] = sorted(refused)
        return [row]

    def _status_row(self, b, cell, m, facts):
        """The categorical status each reader shows. Alive: the simulator's status ('' for none). Fainted: the
        OPPONENT role holds the member's last pre-faint status (the registered fainted-member rule); the OWN role is
        cleared to none (the encoders gate an own member's status and sleep on alive)."""
        values = {r: (None if f is None else (f.status or '')) for r, f in facts.items()}
        if fainted(m):
            held = 'slp' if self.history.frozen_rest(m) is not None else self._last_status.get((m.side, m.physical), '')
            expected = '' if cell['role'] == 'own' else held
        else:
            expected = m.status or ''
        return self._compare(b, cell, expected, values, facts)

    def _sleep_raw_row(self, b, cell, m, facts):
        """(count, skipped, rest) against each reader's carry. The expected dict also carries the simulator's hidden
        quantities for the authored-fact check (never model-visible): sleep.timer = statusState.time now,
        sleep.initial, sleep.attempts and sleep.units = initial - time (net timer units consumed)."""
        values = {r: (None if f is None else {'count': int(f.sleep_raw[0]), 'skipped': int(f.sleep_raw[1]),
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
            expected = {'used': maxpp - pp, 'fraction': f32(pp / maxpp) if maxpp else None, 'valid': True,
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
                    # Own PP is the owner's exact state: only the model column is compared, never a ledger (the
                    # owner's channel omits the opposing Gen 3 Pressure charge, data/mods/gen3/abilities.ts:183-187)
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
        values = {r: (None if e is None else e[0]) for r, e in ledgers.items()}
        if raw is None:
            return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
                expected=None, values=values, status='fail', reason='RAW_RULE_UNDETERMINED', failed=[],
                readers=cell['readers'])
        return self._compare(b, cell, raw, values, facts)

    def _item_row(self, b, cell, m, facts):
        anchor = cell['anchor']
        determined = self.history.determined(m)
        shown = self.history.item_named.get((m.side, m.physical), '')
        held = bool(m.get('item'))
        if self.corrupt == 'possession_from_shown':
            held = bool(shown)
        if anchor == 'S-ITEM.possession':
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
            return self._compare(b, cell, removed, {r: (None if f is None else bool(f.item_removed))
                                                     for r, f in facts.items()}, facts)
        if anchor == 'S-ITEM.knocked':
            values = {r: (None if f is None or f.knocked_mark is None else bool(f.knocked_mark)) for r, f in facts.items()}
            if cell['classification'] != app.ANCHORED:
                # NOT_REPRESENTED: the reader must indeed expose no mark
                extra = [r for r, f in facts.items() if f is not None and f.knocked_mark is not None]
                row = self._classified(b, cell, values)
                if extra:
                    row.update(status='fail', reason='CAPABILITY_MANIFEST_MISMATCH', failed=sorted(extra))
                return row
            return self._compare(b, cell, bool(m.get('itemKnockedOff')), values, facts)
        return self._compare(b, cell, shown, {r: (None if f is None else toid(f.shown_item)) for r, f in facts.items()},
                             facts)

    def _own_fraction_row(self, b, mons, cell):
        observer = cell['observer']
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
        if refused:
            row['refused'] = sorted(refused)
        return row

    def _reader_extra_rows(self, b, mons):
        """Failures outside the enumerated cells: a reader listing a move the simulator does not give this Pokemon
        (or, for an opponent, one the log never declared), or declaring a non-copied move as copied."""
        rows = []
        for observer in range(2):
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
                    for r in records.READERS:
                        pf = (b.facts or {}).get(r, (None, None))[observer]
                        if pf is None or pf.refusal is not None:
                            continue
                        f = (pf.own if role == 'own' else pf.opponent)[m.physical]
                        if f is None:
                            continue
                        for mk in sorted(set(_ledger(f)) - allowed):
                            rows.append(self._row(b, observer, side, m.physical, 'S-PP.effective', 'move:' + mk,
                                expected=None, values={r: list(_ledger(f)[mk])}, status='fail',
                                reason='READER_UNKNOWN_MOVE', failed=[r], readers=[r]))
                        for mk in sorted({move_key(x) for x in f.copied_slots} - ever):
                            rows.append(self._row(b, observer, side, m.physical, 'S-PP.effective', 'copied:' + mk,
                                expected=False, values={r: True}, status='fail', reason='READER_OVER_DECLARES_COPIED',
                                failed=[r], readers=[r]))
        return rows

    def _classified(self, b, cell, values):
        return self._row(b, cell['observer'], cell['side'], cell['physical'], cell['anchor'], cell['key'],
            expected=None, values=values, status=app.status_of(cell['classification']), reason=cell['classification'],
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


def mon_facts_from(d):
    if d is None:
        return None
    return records.MonFacts(physical=d['physical'], species=d['species'],
                            moves=tuple((m[0], int(m[1])) for m in d['moves']), pp_cols=_tuple(d['pp_cols']),
                            pp_valid_cols=_tuple(d['pp_valid_cols']), copied_slots=_tuple(d['copied_slots']),
                            item_held_col=d['item_held_col'], shown_item=d['shown_item'], item_removed=d['item_removed'],
                            knocked_mark=d['knocked_mark'], sleep_raw=_tuple(d['sleep_raw']),
                            sleep_cols=_tuple(d['sleep_cols']), status=d['status'])


def public_facts_from(d):
    if d is None:
        return None
    return records.PublicFacts(reader=d['reader'], observer=d['observer'],
                               opponent=tuple(mon_facts_from(m) for m in d['opponent']),
                               own=tuple(mon_facts_from(m) for m in d['own']),
                               own_move_pp_fraction=_tuple(d['own_move_pp_fraction']), refusal=d['refusal'])


def boundary_from(d):
    """The inverse of a2_records.to_jsonable for a Boundary: the persisted serialized battle, requests and the replayed
    reader facts. No simulator process is involved."""
    facts = {reader: tuple(public_facts_from(p) for p in pair) for reader, pair in (d.get('facts') or {}).items()}
    return records.Boundary(source=d['source'], case=d['case'], step=d['step'], battle=d['battle'],
                            requests=tuple(d.get('requests') or (None, None)), owner_lines=_tuple(d.get('owner_lines') or ((), ())),
                            physical_species=_tuple(d['physical_species']), dev_rows=_tuple(d.get('dev_rows') or (False, False)),
                            dev_kind=_tuple(d.get('dev_kind') or (0, 0)), dev_legal=_tuple(d.get('dev_legal') or ((), ())),
                            facts=facts, divergence=d.get('divergence'))


def replay(boundaries, manifest=None, *, capabilities, own_pp_readers, source='witness', source_tree=None):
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
                                own_pp_readers=own_pp_readers)
        for d in items:
            rows += tracker.observe(boundary_from(d))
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
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    opener = gzip.open if args.replay.endswith('.gz') else open
    with opener(args.replay, 'rt') as fh:
        boundaries = [_json.loads(line) for line in fh if line.strip()]
    capabilities = _json.loads(open(args.capabilities).read())
    rows = replay(boundaries, capabilities=capabilities, own_pp_readers=tuple(x for x in args.own_pp_readers.split(',') if x),
                  source=args.source, source_tree=args.source_tree)
    with open(args.out, 'w') as fh:
        for row in rows:
            fh.write(records.canonical_line(row))
    print(_json.dumps({'boundaries': len(boundaries), 'rows': len(rows)}))
    return 0


if __name__ == '__main__':
    import sys as _sys
    _sys.exit(main())
