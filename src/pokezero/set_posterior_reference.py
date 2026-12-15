"""Scalar Bayesian reference for the shared set-posterior law (laws 2 and 3). Slow on purpose; the oracle for every fast path.

Given the owner's protocol lines (with the owner's own |request| lines), the bound Gen 3 randbats source, the dex and an
exact prior table, `Reference.fold` returns each revealed opponent mon's law state and exact posterior at the end of the
lines, and `Reference.decision_points` the state at every owner decision of a game (the host fold's semantics: a decision
whose prefix ends inside a still-open strike window is refolded from scratch on that prefix, as set_posterior judges it).

Specification: the workstream-P pre-registration v2 (law 3, PREREG 1.1-1.7). What is computed here, independently of the
product folds (gate X1 tests exactly these):
- the eager support ladder, re-evaluated after every protocol line: restart on contradiction (conflict set) and restart on
  growth of hard AND valid (conflict unchanged), fallbacks 3 and 4;
- event-time strike verdicts: the support after every line before the hit; single-variant strikes evaluated for the
  conflict bit without editing state (S1); the first support lane in source order that is core-unsupported / ambiguous /
  effectiveness-disagreement names the refusal; the engine-gap guard; the off-model drop;
- the LOG_Q integer state, the float32 floored lane weights and the exact Bayes posterior P1 * prod(count/16) (Fractions);
- law 3's hard additions: H5 (broken choice lock) via the belief engine with item_belief_narrowing on, H3b (original item:
  the first item revealed while still the assignment, or named by Knock Off / Trick as the holder's own) via this module's
  own ledger, and the built H6 sub-rules (set_posterior_law.H6_RULES, none in this law version) via the scan `_H6`;
- law 2: P1 over today's hard facts restricted to valid variants, no evidence.

Shared with the product host fold (parity only; covered by Y1, Y2, the damage core's fixtures and simulator-generated gate
R fixtures): hard facts from PublicBattleBeliefEngine, strike windows and public-state refusals from
set_posterior.parse_strikes, per-variant rolls from set_posterior._counts (tier2 over gen3_damage).
"""
from __future__ import annotations

import copy
import hashlib
import dataclasses
from dataclasses import dataclass, field
from fractions import Fraction
import json
from typing import Any, Iterable, Mapping, Optional, Sequence

from . import set_posterior as SP
from . import set_posterior_law as LAW
from . import tier2
from .belief import PublicBattleBeliefEngine
from .dex import ShowdownDex, normalize_id
from .randbat import Gen3RandbatSource, canonical_gen3_randbat_species_id

H6_SPECIES: dict[str, frozenset[str]] = {}   # the scan's scope: every H6 candidate (built or deferred)
for _rule, _group, _abilities in LAW.H6_CANDIDATES:
    for _species in _group:
        H6_SPECIES[_species] = H6_SPECIES.get(_species, frozenset()) | frozenset(_abilities)


def _seat(ident: Any) -> Optional[str]:
    text = str(ident or '')
    return text[:2] if text[:2] in ('p1', 'p2') else None


def _bits(mask: Sequence[bool]) -> int:
    return sum(1 << i for i, x in enumerate(mask) if x)


@dataclass
class MonState:
    key: str
    canonical: str
    species: str
    variants: tuple
    valid: tuple[bool, ...]
    prior: tuple[Fraction, ...]
    logp: tuple[Optional[int], ...]
    hard: tuple[bool, ...]
    evid: list[bool]
    loglik: list[int]
    lik: list[Fraction]
    belief: Any = None
    original_item: str = ''
    h6_seen: frozenset = frozenset()
    prepared: frozenset = frozenset()   # moves revealed by their start-of-turn preparation line (Focus Punch)
    conflict: bool = False
    reason: int = LAW.RESOLVED
    mode: str = 'normal'
    restarts: dict = field(default_factory=dict)
    ledger: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.variants)


@dataclass(frozen=True)
class MonView:
    """A mon's law state after the folded lines. Canonical: loglik is 0 outside the support."""
    key: str
    species: str
    law: int
    hard: tuple[bool, ...]
    evid: tuple[bool, ...]
    support: tuple[bool, ...]
    loglik: tuple[int, ...]
    conflict: bool
    reason: int
    mode: str                      # normal | never-generated | inconsistent
    weights: tuple[float, ...]     # the law's float32 lane weights
    exact: tuple[Fraction, ...]    # exact Bayes: P1 * prod(count/16) on the support (uniform under fallbacks 3-4)
    floor_binds: bool
    original_item: str
    restarts: tuple[tuple[str, int], ...]
    ledger: tuple[dict, ...]
    facts: tuple[tuple[str, Any], ...] = ()   # the public facts behind `hard` (diagnostics; not law state)
    # H5's bookkeeping: the first freely selected move of the mon's current stay (belief._note_choice_lock_selection),
    # '' when none; the device fold's stay_move when a search root seeds it (phase_d_live_worlds.from_b2).
    stay_move: str = ''

    def to_payload(self) -> dict[str, Any]:
        return dict(key=self.key, species=self.species, law=self.law, hard=_bits(self.hard), evid=_bits(self.evid),
                    support=_bits(self.support), loglik=list(self.loglik), conflict=self.conflict, reason=self.reason,
                    mode=self.mode, weights=list(self.weights), exact=[f'{x.numerator}/{x.denominator}' for x in self.exact],
                    floor_binds=self.floor_binds, original_item=self.original_item, restarts=dict(self.restarts),
                    ledger=list(self.ledger), facts=dict(self.facts))


class Reference:
    """One owner's reference fold. prior: canonical randbat species id -> source-order Fractions (0 = never generated).
    strikes=False disables damage evidence (spectator logs carry no own |request|)."""

    def __init__(self, *, source: Gen3RandbatSource, dex: ShowdownDex, prior: Mapping[str, Sequence[Fraction]], owner: str,
                 law: int = 3, format_id: str = 'gen3randombattle', strikes: bool = True,
                 simulator_revision: Optional[str] = None):
        if law not in LAW.LAWS:
            raise ValueError('law must be 2 or 3')
        if owner not in ('p1', 'p2'):
            raise ValueError('owner must be p1 or p2')
        self.source, self.dex, self.owner, self.law, self.format_id = source, dex, owner, law, format_id
        # The revision of the simulator that wrote the folded lines; the belief ledger replays its rules.
        self.simulator_revision = simulator_revision
        self.foe = 'p2' if owner == 'p1' else 'p1'
        self.strikes = strikes and law == 3
        self.prior = {k: tuple(Fraction(x) for x in v) for k, v in prior.items()}
        self._logp: dict[str, tuple[Optional[int], ...]] = {}
        self._counts_cache: dict[Any, tuple[Optional[str], Optional[tuple[int, ...]]]] = {}

    # ------------------------------------------------------------------ public API

    def fold(self, lines: Sequence[str]) -> dict[str, MonView]:
        lines = tuple(lines)
        return self._pass(lines, {len(lines) - 1})[len(lines) - 1] if lines else {}

    def decision_points(self, lines: Sequence[str], *, points: str = 'requests') -> list[tuple[int, dict[str, MonView]]]:
        """(line index, state after that line) for every owner decision request of a game; points='turns' uses every
        |turn| line instead (spectator logs have no requests)."""
        lines = tuple(lines)
        if points == 'turns':
            decisions = [i for i, line in enumerate(lines) if line.startswith('|turn|')]
        else:
            decisions = [i for i, line in enumerate(lines) if line.startswith('|request|') and _is_decision(line)]
        if not decisions:
            return []
        states = self._pass(lines, set(decisions))
        windows = [(s['line'], s.get('last', s['line'])) for s in SP.parse_strikes(lines, self.owner, include_outgoing=True)] \
            if self.strikes else []
        out = []
        for d in decisions:
            if any(start < d < end for start, end in windows):
                out.append((d, self._pass(lines[:d + 1], {d})[d]))   # the prefix judges the open window as closed
            else:
                out.append((d, states[d]))
        return out

    # ------------------------------------------------------------------ the pass

    def _pass(self, lines: tuple, snapshots: set) -> dict[int, dict[str, MonView]]:
        at = self._strikes_at(lines)
        run = _Run(self, SP._first_request(lines) or {})
        out: dict[int, dict[str, MonView]] = {}
        for i in range(len(lines)):
            run.step(lines, i, at)
            if i in snapshots:
                out[i] = run.snapshot()
        return out

    def _strikes_at(self, lines: tuple, contexts=None) -> dict[int, list]:
        """Strikes keyed by their hit line (applied before that line is fed: the event-time state)."""
        at: dict[int, list] = {}
        if self.strikes:
            for strike in SP.parse_strikes(lines, self.owner, include_outgoing=True, contexts=contexts):
                at.setdefault(self._hit_line(lines, strike), []).append(strike)
        return at

    def incremental(self) -> 'Incremental':
        """A resumable fold over one growing history (the live host fold): see Incremental."""
        return Incremental(self)

    def _parser(self):
        from .showdown import _ReplayParser
        return _ReplayParser(battle_id='reference', complete_prefix=True,
                             hp_visibility={self.owner: 'exact', self.foe: 'percentage'},
                             simulator_revision=self.simulator_revision)

    def _hit_line(self, lines, strike) -> int:
        """The strike's damage line (the moment of the hit): the event-time state is the state after every earlier line."""
        defender = strike['defender_seat']
        for j in range(strike['line'] + 1, min(len(lines), strike.get('last', strike['line']) + 1)):
            q = lines[j].split('|')
            kind = q[1] if len(q) > 1 else ''
            if len(q) > 2 and _seat(q[2]) == defender and (
                    (kind == '-damage' and not any(x.startswith('[from]') for x in q[4:]))
                    or (kind in ('-activate', '-end') and len(q) > 3 and normalize_id(q[3].split(':', 1)[-1]) == 'substitute')):
                return j
        return strike['line'] + 1

    # ------------------------------------------------------------------ hard facts and the ladder

    def _update_hard(self, mons, beliefs, h6, line, prepared_moves=None) -> None:
        for belief in beliefs:
            key = SP.species_key(belief.species)
            mon = mons.get(key)
            if mon is None:
                mon = self._new_mon(belief)
                if mon is None:
                    continue
                mons[key] = mon
            seen = frozenset(h6.excluded.get(key, ())) if h6 is not None else frozenset()
            prepared = frozenset(prepared_moves.get(key, ())) if prepared_moves else frozenset()
            if belief is mon.belief and seen == mon.h6_seen and prepared == mon.prepared:
                continue
            mon.belief, mon.h6_seen, mon.prepared = belief, seen, prepared
            if self.law == 3 and not mon.original_item:
                original = normalize_id(getattr(belief, 'original_public_item', None) or '')
                if not original and belief.revealed_item and not belief.item_mutated:
                    original = normalize_id(belief.revealed_item)
                mon.original_item = original
            hard = self._hard(belief, mon)
            if self.law == 3:
                before = tuple(h and v for h, v in zip(mon.hard, mon.valid))
                after = tuple(h and v for h, v in zip(hard, mon.valid))
                mon.hard = hard
                if any(a and not b for a, b in zip(after, before)):
                    self._restart(mon, 'growth', line, conflict=False)
                self._support(mon, line)   # eager: a contradiction restarts now, before any later verdict
            else:
                mon.hard = hard

    def _new_mon(self, belief) -> Optional[MonState]:
        universe = self.source.universe_for(belief.species)
        if universe is None:
            return None
        canonical = canonical_gen3_randbat_species_id(belief.species)
        prior = self.prior.get(canonical)
        if prior is None or len(prior) != len(universe.variants):
            raise ValueError(f'prior row missing or misaligned for {canonical}')
        if canonical not in self._logp:
            self._logp[canonical] = LAW.logp_row(prior)
        n = len(universe.variants)
        return MonState(key=SP.species_key(belief.species), canonical=canonical, species=belief.species,
                        variants=tuple(universe.variants), valid=tuple(p > 0 for p in prior), prior=prior,
                        logp=self._logp[canonical], hard=(True,) * n, evid=[True] * n, loglik=[0] * n, lik=[Fraction(1)] * n)

    def _hard(self, belief, mon) -> tuple[bool, ...]:
        abilities = tuple(belief.ruled_out_abilities) + tuple(sorted(mon.h6_seen))
        law3 = self.law == 3
        out = []
        for variant in mon.variants:
            ok = variant.matches(revealed_moves=tuple(belief.revealed_moves) + tuple(sorted(mon.prepared)),
                                 revealed_ability=belief.revealed_ability,
                                 revealed_item=None if (belief.item_mutated or law3) else belief.revealed_item,
                                 ruled_out_abilities=abilities, ruled_out_items=belief.ruled_out_items)
            if ok and law3 and mon.original_item and normalize_id(variant.item) != mon.original_item:
                ok = False
            out.append(ok)
        return tuple(out)

    def _restart(self, mon, cause, line, *, conflict) -> None:
        mon.evid, mon.loglik, mon.lik = [True] * mon.n, [0] * mon.n, [Fraction(1)] * mon.n
        mon.conflict = mon.conflict or conflict
        mon.restarts[cause] = mon.restarts.get(cause, 0) + 1
        mon.ledger.append(dict(kind='restart', cause=cause, line=line))

    def _support(self, mon: MonState, line=None) -> tuple[bool, ...]:
        """The support ladder (PREREG v2 1.1); a contradiction restarts the evidence."""
        hv = tuple(h and v for h, v in zip(mon.hard, mon.valid))
        if self.law == 3 and any(hv) and not any(a and e for a, e in zip(hv, mon.evid)):
            self._restart(mon, 'contradiction', line, conflict=True)
        s = tuple(a and e for a, e in zip(hv, mon.evid)) if self.law == 3 else hv
        if any(s):
            mon.mode, mon.reason = 'normal', LAW.RESOLVED
            return s
        if any(mon.hard):
            # Law 3's conflict bit is sticky fold state; law 2 has no fold state, so its bit is the current rung only
            # (_view), as the device projects it.
            mon.mode, mon.reason = 'never-generated', LAW.INCONSISTENT
            if self.law == 3:
                mon.conflict = True
            return mon.hard
        mon.mode, mon.reason = 'inconsistent', LAW.INCONSISTENT
        return (True,) * mon.n

    # ------------------------------------------------------------------ strikes

    def _strike(self, mon: MonState, strike, own_team, hit: int) -> None:
        support = self._support(mon, hit)
        reason, counts = strike['reason'], None
        entry = dict(kind='strike', line=strike['line'], hit=hit, move=strike['move'],
                     direction='out' if strike.get('observation_kind') == 'public-hp' else 'in',
                     observation=strike.get('observation_kind'), support=_bits(support))
        if reason is None:
            if mon.mode != 'normal' or not any(support):
                reason = 'no-support'
            elif sum(support) == 1:
                # S1: a one-variant support is evaluated but never edits state. Its own core-unsupported / ambiguous /
                # effectiveness verdict keeps it plain single-variant; a clean evaluation fitting 0 rolls sets the bit.
                found, counts = self._counts(mon, strike, support, own_team)
                v = support.index(True)
                entry['counts'] = list(counts) if counts is not None else None
                if found is None and counts[v] == 0:
                    mon.conflict = True
                    entry['reason'] = 'single-variant-off-model'
                else:
                    entry['reason'] = 'single-variant'
                mon.ledger.append(entry)
                return
            else:
                reason, counts = self._counts(mon, strike, support, own_team)
                if reason is None and self._guarded(mon, support, strike):
                    reason, counts = 'engine-unmodeled', None
        entry['reason'] = reason or ''
        entry['counts'] = list(counts) if counts is not None else None
        if reason is not None:
            mon.ledger.append(entry)
            return
        if not any(counts[v] > 0 for v, alive in enumerate(support) if alive):
            mon.conflict = True
            entry['reason'] = LAW.OFF_MODEL
            mon.ledger.append(entry)
            return
        for v, alive in enumerate(support):
            if not alive:
                continue
            c = counts[v]
            if c > 0:
                mon.loglik[v] += LAW.LOG_Q[c]
                mon.lik[v] *= Fraction(c, LAW.ROLLS)
            else:
                mon.evid[v], mon.loglik[v], mon.lik[v] = False, 0, Fraction(0)
        entry['admitted'] = True
        entry['excluded'] = _bits([alive and counts[v] == 0 for v, alive in enumerate(support)])
        mon.ledger.append(entry)

    def _counts(self, mon, strike, support, own_team):
        # The key carries everything the roll counts read: the strike's own observation and public context (move,
        # weather, crit, Pursuit, effectiveness, the context's stages and statuses), the support, the subject and the
        # owner's team facts. A history that does not extend the previous one also clears the cache (Incremental.state).
        key = (strike['line'], strike.get('observation_kind'), strike.get('observed'), strike.get('after_percent'),
               strike.get('sub_hp'), strike.get('ko'), strike.get('crit'), strike.get('hp_before'), strike.get('maxhp'),
               strike.get('move'), strike.get('weather'), strike.get('pursuit'), strike.get('eff'), strike.get('sleep_talk'),
               strike.get('attacker'), strike.get('defender'), repr(strike.get('context')), tuple(support), mon.key,
               _team_key(own_team))
        if key not in self._counts_cache:
            self._counts_cache[key] = SP._counts(strike, mon.species, mon.variants, list(support), own_team,
                                                 source=self.source, dex=self.dex)
        return self._counts_cache[key]

    def _guarded(self, mon, support, strike) -> bool:
        """R6's engine-gap guard: an incoming strike is refused when a support variant holds a gap item that boosts its
        version of the move's type (or a gap ability); outgoing strikes are never guarded (the subject defends)."""
        if not (LAW.ENGINE_GAP_ITEMS or LAW.ENGINE_GAP_ABILITIES) or strike.get('observation_kind') == 'public-hp':
            return False
        from .set_posterior_tables import _move_view
        move = tier2.canonical_move_id(strike['move'])
        for v, alive in zip(mon.variants, support):
            if not alive:
                continue
            if normalize_id(v.ability) in LAW.ENGINE_GAP_ABILITIES:
                return True
            item = normalize_id(v.item)
            if item in LAW.ENGINE_GAP_ITEMS:
                participant = SP._variant_participant(self.source, mon.species, v)
                info = None if participant is None else _move_view(self.dex, move, participant)[1]
                if info is not None and info.type == LAW.ENGINE_GAP_ITEM_TYPES.get(item):
                    return True
        return False

    def _view(self, mon: MonState) -> MonView:
        support = self._support(mon)
        law3 = self.law == 3
        if mon.mode != 'normal':
            weights = LAW.uniform(support)
            exact = tuple(Fraction(1, sum(support)) if x else Fraction(0) for x in support)
            binds = False
        else:
            loglik = mon.loglik if law3 else [0] * mon.n
            weights = LAW.weights(support, loglik, mon.logp)
            binds = LAW.floor_binds(support, loglik, mon.logp)
            exact = LAW.exact(support, mon.prior, mon.lik if law3 else [Fraction(1)] * mon.n)
        loglik = tuple(l if s else 0 for l, s in zip(mon.loglik, support)) if law3 else (0,) * mon.n
        evid = tuple(mon.evid) if law3 else (True,) * mon.n
        b = mon.belief
        facts = () if b is None else (
            ('revealed_moves', tuple(normalize_id(m) for m in b.revealed_moves)),
            ('revealed_ability', normalize_id(b.revealed_ability or '')), ('revealed_item', normalize_id(b.revealed_item or '')),
            ('item_mutated', bool(b.item_mutated)), ('ruled_out_items', tuple(sorted(normalize_id(x) for x in b.ruled_out_items))),
            ('ruled_out_abilities', tuple(sorted(normalize_id(x) for x in b.ruled_out_abilities))),
            ('h6', tuple(sorted(mon.h6_seen))), ('active', bool(b.active)), ('condition', b.condition or ''))
        conflict = mon.conflict if law3 else mon.mode == 'never-generated'
        return MonView(mon.key, mon.species, self.law, mon.hard, evid, support, loglik, conflict, mon.reason, mon.mode,
                       weights, exact, binds, mon.original_item, tuple(sorted(mon.restarts.items())), tuple(mon.ledger), facts)


class _Run:
    """The reference pass as resumable state: the protocol parser, the belief engine, the H6 scan and the per-mon law
    state after the lines fed so far. `clone` copies the mutable per-battle state and shares the immutable source."""

    def __init__(self, ref: Reference, request: Mapping):
        self.ref, self.request = ref, request
        self.own_team = tier2.own_team_from_request(request)
        self.engine = PublicBattleBeliefEngine(format_id=ref.format_id, set_source=ref.source,
                                               item_belief_narrowing=ref.law == 3,
                                               simulator_revision=ref.simulator_revision)
        self.parser = ref._parser()
        self.h6 = _H6(ref.owner, ref.foe, request, ref.dex) if ref.law == 3 else None
        self.mons: dict[str, MonState] = {}
        self.fed = 0
        # Focus Punch is public from its start-of-turn `-singleturn|X|move: Focus Punch` line, before its `|move|` line;
        # the device and B2 reveal it there (the preparation move hook), so the law's hard facts do too.
        self.active: dict[str, str] = {}
        self.prepared: dict[str, set] = {}

    def step(self, lines: tuple, i: int, at: Mapping[int, list]) -> None:
        ref, line = self.ref, lines[i]
        for strike in at.get(i, ()):
            mon = self.mons.get(strike['posterior_key'])
            if mon is not None:
                ref._strike(mon, strike, self.own_team, i)
        q = line.split('|')
        if len(q) > 3 and q[1] in ('switch', 'drag', 'replace') and q[2][:2] in ('p1', 'p2'):
            self.active[q[2][:2]] = q[3].split(',')[0]
        elif (len(q) > 3 and q[1] == '-singleturn' and q[2][:2] == ref.foe and normalize_id(q[3].split(':', 1)[-1]) == 'focuspunch'
              and ref.foe in self.active):
            key = SP.species_key(self.active[ref.foe])
            belief = next((b for b in self.engine.snapshot().side(ref.foe) if SP.species_key(b.species) == key), None)
            if belief is not None and not getattr(belief, 'transformed', False):
                self.prepared.setdefault(key, set()).add('focuspunch')
        self.parser.feed([line])
        if self.h6 is not None:
            self.h6.line(line)
        events = self.parser.public_events
        for event in events[self.fed:]:
            self.engine.ingest_event(event)
        self.fed = len(events)
        ref._update_hard(self.mons, self.engine.snapshot().side(ref.foe), self.h6, i, self.prepared)

    def snapshot(self) -> dict[str, MonView]:
        # The unresolved belief: boundary resolution only adds the no-Intimidate-trigger exclusion, which removes no
        # variant at the pin (every Intimidate species has no other ability), and reading it here would make the next
        # line's unresolved belief look like growth.
        locked = self.engine._stay_locked_move   # belief key -> the stay's first freely selected move (H5)
        out = {}
        for belief in self.engine.snapshot().side(self.ref.foe):
            mon = self.mons.get(SP.species_key(belief.species))
            if mon is not None:
                out[mon.key] = dataclasses.replace(self.ref._view(mon), stay_move=locked.get(belief.key) or '')
        return out

    def clone(self) -> '_Run':
        twin = copy.copy(self)
        twin.engine = self.engine.clone()
        # The parser's event and line logs only grow and hold immutable entries (frozen events, strings), and its stored
        # requests are replaced, never edited: the twin shares them and copies the containers and the small state.
        shared = {id(event): event for event in self.parser.public_events}
        shared.update((id(payload), payload) for payload in self.parser.requests.values())
        twin.parser = copy.deepcopy(self.parser, shared)
        # The scan's dex is immutable and shared (a deep copy of it is slow, and a catalog's dex holds mapping proxies).
        twin.h6 = None if self.h6 is None else copy.deepcopy(self.h6, {id(self.h6.dex): self.h6.dex})
        twin.mons = {key: dataclasses.replace(mon, evid=list(mon.evid), loglik=list(mon.loglik), lik=list(mon.lik),
                                              restarts=dict(mon.restarts), ledger=list(mon.ledger))
                     for key, mon in self.mons.items()}
        twin.active = dict(self.active)
        twin.prepared = {key: set(moves) for key, moves in self.prepared.items()}
        return twin


class Incremental:
    """The live host fold over one growing history: `state(lines)` equals `Reference.fold(lines)` when `lines` ends at a
    decision, without refolding the prefix. Lines up to the last |turn| line are committed once: every strike window
    closes at a |turn| line (set_posterior._WINDOW_END), so their verdicts are final. The open turn is folded on a clone
    each call, so a window the next lines extend is judged again then, as the reference's refold does. A history that
    does not extend the previous one, or a different first request, restarts the fold."""

    def __init__(self, ref: Reference):
        self.ref = ref
        self.lines: tuple = ()
        self.run: Optional[_Run] = None
        self.committed = 0
        self.contexts = tier2._IncrementalContextFold()

    def state(self, lines: Sequence[str]) -> dict[str, MonView]:
        lines = tuple(lines)
        if not lines:
            return {}
        request = SP._first_request(lines) or {}
        if (self.run is None or len(lines) < len(self.lines) or lines[:len(self.lines)] != self.lines
                or request != self.run.request):
            self.run, self.committed = _Run(self.ref, request), 0
            self.contexts = tier2._IncrementalContextFold()
            self.ref._counts_cache.clear()   # a new history: no strike counts of the previous one survive
        self.lines = lines
        self.contexts.process(lines)   # strike contexts are folded once per line (tier2._strike_contexts)
        at = self.ref._strikes_at(lines, self.contexts.contexts)
        turn = max((i for i in range(self.committed, len(lines)) if lines[i].startswith('|turn|')), default=-1)
        for i in range(self.committed, turn + 1):
            self.run.step(lines, i, at)
        self.committed = max(self.committed, turn + 1)
        if self.committed == len(lines):
            return self.run.snapshot()
        tail = self.run.clone()
        for i in range(self.committed, len(lines)):
            tail.step(lines, i, at)
        return tail.snapshot()


def _team_key(own_team) -> str:
    """A stable fingerprint of the owner's team facts (the counts read our exact stats, items and abilities)."""
    return hashlib.sha256(repr(own_team).encode()).hexdigest()


def _is_decision(line: str) -> bool:
    try:
        request = json.loads(line[len('|request|'):])
    except ValueError:
        return False
    return isinstance(request, Mapping) and bool(request.get('side')) and not request.get('wait')


class _H6:
    """The H6 candidate sub-rules (set_posterior_law.H6_CANDIDATES) read from the protocol. `fired` counts every candidate's
    firings; `excluded` (species key -> abilities proven absent) holds only the `built` ones, by default the
    law version's H6_RULES. Only the two-ability species are scanned for (H6_SPECIES); every rule only removes an ability
    the line proves absent (handlers cited through the gen3 mod chain in PREREG v2 1.3)."""

    def __init__(self, owner, foe, request, dex, built=None):
        self.owner, self.foe, self.dex = owner, foe, dex
        self.built = frozenset(LAW.H6_RULES if built is None else built)
        self.excluded: dict[str, set[str]] = {}
        self.fired: dict[str, int] = {}
        self.active: dict[str, str] = {}
        self.mover: Optional[str] = None
        self.mover_move = ''
        self.water = False
        self.intimidate = False
        own = request.get('side', {}).get('pokemon', []) if isinstance(request, Mapping) else []
        self.own_moves = {normalize_id(m) for mon in own for m in mon.get('moves', ())}

    def _exclude(self, rule, side, *abilities):
        species = self.active.get(side)
        if side != self.foe or not species:
            return
        key = SP.species_key(species)
        allowed = H6_SPECIES.get(key, ())
        hit = {a for a in abilities if a in allowed}
        if hit:
            self.fired[rule] = self.fired.get(rule, 0) + 1
            if rule in self.built:
                self.excluded.setdefault(key, set()).update(hit)

    def line(self, line: str) -> None:
        p = line.split('|')
        if len(p) < 2:
            return
        kind = p[1]
        if kind in ('turn', 'upkeep', ''):
            self.mover, self.water, self.intimidate = None, False, False
            return
        side = _seat(p[2]) if len(p) > 2 else None
        if kind in ('switch', 'drag', 'replace') and side and len(p) > 3:
            self.active[side] = p[3].split(',')[0]
            self.mover, self.water = None, False
            return
        if kind == 'move' and side and len(p) > 3:
            self.mover, self.mover_move = side, tier2.canonical_move_id(p[3])
            self.water = side == self.owner and self._is_water(self.mover_move)
            self.intimidate = False
            return
        if kind == '-ability' and side == self.owner and len(p) > 3 and normalize_id(p[3]) == 'intimidate':
            self.intimidate = True
            return
        if side != self.foe:
            return
        tags = p[3:]
        if kind == '-crit':
            self._exclude('H6a-crit', side, 'battlearmor', 'shellarmor')
        elif kind == '-status' and len(p) > 3:
            status = normalize_id(p[3])
            if status in ('psn', 'tox'):
                self._exclude('H6b-poison', side, 'immunity')
            elif status == 'slp':
                self._exclude('H6c-sleep', side, 'insomnia')
        elif kind == '-damage':
            if any(normalize_id(x) == 'fromrecoil' for x in tags):
                if not (self.mover == side and self.mover_move == 'struggle'):
                    self._exclude('H6d-recoil', side, 'rockhead')
            elif not any(x.startswith('[from]') for x in tags) and self.mover == self.owner and self.water:
                self._exclude('H6e-water-hit', side, 'waterabsorb')
        elif kind == '-unboost' and (self.mover == self.owner or self.intimidate):
            self._exclude('H6f-foe-unboost', side, 'clearbody')

    def _is_water(self, move: str) -> bool:
        """Our move's type is Water (Hidden Power resolves to our own set's typed id)."""
        if move.startswith('hiddenpower'):
            typed = [m for m in self.own_moves if m.startswith('hiddenpower') and len(m) > len('hiddenpower')]
            move = typed[0] if len(typed) == 1 else move
        info = self.dex.move_info(move)
        return info is not None and info.type == 'Water' and info.gen3_category in ('Physical', 'Special')


def p1_context_average(source: Gen3RandbatSource, table) -> dict[str, tuple[Fraction, ...]]:
    """PROVISIONAL prior (stage 0 and tests only): generator weights averaged uniformly over the 16 team contexts. Exact
    for the 190 context-free species; the 30 context-dependent ones need P2's exact context marginals."""
    out = {}
    for key in source.universes:
        row = table.species[key]
        out[key] = tuple(Fraction(sum(ctx[v] for ctx in row.contexts), 16 * row.denominator) for v in range(len(row.variant_ids)))
    return out


def context_free(table) -> frozenset[str]:
    """Species whose generator weights do not depend on the team context (P1 exact from the table alone)."""
    return frozenset(key for key, row in table.species.items() if all(ctx == row.contexts[0] for ctx in row.contexts))
