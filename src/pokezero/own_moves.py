"""Our own Pokemon's real movesets and exact PP from the owner's own protocol history (V2 ``self_moves``).

The owner knows its PP exactly: every move request carries the active Pokemon's ``pp``/``maxpp``, and a benched
Pokemon's PP is its latest active snapshot minus the public charges since. This is
``gpu_engine.phase_d_constructor_rules.own_pp_carry``'s rule, the PP the protocol constructor gives its engine worlds,
ported here PER POKEMON so that the encoders (the Python encoder and B2) and the worlds read one quantity. Where
own_pp_carry refuses the whole team, a Pokemon whose PP the history cannot state gets ``pp=None`` with that reason; a
history that fails a team-wide precondition gives every Pokemon ``pp=None`` with the reason. Where own_pp_carry succeeds,
the PP of every non-transformed Pokemon is exactly its result (tests/test_own_moves.py pins this).

The moves are the REAL moveset, never Transform's copies: a transformed active's request lists the copied move slots
(5 PP each), so the real set is taken from the owner's battle-start request (``side.pokemon[i].moves``, which predates
any Transform), and a transformed Pokemon's PP is its own ledger as the ``-transform`` line found it (own_pp_carry's
``base``, which it restores at switch-out). Without a battle-start request in the history the current request's moves are
used unless that Pokemon is transformed, in which case its moves and PP are unknown (empty moves, ``pp=None``).

Pressure's extra PP follows the move's target AT ITS DECLARATION: Curse reaches the foe only when its user is Ghost by its
public types at that line (FieldTypes: species typing, a standing typechange, Transform's copy), never by its final type;
where the history cannot say, that Pokemon's PP refuses (CURSE_TARGET_UNAVAILABLE).

Move ids are canonical request ids (``return102`` -> ``return``; Hidden Power keeps its type, ``hiddenpowerfire``), the
belief:possible_move labels; PP is looked up under own_pp_carry's key (Hidden Power generic). Pure Python, no JAX.
"""
from __future__ import annotations

import json
from typing import Callable, Mapping, NamedTuple, Sequence

from .belief import (
    _CALLER_MOVES,
    _GEN3_GHOST_SPECIES,
    _NEVER_PRESSURED_POOL_MOVES,
    _called_move_source,
    _pressure_targets_foe,
    SimulatorRevisionError,
    _registered_simulator_revision,
    replay_rules_of,
)
from .dex import normalize_id
from .tier2 import canonical_move_id

__all__ = ("OwnMoveHistory", "OwnMoveState", "own_move_states", "move_label", "move_key", "pressure_species", "switch_in_ability")


_PRESSURE_SPECIES_CACHE: dict = {}


def pressure_species(source) -> frozenset:
    """The species whose every set in the BOUND set source has Pressure: Gen 3 never announces Pressure on switch-in, but
    against one of these foes the extra PP charge is public through its species (a species with some other ability among
    its sets, such as Aerodactyl's Rock Head, stays unknown until announced).

    `source` is the set source the caller is bound to: a Gen3RandbatSource (its universes) or the encoder catalog's
    compiled public source (public_belief.SourceTables: species names and variants), whose sets are that source's.
    Cached per source object."""
    held = _PRESSURE_SPECIES_CACHE.get(id(source))
    if held is not None and held[0] is source:
        return held[1]
    universes = getattr(source, "universes", None)
    if universes is not None:
        rows = ((key, universe.variants) for key, universe in universes.items())
    elif hasattr(source, "species_names") and hasattr(source, "variants"):
        rows = zip(source.species_names[1:], source.variants[1:])
    else:
        raise TypeError(f"pressure_species needs a bound set source, got {type(source).__name__}")
    species = frozenset(normalize_id(name) for name, variants in rows
                        if variants and all(normalize_id(v.ability or "") == "pressure" for v in variants))
    if len(_PRESSURE_SPECIES_CACHE) >= 16:
        _PRESSURE_SPECIES_CACHE.pop(next(iter(_PRESSURE_SPECIES_CACHE)))
    _PRESSURE_SPECIES_CACHE[id(source)] = (source, species)
    return species


def _species_set(value) -> frozenset:
    if type(value) is not frozenset or not all(type(name) is str for name in value):
        raise TypeError("pressure_species must be the bound source's frozenset of species ids (own_moves.pressure_species)")
    return value


def switch_in_ability(details: str, *, pressure_species: frozenset) -> str:
    """The ability a switch / drag / replace line makes public before any announcement: Pressure for a species whose
    every set in the bound source has it (`pressure_species`, own_moves.pressure_species(source)), else none."""
    return "pressure" if normalize_id(str(details).split(",", 1)[0]) in _species_set(pressure_species) else ""


class OwnMoveState(NamedTuple):
    ident: str                      # the request row's identity (casefolded name after the side prefix)
    moves: tuple[str, ...]          # canonical real-set move ids (labels), request order; () when unknown
    pp: tuple[int, ...] | None      # exact remaining PP per move, same order; None when the history cannot state it
    reason: str                     # '' when pp is exact, else the refusal code (own_pp_carry's names)


def move_label(value: str) -> str:
    """A request move id as the move it names: Return/Frustration (and Hidden Power from gen 6) lose the resolved-power
    suffix (``tier2.canonical_move_id``'s rule); Hidden Power keeps its type."""
    return canonical_move_id(value)


def move_key(value: str) -> str:
    """own_pp_carry's PP key (``phase_d_constructor_rules._move_key``): Hidden Power generic, others canonical."""
    value = normalize_id(value)
    return "hiddenpower" if value.startswith("hiddenpower") else canonical_move_id(value)


def _identity(value: str) -> str:
    return str(value).split(":", 1)[-1].strip().casefold()


class FieldAbilities:
    """The abilities the owner knows on the field, for Pressure's charge on its own moves.

    The foe active's ability is public through its species (switch_in_ability) or an -ability / -endability line. The
    owner also knows its own members' abilities: its requests carry each member's base ability, and -ability /
    -endability lines on its side show a change, which lasts until that member leaves the field. Those two facts let
    the owner follow a copy between the actives that the wire does not print:
    - ``-transform|<foe>|<owner's active>``: the foe takes the owner's active's ability (Transform copies it);
    - ``-transform|<owner's active>|<foe>``: the owner's active takes the foe's known ability;
    - a Skill Swap between the two actives (Gen 3 prints it with blank abilities): they exchange abilities.
    Trace and Role Play print their copy as a public -ability line.
    """

    def __init__(self, owner: str, *, pressure_species: frozenset):
        self.owner = owner
        self.foe = "p2" if owner == "p1" else "p1"
        self.pressure_species = _species_set(pressure_species)
        self.active: dict = {}
        self.foe_ability = ""
        self.own_base: dict = {}
        self.own_changed: dict = {}

    def foe_has_pressure(self) -> bool:
        return self.foe_ability == "pressure"

    def own_ability(self, identity: str) -> str:
        return self.own_changed.get(identity, self.own_base.get(identity, ""))

    def request(self, rows) -> None:
        for row in rows:
            self.own_base[_identity(row.get("ident", ""))] = normalize_id(row.get("ability") or row.get("baseAbility") or "")

    def line(self, p) -> None:
        kind = p[1] if len(p) > 1 else ""
        if kind in ("switch", "drag", "replace") and len(p) > 3:
            side, identity = p[2][:2], _identity(p[2])
            if side == self.owner:
                previous = self.active.get(side)
                if previous is not None and previous != identity:
                    self.own_changed.pop(previous, None)
            else:
                self.foe_ability = switch_in_ability(p[3], pressure_species=self.pressure_species)
            self.active[side] = identity
        elif kind in ("-ability", "-endability") and len(p) > 3:
            side, identity = p[2][:2], _identity(p[2])
            if self.active.get(side) != identity:
                return
            value = normalize_id(p[3]) if kind == "-ability" else ""
            if side == self.owner:
                self.own_changed[identity] = value
            else:
                self.foe_ability = value
        elif kind == "-transform" and len(p) > 3:
            source, target = p[2], p[3]
            if source[:2] == self.foe and target[:2] == self.owner and self.active.get(self.owner) == _identity(target):
                self.foe_ability = self.own_ability(_identity(target))
            elif source[:2] == self.owner and target[:2] == self.foe and self.active.get(self.owner) == _identity(source):
                self.own_changed[_identity(source)] = self.foe_ability
        elif kind == "-activate" and len(p) > 3 and normalize_id(p[3]) in ("moveskillswap", "skillswap"):
            target = next((t[5:].strip() for t in p[4:] if t.startswith("[of] ")), "")
            sides = {p[2][:2]: _identity(p[2]), target[:2]: _identity(target)}
            own = sides.get(self.owner)
            if own is not None and self.foe in sides and self.active.get(self.owner) == own:
                self.foe_ability, self.own_changed[own] = self.own_ability(own), self.foe_ability
        elif kind == "faint" and len(p) > 2 and p[2][:2] == self.owner:
            self.own_changed.pop(_identity(p[2]), None)


# The refusal of a Curse whose Pressure target the history cannot decide (FieldTypes.is_ghost is None).
CURSE_TARGET_UNAVAILABLE = "OWN_PP_CURSE_TARGET_UNAVAILABLE"
# The moves whose Pressure target is decided at the declaration from the user's types (Curse; the static set holds its
# non-Ghost form only).
DYNAMIC_TARGET_MOVES = frozenset({"curse"})


class FieldTypes:
    """Each side's active Pokemon's public Ghost status at the current point of a protocol history, for Curse's Pressure
    target. Curse reaches the foe exactly when its user is Ghost by its CURRENT types at the moment of use
    (data/mods/gen4/moves.ts:271-281, inherited by Gen 3; Gen 3's useMove runs it before the DeductPP loop,
    data/mods/gen3/scripts.ts:163-210). A reader folds every line in order and asks at the |move| line, the declaration;
    the answer never comes from the final state.

    - |switch| / |drag| / |replace|: the arriving species' own typing (belief._GEN3_GHOST_SPECIES; the details field's
      species), every overlay cleared (a typechange and Transform's copy end when the Pokemon leaves the field);
    - |-start|X|typechange|T (Color Change, Conversion, Conversion 2, Camouflage): X's types are T ('/'-separated), as
      belief.py reads the line; |-end|X|typechange: back to X's species typing;
    - |-transform|X|Y: X takes Y's CURRENT types (sim/pokemon.ts:1315-1316: transformInto copies
      pokemon.getTypes(true, true)).

    The status is the same information belief.PublicBattleBeliefEngine._is_ghost uses, plus Transform's copy (the
    owner's copied slots and the constructor's copied ledger are charged by it). is_ghost(side) is None when the
    history has not named that side's active, or when a Transform copied from such a side."""

    def __init__(self):
        self.species_ghost: dict = {}     # side -> bool | None, the active's species typing
        self.overlay: dict = {}           # side -> bool | None, a standing typechange or Transform copy

    def is_ghost(self, side: str):
        if side in self.overlay:
            return self.overlay[side]
        return self.species_ghost.get(side)

    def line(self, p) -> None:
        kind = p[1] if len(p) > 1 else ""
        if len(p) < 4 or len(p[2]) < 2:
            return
        side = p[2][:2]
        if kind in ("switch", "drag", "replace"):
            species = normalize_id(str(p[3]).split(",", 1)[0])
            self.species_ghost[side] = (species in _GEN3_GHOST_SPECIES) if species else None
            self.overlay.pop(side, None)
        elif kind == "-start" and normalize_id(p[3]) == "typechange":
            types = [normalize_id(part) for part in (p[4] if len(p) > 4 else "").split("/") if part.strip()]
            if types:
                self.overlay[side] = "ghost" in types
        elif kind == "-end" and normalize_id(p[3]) == "typechange":
            self.overlay.pop(side, None)
        elif kind == "-transform":
            self.overlay[side] = self.is_ghost(str(p[3])[:2])


def pressure_targets_foe(move: str, user_is_ghost) -> bool | None:
    """Whether a used or Sleep-Talk-called move puts the opposing active in pressureTargets: Curse by its user's Ghost
    status at the declaration (None when that is unknown: the caller refuses, CURSE_TARGET_UNAVAILABLE), every other move
    by belief._NEVER_PRESSURED_POOL_MOVES (belief._pressure_targets_foe's rule)."""
    if normalize_id(move) == "curse" and user_is_ghost is None:
        return None
    return _pressure_targets_foe(move, user_is_ghost=bool(user_is_ghost))


def _request(line: str, owner: str) -> Mapping | None:
    """The owner's request packet of a ``|request|`` line; None for another seat's (the env's log interleaves both)."""
    raw = json.loads(line[len("|request|"):])
    side = raw.get("side") if isinstance(raw, dict) else None
    if not isinstance(side, dict) or side.get("id") != owner:
        return None
    return raw


def _end_transform(ledger: dict, base: dict, identity: str) -> None:
    value = base.pop(identity)
    if value is None:
        ledger.pop(identity, None)
    else:
        ledger[identity] = value


def own_move_states(lines: Sequence[str], request: Mapping, *, maximum_pp: Callable[[str], int],
                    pressure_species: frozenset, simulator_revision: str | None) -> tuple[OwnMoveState, ...]:
    """Per row of ``request['side']['pokemon']`` (request order): the real moves and exact PP (module docstring).

    ``lines`` is the owner's protocol history up to and including ``request`` (``|request|`` lines included, another
    seat's requests ignored); ``maximum_pp(key)`` is the catalog max PP of a move key (a Pokemon never active and never
    moved has full PP). ``pressure_species`` is the bound set source's always-Pressure species (pressure_species(source)).
    ``simulator_revision`` is the revision of the simulator that wrote ``lines`` (OwnMoveHistory).
    """
    return OwnMoveHistory(simulator_revision=simulator_revision, pressure_species=pressure_species).states(
        lines, request, maximum_pp=maximum_pp)


class OwnMoveHistory:
    """One encoder's real movesets and PP ledger, continued only from an identical literal prefix."""

    def __init__(self, *, pressure_species: frozenset, simulator_revision: str | None):
        # The bound set source's always-Pressure species (pressure_species(source)); required, never a default list.
        self.pressure_species = _species_set(pressure_species)
        # The revision of the simulator that wrote the history; it selects the revision-dependent charges (the replay-rule
        # registry's record for it, read through belief.replay_rules_of). Without one, a charge that depends on it refuses the team's PP
        # (OWN_PP_SIMULATOR_REVISION_REQUIRED), as own_pp_carry refuses; it is never guessed.
        self.simulator_revision = _registered_simulator_revision(simulator_revision)
        self.lines = None

    def _reset(self, owner, members):
        self.owner, self.members = owner, members
        self.roster = frozenset(members)
        self.real, self.transformed, self.on_field = {}, set(), None
        self.ledger, self.active = {}, {}
        self.abilities = FieldAbilities(owner, pressure_species=self.pressure_species)
        self.types = FieldTypes()
        self.moved, self.base, self.last = set(), {}, None
        self.started = False
        self.pp_reason = ""

    def _update_moves(self, lines):
        owner, real, transformed = self.owner, self.real, self.transformed
        for line in lines:
            p = line.split("|")
            kind = p[1] if len(p) > 1 else ""
            if kind == "request":
                packet = _request(line, owner)
                if packet is None:
                    continue
                for r in packet["side"]["pokemon"]:
                    identity = _identity(r.get("ident", ""))
                    if identity not in transformed and identity not in real:
                        real[identity] = [move_label(m) for m in r.get("moves", ()) if move_label(m)]
            elif kind in ("switch", "drag", "replace") and len(p) > 3 and p[2][:2] == owner:
                if self.on_field is not None and self.on_field != _identity(p[2]):
                    transformed.discard(self.on_field)
                self.on_field = _identity(p[2])
            elif kind == "-transform" and len(p) > 3 and p[2][:2] == owner:
                transformed.add(_identity(p[2]))
            elif kind == "faint" and len(p) > 2 and p[2][:2] == owner:
                transformed.discard(_identity(p[2]))

    def _update_pp(self, lines):
        owner, ledger, active, abilities, types = self.owner, self.ledger, self.active, self.abilities, self.types
        moved, base = self.moved, self.base
        for line in lines:
            p = line.split("|")
            kind = p[1] if len(p) > 1 else ""
            abilities.line(p)
            types.line(p)
            if kind == "request":
                packet = _request(line, owner)
                if packet is None:
                    continue
                self.last = packet
                rows = packet["side"]["pokemon"]
                abilities.request(rows)
                if {_identity(r.get("ident", "")) for r in rows} != self.roster:
                    self.pp_reason = "OWN_PP_REQUEST_IDENTITY_CHANGED"
                    return
                now = [r for r in rows if r.get("active") is True]
                if len(now) != 1:
                    continue
                identity = _identity(now[0]["ident"])
                if packet.get("wait") or any(packet.get("forceSwitch", ())) or packet.get("teamPreview"):
                    continue
                moves = packet.get("active", ())
                moves = moves[0].get("moves", ()) if len(moves) == 1 else ()
                expected = [move_key(m) for m in now[0].get("moves", ())]
                values: dict = {}
                for row in moves:
                    key = move_key(row.get("id", ""))
                    pp, maximum = row.get("pp"), row.get("maxpp")
                    if key in values or type(pp) is not int or type(maximum) is not int or not 0 <= pp <= maximum:
                        values = {}
                        break
                    values[key] = pp
                if values and len(expected) == len(set(expected)) and set(values) == set(expected):
                    ledger[identity] = values
                elif not moves or any(move_key(row.get("id", "")) not in ("struggle", "recharge", "solarbeam") for row in moves):
                    ledger[identity] = "OWN_PP_LAST_ACTIVE_REQUEST_UNAVAILABLE"
            elif kind in ("switch", "drag", "replace") and len(p) > 3:
                side = p[2][:2]
                identity = _identity(p[2])
                if side == owner and active.get(side) in base and active[side] != identity:
                    _end_transform(ledger, base, active[side])
                active[side] = identity
                if side == owner and identity not in self.roster:
                    self.pp_reason = "OWN_PP_PUBLIC_IDENTITY_UNAVAILABLE"
                    return
            elif kind == "-transform" and len(p) > 3 and p[2][:2] == owner:
                # A re-transform (a transformed user using its copied Transform: transformInto keeps baseMoveSlots) keeps the
                # first -transform's base; only that one saves the real ledger.
                identity = _identity(p[2])
                value = ledger.get(identity)
                if identity not in base:
                    base[identity] = dict(value) if isinstance(value, dict) else value
            elif kind == "faint" and len(p) > 2 and p[2][:2] == owner and _identity(p[2]) in base:
                _end_transform(ledger, base, _identity(p[2]))
            elif kind == "move" and len(p) > 3 and p[2][:2] == owner:
                identity = _identity(p[2])
                moved.add(identity)
                value = ledger.get(identity)
                if not isinstance(value, dict):
                    continue
                move = move_key(p[3])
                caller = _called_move_source(line)
                # Pressure's target at THIS declaration (Curse by the user's public Ghost status now: FieldTypes).
                # None (CURSE_TARGET_UNAVAILABLE) refuses only where a charge depends on it: a Sleep Talk call or a paid use.
                targets_foe = (pressure_targets_foe(move, types.is_ghost(owner))
                               if abilities.foe_has_pressure() and move != "struggle" else False)
                if targets_foe is None and (caller == "sleeptalk" or caller is None
                                            or (caller == "pursuit" and move == "pursuit")):
                    ledger[identity] = CURSE_TARGET_UNAVAILABLE
                    continue
                if caller == "sleeptalk" and targets_foe:
                    # A foe-targeted move called by Sleep Talk into public Pressure: whether Sleep Talk pays Pressure's
                    # extra PP depends on the simulator revision: the registry's pressure_extra_pp for it.
                    try:
                        rules = replay_rules_of(self.simulator_revision, needed_for="Pressure's PP charge on Sleep Talk")
                    except SimulatorRevisionError:   # no revision named: the team's PP refuses rather than guess
                        self.pp_reason = "OWN_PP_SIMULATOR_REVISION_REQUIRED"
                        return
                    if rules.pressure_extra_pp == "charged_to_pp_bearing_caller":
                        if active.get(owner) != identity or "sleeptalk" not in value:
                            ledger[identity] = "OWN_PP_MOVE_SLOT_UNAVAILABLE"
                            continue
                        value["sleeptalk"] = max(0, value["sleeptalk"] - 1)
                    continue
                if move == "struggle" or caller in _CALLER_MOVES | {"sleeptalk", "lockedmove"}:
                    continue
                # A Pursuit that hits a switching foe prints `|move|..|Pursuit|..|[from] Pursuit`: it is the Pokemon's own
                # Pursuit use, paying 1 PP plus Pressure's extra like any declared move.
                if caller is not None and not (caller == "pursuit" and move == "pursuit"):
                    ledger[identity] = "OWN_PP_MOVE_COST_UNAVAILABLE"
                    continue
                if active.get(owner) != identity or move not in value:
                    ledger[identity] = "OWN_PP_MOVE_SLOT_UNAVAILABLE"
                    continue
                if move in DYNAMIC_TARGET_MOVES:   # Curse: by the user's Ghost status at this declaration
                    cost = 1 + int(targets_foe)
                else:   # every other move: the static set (tests/test_own_moves.py pins this line)
                    cost = 1 + int(abilities.foe_has_pressure() and move not in _NEVER_PRESSURED_POOL_MOVES)
                value[move] = max(0, value[move] - cost)
            if any(token in line.lower() for token in ("spite", "grudge", "leppaberry", "leppa berry")):
                identity = active.get(owner)
                if identity in ledger:
                    ledger[identity] = "OWN_PP_NONMOVE_CHANGE_UNAVAILABLE"

    def states(self, lines, request, *, maximum_pp):
        owner = request["side"]["id"]
        party = request["side"]["pokemon"]
        identities = [_identity(mon.get("ident", "")) for mon in party]
        members = tuple(sorted(identities))
        lines = tuple(lines)
        previous = self.lines
        if (previous is None or owner != self.owner or members != self.members
                or lines[:len(previous)] != previous):
            self._reset(owner, members)
            previous = ()
        # A malformed suffix can raise partway through a fold. The next call must rebuild that carry.
        self.lines = None
        new = lines[len(previous):]
        self._update_moves(new)
        complete = len(identities) == len(self.roster) == 6 and all(identities)
        if complete and not self.pp_reason:
            if self.started:
                self._update_pp(new)
            elif "|start" in new:
                self.started = True
                self._update_pp(lines)
        self.lines = lines
        real, transformed = self.real, self.transformed
        current = {identity: [move_label(m) for m in row.get("moves", ()) if move_label(m)]
                   for identity, row in zip(identities, party)}

        def rows(ledger_value: Callable[[str], object], team_reason: str = "") -> tuple[OwnMoveState, ...]:
            out = []
            for identity in identities:
                if identity in real:
                    moves = real[identity]
                elif identity in transformed:
                    out.append(OwnMoveState(identity, (), None, "OWN_REAL_MOVESET_UNAVAILABLE"))
                    continue
                else:
                    moves = current[identity]
                if team_reason:
                    out.append(OwnMoveState(identity, tuple(moves), None, team_reason))
                    continue
                value = ledger_value(identity)
                keys = [move_key(m) for m in moves]
                if not isinstance(value, dict):
                    out.append(OwnMoveState(identity, tuple(moves), None, value or "OWN_PP_LAST_ACTIVE_REQUEST_UNAVAILABLE"))
                elif set(value) != set(keys):
                    out.append(OwnMoveState(identity, tuple(moves), None, "OWN_PP_REQUEST_MOVESET_DIFFERS"))
                else:
                    out.append(OwnMoveState(identity, tuple(moves), tuple(int(value[k]) for k in keys), ""))
            return tuple(out)
        if not self.started:
            return rows(lambda _: None, "OWN_PP_COMPLETE_UNIQUE_START_HISTORY_REQUIRED")
        if self.pp_reason or self.last != request:
            return rows(lambda _: None, self.pp_reason or "OWN_PP_CURRENT_OWN_REQUEST_REQUIRED")

        def value_of(identity: str) -> object:
            # A transformed Pokemon's real-set PP is its ledger as the -transform line found it (own_pp_carry's base).
            if identity in self.base:
                return self.base[identity]
            if identity not in self.ledger and identity not in self.moved:
                return {move_key(m): int(maximum_pp(move_key(m))) for m in real.get(identity, current[identity])}
            return self.ledger.get(identity)

        return rows(value_of)
