"""First lockstep turn integration; explicitly incomplete, not covered gameplay.

All moves are still flagged placeholders: damaging moves use static type and
power, and only the explicit major-status/self-effect subset is integrated.
Most abilities, switch effects, volatiles and
special move rules are not integrated. Do not use this kernel for strength or
the final throughput/go-no-go table. It supplies the turn/PRNG/array plumbing
needed to integrate those mechanics, with placeholder use returned explicitly.
"""
from __future__ import annotations

from typing import NamedTuple
from . import engine_device_public_hooks as device_public
from . import engine_device_public_port as public_port

import jax
import jax.numpy as jnp
from . import engine_pinch_item_callbacks as pinch_callbacks
import numpy as np
from . import residual_order
from . import residual_volatiles   # Gen 3 batch W13: Ingrain, Nightmare, Ghost Curse, Memento (M09b module, frozen)
from . import mechanics as m
from . import action_history as history
from . import items as held
from . import berries as berry_rules   # Gen 3 batch W19: the I2 residual 10/4 berries and the nature provenance check
from . import weather as climate
from . import absorption as absorb
from . import entry as arrival
from . import combat as traits
from . import pressure as pp_cost
from . import sustain as recovery
from . import damage_moves as special_hits
from . import variable_moves as variable
from . import pursuit as intercepts
from . import baton as passing
from . import phazing as dragging
from . import linked_traps as linking
from . import critical as crits
from . import secondary as secondaries
from . import sleep_talk as talking
from . import self_destruct as exploding
from . import encore as repeating
from . import solar_beam as charging
from . import focus_punch as focusing
from . import infatuation
from . import transform as shift
from . import forecast as forecasting
from . import ohko as ohko_rules
from . import formula_moves as formula_rules
from . import side_conditions as side_rules
from . import random_power
from . import multihit as multihit_rules
from . import held_extra as held_rules
from . import power_markers   # Gen 3 batch W14: Charge, Mud Sport, Water Sport, Rage (M09c module, frozen)
from . import berries   # Gen 3 batch W09 (WIRE-RULINGS I1): status-cure berries, Persim, Leppa (module I1-mod)
from . import item_transfer   # Gen 3 batch W24 (WIRE-RULINGS M10): Thief, Covet, Recycle, Mail and the lastItem write
from . import future_attack as delayed
from . import gated_moves as gated
from . import stockpile as stockpiling   # Gen 3 batch W16: Stockpile, Spit Up, Swallow (M09d module, frozen)
from . import special_damage   # Gen 3 batch W17: Low Kick, Fury Cutter, Beat Up, High Jump Kick, Jump Kick (M11d)
from . import party_order      # Gen 3 batch W17: the one current party order (gate G1)
from . import copy_moves   # Gen 3 batch W26 (M13 module, frozen: M13.R8 "No further helper algorithm change is required")
from . import reflect_steal as interception   # Gen 3 batch W27 (M15 module, frozen): Snatch / Magic Coat
from . import callers as caller_rules
from . import caller_wire
from .markers import FORESIGHT as _W05_FORESIGHT
from . import two_turn as two_turn_rules   # Gen 3 batch W07 (WIRE-RULINGS M04; module two_turn.py frozen)
from . import markers as marker_rules   # Gen 3 batch W11: Lock-On, Mind Reader, Foresight, Odor Sleuth, Minimize (M09a module, frozen)
from . import request_law
from . import restrictions as restriction_rules   # Gen 3 batch W10: Taunt, Torment, Disable, Imprison, Spite, Grudge (M08 module, frozen)
from .effects import MoveEffects, from_metadata as effects_from_metadata, stall_success, cure_team, weather_healing
from .state import FLINCH, FOCUS_PUNCH, FOCUS_LOST, BattleState, bench_indices, empty_state, forced_seats, legal_actions, usable_moves
from .state import DESTINY_BOND, ATTRACT, TRUANT
# Gen 3 batch W06 (WIRE-RULINGS M03): the frozen locked-moves module and the one getLockedMove (state.get_locked_move).
from . import locked_moves as locks
from .state import get_locked_move, active_lock, LOCK_SLOT_LEAVES, LOCK_MON_LEAVES
from .state import FOCUS_ENERGY   # Gen 3 batch W18: volatiles.focusenergy, bit 9


class MoveTable(NamedTuple):
    power: jax.Array
    type: jax.Array
    physical: jax.Array
    accuracy: jax.Array
    always_hit: jax.Array
    priority: jax.Array
    type_num: jax.Array
    type_den: jax.Array
    struggle: jax.Array
    effects: MoveEffects | None = None
    items: held.ItemTable | None = None
    weather: climate.WeatherTable | None = None
    entry: arrival.EntryTable | None = None
    absorption: absorb.AbsorptionTable | None = None
    combat: traits.CombatTable | None = None
    pressure: pp_cost.PressureTable | None = None
    sustain: recovery.SustainTable | None = None
    damage_moves: special_hits.DamageMoveTable | None = None
    variable_moves: variable.VariableMoveTable | None = None
    pursuit: intercepts.PursuitTable | None = None
    baton: passing.BatonTable | None = None
    phazing: dragging.PhazingTable | None = None
    linked_traps: linking.TrapTable | None = None
    critical: crits.CriticalTable | None = None
    secondary: secondaries.SecondaryTable | None = None
    sleep_talk: talking.SleepTalkTable | None = None
    self_destruct: exploding.SelfDestructTable | None = None
    encore: repeating.EncoreTable | None = None
    focus_punch: focusing.FocusTable | None = None
    solar_beam: charging.SolarTable | None = None
    public_port: object = None
    infatuation: infatuation.InfatuationTable | None = None
    transform: shift.TransformTable | None = None
    forecast: forecasting.ForecastTable | None = None
    ohko: ohko_rules.OhkoTable | None = None
    formula_moves: formula_rules.FormulaMoveTable | None = None
    side_conditions: side_rules.SideConditionTable | None = None
    # Gen 3 batch W13 (WIRE-RULINGS M09b): name-keyed rows of residual_volatiles. None keeps every old trajectory.
    residual_volatiles: residual_volatiles.ResidualVolatileTable | None = None
    # Gen 3 batch W15 (M11c): the Magnitude, Present and Tri Attack rows (random_power.RandomPowerTable), appended last.
    random_power: random_power.RandomPowerTable | None = None
    # Gen 3 batch W05 (WIRE-RULINGS M01): the multi-hit rows (count, Triple Kick power and re-rolled accuracy, Twineedle's
    # per-hit secondary, per-hit contact incl. Double Kick) and the held_extra rows Triple Kick's later accuracy reads
    # (held_extra.accuracy_hit: Bright Powder / Lax Incense). Appended with a None default; None runs no W05 hit loop.
    multihit: multihit_rules.MultiHitTable | None = None
    held_extra: held_rules.HeldExtraTable | None = None
    # Rage / Leppa + Gen 3 batch W14 (M09c) & W09 (I1): power_markers (41) and berries (42), built when the vocabulary
    # names any member. Appended with None defaults; None keeps every old trajectory.
    power_markers: power_markers.PowerMarkerTable | None = None
    berries: berries.BerryTable | None = None
    # Gen 3 batch W08 (M07): Future Sight / Doom Desire rows (future_attack.from_metadata). Their impact also reads the
    # held_extra rows above (future_attack.hit requires the item-aware accuracy table, no silent default).
    future_attack: delayed.FutureTable | None = None
    # Gen 3 batch W12 (M11b): Dream Eater, Snore, Fake Out, Smelling Salts, Revenge, Weather Ball (gpu_engine/gated_moves.py).
    gated_moves: gated.GatedMoveTable | None = None
    # Gen 3 batch W16 (M09d): the Stockpile, Spit Up and Swallow rows (stockpile.StockpileTable). None keeps every old
    # trajectory (no move reads or writes stockpile_layers).
    stockpile: stockpiling.StockpileTable | None = None
    # Gen 3 batch W06 (WIRE-RULINGS M03): locked_moves.LockTable (kind, slot, Defense Curl), appended at index 46.
    # None keeps every old trajectory (no lock is ever added); the M03 state leaves then stay neutral apart from the
    # charge / recharge stamps.
    locked_moves: locks.LockTable | None = None
    # Gen 3 batch W07 (WIRE-RULINGS M04, X6, X9), appended after W06's field (indices 47-48): the two-turn rows
    # (two_turn.TwoTurnTable) and the complete simulator-derived move-target column (MoveTargets). Both None exactly
    # when the vocabulary holds no two-turn member (_w07_tables): then no Pokemon can hold a semi-invulnerable charge
    # and every old trajectory is kept.
    two_turn: two_turn_rules.TwoTurnTable | None = None
    move_targets: "MoveTargets | None" = None
    # Gen 3 batch W10 (WIRE-RULINGS M08): restrictions.RestrictionTable (kind, is_status, canon with every Hidden Power
    # alias folded, the Struggle id), appended after Wave 6's fields (index 49). None keeps every old trajectory.
    restrictions: restriction_rules.RestrictionTable | None = None
    # Gen 3 batch W11 (WIRE-RULINGS M09a): the markers module's name-keyed rows, appended after W10's field (index 50).
    # None keeps every old trajectory (no lockon / foresight / minimize read or written).
    markers: marker_rules.MarkerTable | None = None
    # Gen 3 batch W17 (WIRE-RULINGS M11d): the five special-damage rows and their species columns (index 51). None runs none of them.
    special_damage: special_damage.SpecialDamageTable | None = None
    # Gen 3 batch W26 (WIRE-RULINGS M13), PROVISIONAL: copy_moves.CopyTable, appended last (index 52). None (no M13 member
    # in the vocabulary) keeps every old trajectory: no copy, ability, type or stage write is reachable.
    copy: copy_moves.CopyTable | None = None
    # Gen 3 batch W27 (WIRE-RULINGS M15): the Snatch / Magic Coat rows (reflect_steal.ReflectStealTable), appended last
    # (index 53). None keeps every old trajectory (no interception, no setter bit).
    reflect_steal: interception.ReflectStealTable | None = None
    # Gen 3 batch W25 (WIRE-RULINGS M12): the caller rows (Metronome, Assist, Mirror Move, Nature Power) and which moves
    # reach gotAttacked (index 54). None dispatches no caller and records nothing.
    callers: caller_wire.CallerWire | None = None


# Gen 3 batch W27 (M15.R1-R3, G9): the one-level redirect inside the step relies on two facts of the Gen 3 data
# (tests/test_gpu_engine_gen3_reflect_steal.py SimulatorDataTests checks them over the whole Gen 3 move list): no move is
# both snatchable and reflectable, and every reflectable move is a Status move (base power 0). The redirect also relies on
# every snatchable move having accuracy true (its stolen copy reads no accuracy coordinate of either side). A table that
# breaks any of these is refused by name here, before any step runs.
W27_INTERCEPT_DOMAIN = 'W27_INTERCEPT_DOMAIN'


def _w27_intercept_domain(metadata):
    rows = metadata["moves"]
    for row in rows:
        if row is None:
            continue
        flags = row.get("flags") or {}
        if flags.get("snatch") and flags.get("reflectable"):
            raise ValueError(f"{W27_INTERCEPT_DOMAIN}: {row.get('id')!r} is both snatchable and reflectable")
        if flags.get("reflectable") and row.get("base_power", 0) != 0:
            raise ValueError(f"{W27_INTERCEPT_DOMAIN}: reflectable {row.get('id')!r} has nonzero base power")
        if flags.get("snatch") and row.get("accuracy", True) is not True:
            raise ValueError(f"{W27_INTERCEPT_DOMAIN}: snatchable {row.get('id')!r} has a numeric accuracy")


# Gen 3 batch W09: the I1 member ids; tables_from_metadata builds berries.from_metadata only when the vocabulary names one.
W09_BERRIES = ("cheriberry", "chestoberry", "pechaberry", "rawstberry", "aspearberry", "persimberry", "leppaberry")
# Gen 3 batch W14: the table is built when the move vocabulary holds any of the four members (power_markers.from_metadata
# then needs the Electric and Fire type ids); a fixture vocabulary without them keeps power_markers None.
W14_MOVES = frozenset(power_markers.USER_VOLATILE_MOVES) | power_markers.RAGE_MOVES


class MoveTargets(NamedTuple):
    """Gen 3 batch W07 (M04.R1): the move-target column the Invulnerability event needs, by vocabulary move id.

    foe: [M] bool, two_turn.foe_targeted over the Showdown `target` strings (Dex.forGen(3) move.target: the metadata
    row's, emitted by generate_teams.cjs, else the committed simulator census's, _w07_target_column); an absent entry for
    a real move, an unknown target string or a row / census disagreement raises at table build.
    retarget: [M] bool, two_turn.retarget_self_unless_ghost (non-Ghost Curse becomes `self` at ModifyMove,
    data/mods/gen4/moves.ts:271-276; useMoveInner re-picks the target, data/mods/gen3/scripts.ts:163-174).
    ghost_type: [] int32, the vocabulary's 'ghost' type id (-1 when absent), for the user's CURRENT types at use."""
    foe: jax.Array
    retarget: jax.Array
    ghost_type: jax.Array


# Gen 3 batch W07 (M04.R3; design note g03 section 1.2): the release-only 30% secondaries, Showdown 24c80eef. Bounce
# secondary {chance: 30, status: 'par'} (data/moves.ts:1743-1746); Sky Attack secondary {chance: 30, volatileStatus:
# 'flinch'} (data/moves.ts:16676-16679). They are rows of the ONE SecondaryTable (secondary.apply reads them like Body
# Slam's and Rock Slide's), installed only with the two-turn table, so they are reached only by a release: the charge
# turn removes the move from `acts` before any hit (two_turn.try_move `starts`). (chance, status, flinch)
W07_SECONDARIES = {"bounce": (30, m.PAR, False), "skyattack": (30, m.NONE, True)}


# Gen 3 batch W07 (M04.R1): the committed simulator census of every Gen 3 move key, Dex.forGen(3) (pokezero's
# damage_calc_extension.MOVE_REGISTRY_PATH; a test there rebuilds it from the pinned simulator and requires the same
# text). Its `census.target` is the same Showdown move.target generate_teams.cjs now emits per row: the column for a pool
# generated before the row field existed. Read on the host at table build only.
W07_MOVE_REGISTRY = ("src", "pokezero", "data", "gen3_move_mechanics.json")   # relative to the repository root
_W07_REGISTRY_TARGETS = None


def _w07_registry_targets():
    global _W07_REGISTRY_TARGETS
    if _W07_REGISTRY_TARGETS is None:
        import json
        from pathlib import Path
        path = Path(__file__).resolve().parents[1].joinpath(*W07_MOVE_REGISTRY)
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != "pokezero.calc_move_registry.v3":
            raise ValueError(f"TARGET_COLUMN_REQUIRED: {path.name} has schema {doc.get('schema')!r}")
        _W07_REGISTRY_TARGETS = {key: record["census"].get("target") for key, record in doc["moves"].items()}
    return _W07_REGISTRY_TARGETS


def _w07_target_column(names, rows):
    """The Showdown move.target column, one entry per vocabulary move. A metadata row's own `target` is used when present
    (generate_teams.cjs); otherwise the committed simulator census's (W07_MOVE_REGISTRY). A row target that disagrees
    with the census raises ValueError (TARGET_COLUMN_MISMATCH). A real move in neither stays None, and
    two_turn.foe_targeted then rejects it: never defaulted (WIRE-RULINGS M04.R1)."""
    census = _w07_registry_targets()
    column = []
    for name, row in zip(names, rows):
        own = None if row is None else row.get("target")
        known = census.get(name)
        if own is not None and known is not None and own != known:
            raise ValueError(f"TARGET_COLUMN_MISMATCH: move {name!r} row target {own!r} != simulator census {known!r}")
        column.append(own if own is not None else known)
    return column


def _w07_tables(metadata, secondary):
    """(two_turn table, MoveTargets, SecondaryTable) for Gen 3 batch W07.

    When the vocabulary holds a two-turn member (two_turn.TWO_TURN_MOVES) the target column is REQUIRED for every real
    move (M04.R1: a missing target silently disables the invulnerability check, so it is rejected, never defaulted):
    each row's own `target`, else the committed simulator census's (_w07_target_column); a move in neither makes
    two_turn.foe_targeted raise ValueError naming it. When no member is in the vocabulary nobody can charge a
    semi-invulnerable move, so the tables are None (the column is still validated if any row carries one): the step is
    then exactly the pre-W07 step."""
    names = list(metadata["vocabulary"]["moves"])
    rows = metadata["moves"]
    members = any(name in two_turn_rules.TWO_TURN_MOVES for name in names)
    supplied = any(row is not None and "target" in row for row in rows)
    if not members and not supplied:
        return None, None, secondary
    column = _w07_target_column(names, rows)
    foe = two_turn_rules.foe_targeted(column, names)
    if not members:
        return None, None, secondary
    types = list(metadata["vocabulary"].get("types", ()))
    targets = MoveTargets(foe, two_turn_rules.retarget_self_unless_ghost(names),
                          jnp.asarray(types.index("ghost") if "ghost" in types else -1, jnp.int32))
    if secondary is not None:
        chance, status, flinch = (np.asarray(secondary.chance).copy(), np.asarray(secondary.status).copy(),
                                  np.asarray(secondary.flinch).copy())
        for i, name in enumerate(names):
            if name in W07_SECONDARIES:
                chance[i], status[i], flinch[i] = W07_SECONDARIES[name]
        secondary = secondary._replace(chance=jnp.asarray(chance, jnp.int32), status=jnp.asarray(status, jnp.int32),
                                       flinch=jnp.asarray(flinch, bool))
    return two_turn_rules.from_metadata(metadata), targets, secondary


def minimize_final_pair(table, move, target_volatile):
    """X9 factor and the lanes whose lifecycle observer needs a modified damage model."""
    num, den = marker_rules.final_factor(table, move, target_volatile)
    return num, den, num != den


def _copy_table(metadata):
    """Gen 3 batch W26: copy_moves.from_metadata when the vocabulary holds any M13 member, else None. Its own refusals
    (type vocabulary, typeless candidates) propagate: a pool with an M13 member and an unusable table is not silently
    built without the M13 rows."""
    names = metadata["vocabulary"]["moves"]
    return copy_moves.from_metadata(metadata) if any(name in names for name in copy_moves.MEMBERS) else None


def tables_from_metadata(metadata: dict) -> MoveTable:
    """Load static pool tables once on the host, never inside the device step."""
    moves = metadata["moves"]
    if len(moves) != len(metadata["vocabulary"]["moves"]):
        raise ValueError("move metadata/vocabulary mismatch")
    for i, row in enumerate(moves[1:], 1):
        if row["id"] != metadata["vocabulary"]["moves"][i]:
            raise ValueError("move table is not vocabulary ordered")
    chart = np.ones((18, 18), dtype=np.float32)
    chart[1:, 1:] = np.asarray(metadata["type_chart"], dtype=np.float32)
    if not np.all(np.isin(chart, [0, .5, 1, 2])):
        raise ValueError("invalid Gen 3 type chart")
    field = lambda key, default: [default if row is None else row[key] for row in moves]
    accuracy = field("accuracy", 100)
    if any(x is not True and (type(x) is not int or not 0 <= x <= 100) for x in accuracy):
        raise ValueError('ACCURACY_DOMAIN: integer accuracy0..100 or always-hit True required')
    _w27_intercept_domain(metadata)
    # Gen 3 batch W12: Fake Out's 100% and Snore's 30% flinch secondaries (data/moves.ts:5108-5111, :17169-17172) join the
    # existing secondary table, so secondary.apply rolls them on the existing secondary coordinate and both planners read
    # the same `secondary.chance` row (with_flinch_rows refuses a member that already has a row). A vocabulary naming none
    # of the six builds no gated table and leaves the secondary table exactly as before (no branch runs: table is None).
    gated_names = (gated.DREAM_EATER, gated.SNORE, gated.FAKE_OUT, gated.SMELLING_SALTS, gated.REVENGE, gated.WEATHER_BALL)
    gated_table = (gated.from_metadata(metadata) if any(n in gated_names for n in metadata["vocabulary"]["moves"])
                   else None)
    _secondary_rows = secondaries.from_metadata(metadata)
    if gated_table is not None:
        _secondary_rows = gated.with_flinch_rows(_secondary_rows, gated_table)
    # Gen 3 batch W07: the two-turn rows, the target column and the release-only secondary rows (_w07_tables), chained
    # after W12's flinch rows so Fake Out / Snore and Bounce / Sky Attack all share the ONE SecondaryTable.
    _w07_two_turn,_w07_targets,_secondary_rows=_w07_tables(metadata,_secondary_rows)
    return MoveTable(
        jnp.asarray(field("base_power", 0), jnp.int32),
        jnp.asarray(field("type", 0), jnp.int32),
        jnp.asarray([x == "Physical" for x in field("category", "Status")]),
        jnp.asarray([100 if x is True else x for x in accuracy], jnp.int32),
        jnp.asarray([x is True for x in accuracy]),
        jnp.asarray(field("priority", 0), jnp.int32),
        jnp.asarray(np.where(chart == .5, 1, chart), jnp.int32),
        jnp.asarray(np.where(chart == .5, 2, 1), jnp.int32),
        jnp.asarray(metadata["vocabulary"]["moves"].index("struggle"), jnp.int32),
        effects_from_metadata(metadata),held.from_metadata(metadata),climate.from_metadata(metadata),
        arrival.from_metadata(metadata),absorb.from_metadata(metadata),traits.from_metadata(metadata),
        pp_cost.from_metadata(metadata),recovery.from_metadata(metadata),special_hits.from_metadata(metadata),
        variable.from_metadata(metadata),intercepts.from_metadata(metadata),passing.from_metadata(metadata),
        dragging.from_metadata(metadata),linking.from_metadata(metadata),crits.from_metadata(metadata),
        _secondary_rows,talking.from_metadata(metadata),exploding.from_metadata(metadata),
        repeating.from_metadata(metadata),focusing.from_metadata(metadata),charging.from_metadata(metadata),public_port.compile_tables(metadata),
        infatuation=infatuation.from_metadata(metadata),transform=shift.from_metadata(metadata),
        forecast=forecasting.from_metadata(metadata),ohko=ohko_rules.from_metadata(metadata),
        formula_moves=formula_rules.from_metadata(metadata),side_conditions=side_rules.from_metadata(metadata),
        residual_volatiles=residual_volatiles.from_metadata(metadata),
        random_power=random_power.from_metadata(metadata),
        multihit=multihit_rules.from_metadata(metadata),held_extra=held_rules.from_metadata(metadata),
        power_markers=(power_markers.from_metadata(metadata)
            if W14_MOVES & set(metadata["vocabulary"]["moves"]) else None),
        # Gen 3 batch W09: the builder's refusals (a missing or misordered PP row, a fractional maxpp) propagate.
        berries=(berries.from_metadata(metadata)
            if any(name in metadata["vocabulary"].get("items", ()) for name in W09_BERRIES) else None),
        future_attack=delayed.from_metadata(metadata),gated_moves=gated_table,
        stockpile=stockpiling.from_metadata(metadata),
        locked_moves=locks.from_metadata(metadata),
        two_turn=_w07_two_turn,move_targets=_w07_targets,
        restrictions=restriction_rules.from_metadata(metadata),markers=marker_rules.from_metadata(metadata),
        special_damage=special_damage.wire_from_metadata(metadata),
        copy=_copy_table(metadata),
        reflect_steal=interception.from_metadata(metadata),
        callers=caller_wire.from_metadata(metadata))


def state_from_pool(pool, team_indices, *, seed=0, table=None) -> BattleState:
    """Initialize a fixed selection of two real teams per battle without redraws."""
    indices = np.asarray(team_indices)
    if (indices.ndim != 2 or indices.shape[1] != 2 or indices.shape[0] == 0
            or indices.dtype.kind not in "iu" or np.any(indices < 0)
            or np.any(indices >= len(pool["species"]))):
        raise ValueError("team_indices must be in-range integers shaped [B,2]")
    state = empty_state(len(indices), seed=seed)
    values = {name: jnp.asarray(pool[name][indices], jnp.int32)
              for name in ("species", "level", "types", "stats", "moves", "pp", "item", "ability",
                           "hidden_power_type", "hidden_power_power")}
    # The pinned random-team generator returns team objects without happiness;
    # Pokemon's constructor defaults these to 255 (not Frustration text-import 0).
    if "happiness" in pool:
        values["happiness"] = jnp.asarray(pool["happiness"][indices], jnp.int32)
    # Gen 3 batch W19 (WIRE-RULINGS "W19: I2", State): `nature` is immutable constructor metadata loaded from the pool
    # (team_pool.FIELDS "nature", vocabulary "natures"). Unlike happiness above there is NO silent default for a real
    # holder: any battle holding an I2 berry must carry a verified known nature for every member (any member can
    # receive the berry by Trick), else berries.verify_nature_provenance raises I2_NATURE_PROVENANCE_MISSING /
    # I2_NATURE_UNKNOWN. The I2 ids come from the engine table, or from the pool's own metadata when no table is given.
    # The leaf is loaded for exactly those battles; every other battle keeps 0 (the registered neutral value), so no
    # existing trajectory, state digest or stored layout changes for a battle without an I2 berry. A pool with neither a
    # table nor metadata is an authored fixture: its leaf stays 0, which is lawful only while it holds no I2 berry.
    natures = np.asarray(pool["nature"])[indices] if "nature" in pool else None
    i2_table = table.items if table is not None and table.items is not None else berry_rules.i2_columns_from_pool(pool)
    if i2_table is not None:
        needs = berry_rules.verify_nature_provenance(i2_table, np.asarray(pool["item"])[indices], natures)
        if needs.any():
            values["nature"] = jnp.asarray(np.where(needs[:, None, None], natures, 0), jnp.int32)
    hp = values["stats"][..., 0]
    state = state._replace(**values, base_types=values["types"], base_ability=values["ability"], hp=hp, max_hp=hp, done=jnp.zeros_like(state.done),
        entry_pending=jnp.ones_like(state.entry_pending))
    # W26 (P6): derive immutable constructor PP Ups from the team's original set moves
    # (copy_moves.constructor_pp_ups), never inferred from current PP. A pool row that carries its own `pp_ups` provenance
    # is taken verbatim (int8, {0, 3} checked on the host). Raw evaluation constructors have no move table yet.
    # Seed the default for occupied set slots and apply the noPPBoosts exclusions at first initialization.
    if "pp_ups" in pool:
        ups = np.asarray(pool["pp_ups"])[indices]
        if ups.shape != tuple(values["moves"].shape) or not np.all(np.isin(ups, (0, copy_moves.PP_UPS))):
            raise ValueError("pool pp_ups must be [N,6,4] with values in {0, 3}")
        state = state._replace(pp_ups=jnp.asarray(ups, jnp.int8))
    elif table is not None and table.copy is not None:
        state = state._replace(pp_ups=copy_moves.constructor_pp_ups(table.copy, values["moves"]))
    elif table is not None and table.berries is not None:
        state = state._replace(pp_ups=copy_moves.constructor_pp_ups(table.berries, values["moves"]))
    elif table is None:
        state = state._replace(pp_ups=jnp.where(values["moves"]>0,copy_moves.PP_UPS,0).astype(jnp.int8))
    return initialize(state,table) if table is not None else state


def _active(value, state, side):
    rows = jnp.arange(state.hp.shape[0])
    return value[rows, side, state.active[rows, side]]


def _crit_holder(state, side):
    """Gen 3 batch W18 (condition 2, one crit function): the attacker's crit operands for critical.is_critical, read from
    ONE state: dict(item=current item, species=current species (transform_species while transformed), focus_energy=its
    FOCUS_ENERGY bit). Every crit site in this module (hit 1, hit 2, the W05 hit loop, the Pursuit interception) passes
    exactly these (critical.attacker, shared with pursuit.intercept_critical)."""
    return crits.attacker(state,side)


def _set_active(value, state, side, update):
    rows = jnp.arange(state.hp.shape[0])
    return value.at[rows, side, state.active[rows, side]].set(update)


def _lock_put(state, side, lock):
    """Gen 3 batch W06: write a locked_moves.Lock ([B,5] / [B] leaves, as state.active_lock(state, side) reads them) back
    to the side's active mon, by name. The module's lane functions change only their own masked lanes."""
    rows = jnp.arange(state.hp.shape[0]);act = state.active[rows, side]
    put = lambda name, value: getattr(state, name).at[rows, side, act].set(jnp.asarray(value, jnp.int32))
    return state._replace(locked_move=put('locked_move', lock.locked_move),
        locked_counter=put('locked_counter', lock.locked_counter), locked_aux=put('locked_aux', lock.locked_aux),
        locked_stamp=put('locked_stamp', lock.locked_stamp), lock_clock=put('lock_clock', lock.lock_clock),
        bide_damage=put('bide_damage', lock.bide_damage), bide_source=put('bide_source', lock.bide_source))


def _lock_stamp_starts(before, after, side):
    """Gen 3 batch W06 (M03.R8 P3): take_stamp for a twoturnmove / mustrecharge that STARTED on the side's active between
    `before` and `after` (charge_move or recharge_counter 0 -> positive), advancing that mon's lock_clock once per start
    in the actual order charge, then recharge (they never start in one action). Ends are zeroed by _lock_stamp_ends."""
    rows = jnp.arange(after.hp.shape[0]);act = after.active[rows, side]
    lock = active_lock(after, side)
    charge_start = (before.charge_move[rows, side, act] == 0) & (after.charge_move[rows, side, act] > 0)
    lock, charge_stamp = locks.take_stamp(lock, charge_start)
    recharge_start = (before.recharge_counter[rows, side, act] == 0) & (after.recharge_counter[rows, side, act] > 0)
    lock, recharge_stamp = locks.take_stamp(lock, recharge_start)
    after = _lock_put(after, side, lock)
    return after._replace(
        charge_stamp=after.charge_stamp.at[rows, side, act].set(
            jnp.where(charge_start, charge_stamp, after.charge_stamp[rows, side, act])),
        recharge_stamp=after.recharge_stamp.at[rows, side, act].set(
            jnp.where(recharge_start, recharge_stamp, after.recharge_stamp[rows, side, act])))


def _lock_stamp_ends(state):
    """Gen 3 batch W06 (M03.R10): each external stamp is zeroed with its payload (abort, removal, expiry, departure,
    faint): charge_stamp with charge_move, recharge_stamp with recharge_counter."""
    return state._replace(charge_stamp=jnp.where(state.charge_move > 0, state.charge_stamp, 0),
        recharge_stamp=jnp.where(state.recharge_counter > 0, state.recharge_stamp, 0))


def _lock_kick_crash(state, side, table, crash_event, *, focus_band, user_hp):
    """Gen 3 batch W06 (WIRE-RULINGS M03.R7, R9; X25): the Bide side of a Jump Kick / High Jump Kick crash on the side's
    active, for W17 (M11d) to call at its crash site with special_damage.CrashEvent and the user's HP BEFORE the crash.

    The event mask is `crash_event.applies` (the Damage event runs, whatever the amount), NOT positive HP loss: an initial
    0 still reaches Bide, adds 0 and records the self source (BIDE_SOURCE_SELF). An activated Focus Band at 1 HP RETURNS
    0 and stops dispatch first (locked_moves.kick_crash_relay). A fainting crash also stores it; the faint union clears it.
    No kick is ported on this base, so nothing calls this yet: tests/test_gpu_engine_gen3_w06.py covers it at helper
    level and its real-kick tests are PENDING-REFIT: W17. The signature is W17's binding seam: do not change it."""
    if table.locked_moves is None:return state
    lock = locks.bide_crash(table.locked_moves, active_lock(state, side), crash=crash_event.amount, hp=user_hp,
        focus_band=focus_band, crashed=crash_event.applies)
    return _lock_put(state, side, lock)


def _copy_and_change(work,table,side,move,acts,hit,draw):
    """Gen 3 batch W26 (WIRE-RULINGS M13.R1-R7; X13, X16, X17, X26), PROVISIONAL: one actor's M13 member on its active.

    acts: the move executes (PP paid); hit: accuracy and, for protect-flag members (Mimic, Sketch, Skill Swap), Protect.
    Target members (Mimic, Sketch, Role Play, Skill Swap, Conversion 2, Psych Up) also need both actives alive; self members
    (Conversion, Camouflage) need the user alive. `draw` is the actor's conversion_type column ([B]), never caller_pick.

    Writes, in Showdown's order:
    - Mimic / Sketch (copy_moves.mimic, .sketch): moves, pp, mimic_restore (int8). The written slot is the Hidden Power
      family's canonical id (CopyTable.copy_key), so the donor's typed alias never reaches the slot (X26); it clears that
      slot's `disabled` bit and, when the side's action-history slot names it, invalidates that slot (-1), as Transform
      does, so a later Encore / history reader never reinterprets it (X16). W10's recorded Disable identity
      (`disable_move`, P11) is NOT allocated here and is not touched: PENDING-REFIT: W10 disable_move.
    - Role Play / Skill Swap (copy_moves.role_play, .skill_swap): Flash Fire's End (FLASH_FIRE cleared) and the Air Lock /
      Cloud Nine End's WeatherChange (forecast.update with the ending suppressor excluded, both actives eligible) run
      BEFORE the new abilities are installed (M13.R6). truant_loaf and the TRUANT bit are untouched (Truant's clock kept);
      no SwitchIn, Intimidate or Trace Start is synthesised.
    - Conversion / Conversion 2 / Camouflage (copy_moves.conversion, .conversion2, .camouflage): the user's types. Conversion
      2 reads the TARGET's last_used_move / last_used_type (lastMoveUsed), never last_move.
    - Psych Up (copy_moves.psych_up): the user's seven stages become the target's; no volatile bit (Focus Energy) is read
      or written. The user is this actor; a Snatch-stolen use (X13 effective user) is W27's: PENDING-REFIT: W27.
    Returns work, the public execution mask and the user and foe ability-change masks for Update."""
    copy=table.copy
    rows=jnp.arange(work.hp.shape[0]);foe=1-side
    user_alive=_active(work.hp,work,side)>0
    targeted=acts & hit & user_alive & (_active(work.hp,work,foe)>0)
    selfish=acts & user_alive
    member=(copy.mimic[move] | copy.sketch[move] | copy.role_play[move] | copy.skill_swap[move] | copy.conversion[move]
        | copy.conversion2[move] | copy.camouflage[move] | copy.psych_up[move])
    acting=acts & member
    # Mimic and Sketch (exclusive by move; Sketch runs on Mimic's pass-through result).
    moves=_active(work.moves,work,side);pp=_active(work.pp,work,side)
    restore=_active(work.mimic_restore,work,side).astype(copy_moves.MIMIC_RESTORE_DTYPE)
    transformed=work.transformed[rows,side]
    target_last=_active(work.last_move,work,foe);target_sub=_active(work.substitute_hp,work,foe)
    mimicked=copy_moves.mimic(copy,move,moves,pp,restore,transformed,target_last,target_sub,eligible=targeted)
    sketched=copy_moves.sketch(copy,move,mimicked.moves,mimicked.pp,mimicked.mimic_restore,transformed,target_last,
        target_sub,eligible=targeted)
    written=mimicked.written | sketched.written
    new_moves=jnp.where(written,copy.copy_key[sketched.moves],sketched.moves).astype(moves.dtype)
    work=work._replace(moves=_set_active(work.moves,work,side,new_moves),
        pp=_set_active(work.pp,work,side,sketched.pp.astype(pp.dtype)),
        mimic_restore=_set_active(work.mimic_restore,work,side,sketched.mimic_restore.astype(copy_moves.MIMIC_RESTORE_DTYPE)),
        disabled=_set_active(work.disabled,work,side,_active(work.disabled,work,side) & ~written))
    slot,valid=history.move_slot(work,side)
    stale=valid & jnp.any(written & (jnp.arange(4)==slot[:,None]),axis=1)
    work=work._replace(last_action_index=work.last_action_index.at[rows,side].set(
        jnp.where(stale,-1,work.last_action_index[rows,side])))
    # Role Play and Skill Swap: End effects first, then the installation.
    user_ability=_active(work.ability,work,side);target_ability=_active(work.ability,work,foe)
    played=copy_moves.role_play(copy,move,user_ability,target_ability,eligible=targeted)
    swapped=copy_moves.skill_swap(copy,move,played.user_ability,played.target_ability,eligible=targeted)
    user_ff=played.user_flash_fire_ends | swapped.user_flash_fire_ends
    target_ff=played.target_flash_fire_ends | swapped.target_flash_fire_ends
    work=work._replace(volatile=_set_active(work.volatile,work,side,
        copy_moves.clear_flash_fire(_active(work.volatile,work,side),user_ff)))
    work=work._replace(volatile=_set_active(work.volatile,work,foe,
        copy_moves.clear_flash_fire(_active(work.volatile,work,foe),target_ff)))
    weather_change=played.weather_change | swapped.weather_change
    if table.forecast is not None and table.weather is not None:
        sides=jnp.arange(2)[None,:];own=jnp.broadcast_to(jnp.asarray(side),rows.shape)[:,None]
        ending=(((sides==own) & (copy.ends_weather[user_ability] & (played.success | swapped.success))[:,None])
            | ((sides==1-own) & (copy.ends_weather[target_ability] & swapped.success)[:,None]))
        work,_=forecasting.update(work,table.forecast,table.weather,eligible=jnp.broadcast_to(weather_change[:,None],
            ending.shape),ending=ending)
    work=work._replace(ability=_set_active(work.ability,work,side,swapped.user_ability))
    work=work._replace(ability=_set_active(work.ability,work,foe,swapped.target_ability))
    # Conversion, Conversion 2, Camouflage: the user's types (exclusive by move).
    types=_active(work.types,work,side)
    converted=copy_moves.conversion(copy,move,_active(work.moves,work,side),types,draw,eligible=selfish)
    converted2=copy_moves.conversion2(copy,move,converted.types,_active(work.last_used_move,work,foe),
        _active(work.last_used_type,work,foe),draw,eligible=targeted)
    camouflaged=copy_moves.camouflage(copy,move,converted2.types,eligible=selfish)
    work=work._replace(types=_set_active(work.types,work,side,camouflaged.types.astype(types.dtype)))
    # Psych Up: all seven stages, nothing else.
    work=work._replace(boosts=_set_active(work.boosts,work,side,copy_moves.psych_up(copy,move,_active(work.boosts,work,side),
        _active(work.boosts,work,foe),eligible=targeted)))
    return work,acting,played.success | swapped.success,swapped.success


def _nightmare_sync(before,after,*,_device_public=None):
    """Gen 3 batch W13 (WIRE-RULINGS M09b.R1; g07_volatile_bits.md bit 18): Nightmare lives only through one unbroken sleep.

    Called right after each status-writing site with the state before and after that site. On every party slot whose
    status changed there, residual_volatiles.nightmare_after_status clears NIGHTMARE: a sleep that ended (cureStatus /
    clearStatus print `-end|X|Nightmare|[silent]`, sim/pokemon.ts:1697-1703, 1778-1783) or a new sleep that started
    (data/mods/gen3/conditions.ts:16-18). A slot whose status did not change keeps its bits, so the clear is local to its
    site. The public tracker drops the 'nightmare' bag entry where an active loses the bit (B2: -end discards it,
    src/pokezero/showdown.py:5355-5356; the [silent] tag is not filtered there)."""
    changed=before.status!=after.status
    cleared=residual_volatiles.nightmare_after_status(after.volatile,after.status,
        sleep_started=(before.status!=m.SLP)&(after.status==m.SLP))
    volatile=jnp.where(changed,cleared,after.volatile)
    if _device_public is not None:
        for side in range(2):
            ended=(((_active(after.volatile,after,side)&jnp.uint32(residual_volatiles.NIGHTMARE))!=0)
                & ((_active(volatile,after,side)&jnp.uint32(residual_volatiles.NIGHTMARE))==0))
            device_public.volatile(_device_public,after,side,'nightmare',jnp.zeros_like(ended),ended)
    return after._replace(volatile=volatile)


def _w19_i2_eat_site_hook(work,side,result):
    """Gen 3 batch W19: the ONE named I2 eat site (berries.I2_EAT_SITE), called right after the residual 10/4 I2 item write.

    eatItem sets lastItem (sim/pokemon.ts:1791-1829 as WIRE-RULINGS W19 cites it). W19 precedes W24, so W24 must retrofit
    its last_item write HERE (WIRE-RULINGS W19 restriction 1; M10.R3; wave plan v3.1 wave 10): `result.eaten` is the [B]
    mask of holders that ate and `result.berry` the eaten item id, on the active of `side`.
    Gen 3 batch W24 (site 3): the hook writes last_item = result.berry where result.eaten, called right after the I2 item
    write with no observer between (the same transition)."""
    return _w24_record(work,side,result.berry,result.eaten)


def _w24_record(state,side,item_before,consumed):
    """Gen 3 batch W24 (WIRE-RULINGS M10.R1-R3; reviewer ruling: the SAME consumption state transition): eatItem / useItem
    set lastItem = the item before clearing it (sim/pokemon.ts:1823-1824, :1864-1865) on `side`'s active POSITION.

    Each real eat / use site calls this immediately after its own item write, inside the same function and before any
    observer, with the item it read before that write and its own site-local eaten / used mask (never a union mask), so no
    later handler sees the cleared item with stale history. Never called for a Knock Off, Thief, Covet, Trick or drag
    removal (takeItem leaves lastItem alone). Persistent: no switch, faint, Baton Pass or drag writes it."""
    return state._replace(last_item=item_transfer.record_at(state.last_item,side,item_before,consumed=consumed))


def _lum_update(state,table,eligible,_status_trace=None,*,_device_public=None,_infatuation_update=True,_source_update=None):
    _nightmare_before=state   # Gen 3 batch W13: a Lum Berry's sleep cure ends Nightmare (_nightmare_sync below)
    if _device_public is not None:_device_before=state
    if _status_trace is not None:
        from . import engine_status_callbacks as status_callbacks
        # Infatuation has no owning lifecycle receipt yet. Refuse any live
        # carried relation before it can activate (even on a pass), be cured,
        # or end on departure. Fresh applications also refuse at their write.
        _status_trace=status_callbacks.unknown(_status_trace,jnp.asarray(eligible)
            & jnp.any((state.volatile&jnp.uint32(ATTRACT))!=0,axis=(1,2)))
    if table.infatuation is not None and _infatuation_update:
        state=infatuation.update(state,table.infatuation,eligible=eligible,source_update=_source_update,_device_public=_device_public)
    if table.items is None:
        if _status_trace is not None:return state,_status_trace
        return state
    for side in range(2):
        result = held.consume_lum(table.items,_active(state.item,state,side),
            _active(state.status,state,side),_active(state.status_counter,state,side),
            _active(state.confusion_counter,state,side),_active(state.hp,state,side),eligible=eligible)
        if _status_trace is not None:
            from . import engine_item_callbacks as item_callbacks
            old_item=_active(state.item,state,side)
            _status_trace=item_callbacks.lum_consumed(_status_trace,side,state.active[:,side],
                old_item,_active(state.status,state,side),result.status,
                (_active(state.confusion_counter,state,side)>0) & (result.confusion==0),
                eligible=result.item!=old_item)
        _w24_lum_before=_active(state.item,state,side)
        for name,value in zip(("item","status","status_counter","confusion_counter"),result):
            state = state._replace(**{name:_set_active(getattr(state,name),state,side,value)})
        state=_w24_record(state,side,_w24_lum_before,result.item!=_w24_lum_before)   # W24: Lum's eatItem (site 5)
        state=state._replace(sleep_skipped=_set_active(state.sleep_skipped,state,side,
            jnp.where(result.status==m.SLP,_active(state.sleep_skipped,state,side),0)),
            rest_origin=_set_active(state.rest_origin,state,side,
                _active(state.rest_origin,state,side) & (result.status==m.SLP)))
    if _device_public is not None:
        device_public.item_changes(_device_public,_device_before,state,jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],)))
    state=_nightmare_sync(_nightmare_before,state,_device_public=_device_public)
    if _status_trace is not None:return state,_status_trace
    return state


def _w05_update(state,table,eligible,*,_device_public=None):
    """Gen 3 batch W05: the per-hit Update of a multi-hit move (data/mods/gen3/scripts.ts:472, eachEvent('Update') after
    EACH hit; WIRE-RULINGS M01.R2). The step's existing Update handlers: Lum (_lum_update) and the existing infatuation
    Update (infatuation.update: the attract condition's source test, Oblivious, Mental Herb), each under the hit's `ran`
    mask. W05 amendment F1: Cute Charm x Mental Herb is admitted, so a relation started by hit h's DamagingHit is cured
    (and the herb consumed) at hit h's own Update, and a later hit may start it again (data/mods/gen3/abilities.ts:18-26,
    data/mods/gen4/items.ts:303-319). The source test runs where this Update runs (source_update = eligible: a real
    simulator Update, never a stand-in for one that has not run). The separate post-move Update after recoil (step,
    source_update=_move_action_ran) is kept. Gen 3 pinch berries are residual-only (items.consume_pinch;
    data/mods/gen3/items.ts), so they are not Update handlers. `eligible` [B] is the hit that ran. A named function so the
    per-hit call sites are countable and replaceable by tests.

    Gen 3 batch W09 on W05 (WIRE-RULINGS I1.R2): the I1 berries (_w09_update) eat at the same per-hit event, after Lum and
    infatuation as at every other Update site: a status or confusion a hit gave is cured before the next hit, a later
    hit may give it again (the berry is then gone), and an attacker whose last PP paid for this move restores it with
    Leppa at hit 1's Update. Every W05 lane is already UNKNOWN on the lifecycle tape, so no status trace is passed."""
    state=_lum_update(state,table,eligible,_device_public=_device_public,_infatuation_update=True,
        _source_update=eligible)
    return _w09_update(state,table,eligible,_device_public=_device_public)


def _w09_update(state,table,eligible,_status_trace=None,*,_device_public=None):
    """Gen 3 batch W09 (WIRE-RULINGS I1; PROVISIONAL): one eachEvent('Update') for the I1 berries on both actives.

    Cheri, Chesto, Pecha, Rawst, Aspear and Persim (berries.consume_status_berry), then Leppa (berries.consume_leppa),
    each only at an Update event: none has onAfterSetStatus (data/items.ts:848-868, 889-909, 4523-4543, 5094-5114,
    292-312, 4544-4562, 3372-3396), so this is never called at the in-move AfterSetStatus Lum site. `eligible` [B] is
    the caller's Update mask (the simulator Update the call site stands for); a holder eats only while it is the side's
    active with HP (eatItem, sim/pokemon.ts:1791-1832). Order inside one Update: side 0's active, then side 1's. The
    simulator runs the holders in speed order (sim/battle.ts:480-486); a berry reads and writes only its own holder's
    item, status, confusion and PP, so the order is unobservable in state (one item per holder).

    Writes per eaten holder: item 0; status NONE and status_counter 0 on a cure (setStatus('') starts a fresh
    statusState); confusion_counter 0 on Persim; a sleep cure resets sleep_skipped and rest_origin as _lum_update does;
    Leppa's pp slot = min(pp + 10, maxpp), maxpp = calculatePP(current move, constructor pp_ups[slot]).
    Nightmare ends through _nightmare_sync (a sleep cure ends it).

    W24 records consumption in last_item for Recycle. The lifecycle writer lacks an I1 receipt. Device
    public: item_changes (-enditem [eat], -curestatus, -end confusion), the Nightmare -end via _nightmare_sync; Leppa's
    -activate|X|item: Leppa Berry|<move>|[consumed] has no device writer and is refused by name
    (device_public.w09_unprojected), never dropped."""
    if table.berries is None:
        if _status_trace is not None:return state,_status_trace
        return state
    eligible=jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],))
    _nightmare_before=state
    _device_before=state
    _w09_eaten=jnp.zeros_like(eligible)      # W24: last_item is written where this is set (status berry, Persim, Leppa)
    _w09_leppa=jnp.zeros_like(eligible)
    for side in range(2):
        old_status=_active(state.status,state,side)
        _w24_cure_before=_active(state.item,state,side)
        cure=berries.consume_status_berry(table.berries,_w24_cure_before,old_status,
            _active(state.status_counter,state,side),_active(state.confusion_counter,state,side),
            _active(state.volatile,state,side),_active(state.hp,state,side),eligible=eligible)
        slept=cure.eaten & (old_status==m.SLP) & (cure.status!=m.SLP)
        state=state._replace(item=_set_active(state.item,state,side,cure.item),
            status=_set_active(state.status,state,side,cure.status),
            status_counter=_set_active(state.status_counter,state,side,cure.counter),
            confusion_counter=_set_active(state.confusion_counter,state,side,cure.confusion),
            sleep_skipped=_set_active(state.sleep_skipped,state,side,
                jnp.where(slept,0,_active(state.sleep_skipped,state,side))),
            rest_origin=_set_active(state.rest_origin,state,side,_active(state.rest_origin,state,side) & ~slept))
        state=_w24_record(state,side,_w24_cure_before,cure.eaten)   # W24: a status berry's / Persim's eatItem (site 1)
        slots=_active(state.moves,state,side)
        _w24_leppa_before=_active(state.item,state,side)
        leppa=berries.consume_leppa(table.berries,_w24_leppa_before,slots,_active(state.pp,state,side),
            berries.slot_max_pp(table.berries,slots,pp_ups=_active(state.pp_ups,state,side)),
            _active(state.hp,state,side),eligible=eligible)
        state=state._replace(item=_set_active(state.item,state,side,leppa.item),
            pp=_set_active(state.pp,state,side,leppa.pp))
        state=_w24_record(state,side,_w24_leppa_before,leppa.eaten)   # W24: Leppa's eatItem (site 2)
        _w09_eaten=_w09_eaten | cure.eaten | leppa.eaten
        _w09_leppa=_w09_leppa | leppa.eaten
    if _device_public is not None:
        device_public.item_changes(_device_public,_device_before,state,_w09_eaten)
        device_public.w09_unprojected(_device_public,_w09_leppa)
    state=_nightmare_sync(_nightmare_before,state,_device_public=_device_public)
    if _status_trace is not None:
        from . import engine_status_callbacks as status_callbacks
        _status_trace=status_callbacks.unknown(_status_trace,_w09_eaten)
        return state,_status_trace
    return state


def _w09_active_change(before,after):
    """[B] bool: some active's item, status, confusion, volatile bits or PP differ between two states (the post-residual
    Update's device refusal mask)."""
    changed=jnp.zeros((after.hp.shape[0],),bool)
    for side in range(2):
        for name in ("item","status","status_counter","confusion_counter","volatile"):
            changed=changed | (_active(getattr(before,name),before,side)!=_active(getattr(after,name),after,side))
        changed=changed | jnp.any(_active(before.pp,before,side)!=_active(after.pp,after,side),axis=-1)
    return changed


def _rage_hit(work,table,holder,hit,*,_device_public=None):
    """One hit's Hit event on `holder`'s active (power_markers.rage_hit; data/moves.ts:14573-14577): a living Rage holder's
    Atk rises one stage, capped at +6. `hit` [B]: this hit of the other active's non-Status move reached the Pokemon (no
    Substitute took it). The boost is positive, so Clear Body, White Smoke and Mist never apply. Returns (work, raised)."""
    boosts=_active(work.boosts,work,holder)
    result=power_markers.rage_hit(_active(work.volatile,work,holder),boosts[:,power_markers.ATK],hit=hit,
        holder_hp=_active(work.hp,work,holder))
    work=work._replace(boosts=_set_active(work.boosts,work,holder,boosts.at[:,power_markers.ATK].set(result.atk_stage)))
    if _device_public is not None:device_public.observe(_device_public,work,result.raised,record_damage=False)
    return work,result.raised


def _white_herb(state,table,side,eligible,*,_device_public=None):
    """Fidelity WH: one White Herb trigger on `side`'s active (items.white_herb; data/items.ts whiteherb, Gen 3 = base).

    Showdown 24c80eef's Gen 3 triggers, each calling the item's onStart on its holder:
    - onAnyAfterMove: runMove's runEvent('AfterMove') after every move that passed BeforeMove and PP (caller_acts; a
      miss, a failure or a charge turn included), for BOTH actives, before that runMove's faintMessages: a holder KO'd
      by Destiny Bond still uses it first, one already at 0 HP cannot (useItem). Gen 3 Pursuit on a switch runs
      useMove, not runMove: no AfterMove there.
    - onAnySwitchIn: Gen 4's override (inherited by Gen 3) removes the base priority -2, so at 24c80eef it runs at
      priority 0 inside the batched runSwitch's field SwitchIn event (sim/battle-actions.ts runSwitch), after the
      priority-2 Intimidate and priority-1 Trace handlers, on BOTH actives (_run_switch_phase): an entrant's
      Intimidate drop on a White Herb holder is restored at that same switch-in.
    - onResidual, order 29.
    (Showdown f76228a1 ran the entrant's SwitchIn before its Ability Start, so an Intimidate drop waited for the next
    AfterMove, SwitchIn or residual; that timing is not this engine's.)
    Returns (state, used)."""
    if table.items is None:
        return state,jnp.zeros(state.hp.shape[0],bool)
    before=state
    item,boosts,used=held.white_herb(table.items,_active(state.item,state,side),_active(state.boosts,state,side),
        _active(state.hp,state,side),eligible=jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],)))
    state=state._replace(item=_set_active(state.item,state,side,item),boosts=_set_active(state.boosts,state,side,boosts))
    state=_w24_record(state,side,_active(before.item,before,side),used)   # W24: White Herb's useItem (site 6)
    if _device_public is not None:device_public.white_herb(_device_public,before,state,side,used)
    return state,used


def _white_herb_pair(state,table,first,eligible,*,_device_public=None):
    """Fidelity WH: one White Herb trigger on both actives (`first`'s, then the other's), as _white_herb twice; each use
    touches only its own holder, so one items.white_herb call over both sides gives the same state. The device sees
    `first`'s use, then the other's, each with its own before/after pair. Returns (state, used [B,2])."""
    if table.items is None:
        return state,jnp.zeros(state.active.shape,bool)
    rows=jnp.arange(state.hp.shape[0])[:,None];sides=jnp.arange(2)[None,:];active=state.active
    before=state
    item,boosts,used=held.white_herb(table.items,state.item[rows,sides,active],state.boosts[rows,sides,active],
        state.hp[rows,sides,active],eligible=jnp.broadcast_to(jnp.asarray(eligible),(state.hp.shape[0],))[:,None])
    state=state._replace(item=state.item.at[rows,sides,active].set(item),boosts=state.boosts.at[rows,sides,active].set(boosts),
        # W24: White Herb's useItem (site 6, the pair form): each position's own pre-write item and own `used` mask.
        last_item=item_transfer.record_consumption(before.last_item,before.item[rows,sides,active],consumed=used))
    if _device_public is not None:
        first=jnp.broadcast_to(jnp.asarray(first,jnp.int32),(state.hp.shape[0],));own=sides==first[:,None]
        mid=before._replace(item=jnp.where(own[:,:,None],state.item,before.item),
            boosts=jnp.where(own[:,:,None,None],state.boosts,before.boosts),
            last_item=jnp.where(own,state.last_item,before.last_item))
        r=rows[:,0]
        device_public.white_herb(_device_public,before,mid,first,used[r,first])
        device_public.white_herb(_device_public,mid,state,1-first,used[r,1-first])
    return state,used


def _clear_fainted_boosts(state,before_hp,*,eligible):
    """Gen3 faintMessages -> clearVolatile(false), seven boost stages only.

    A faint queue is resolved at the caller's original action/handler boundary.
    Previously dead slots and ineligible rows are not new faint transactions.
    """
    fainted=jnp.asarray(eligible)[:,None,None] & (before_hp>0) & (state.hp<=0)
    state=state._replace(boosts=jnp.where(fainted[...,None],0,state.boosts))
    return infatuation.clear_fainted(state,eligible=eligible)


def _resolve_queued_faints(state,table,pending,before_hp,queue_first,flush,*,_public_trace=None,_lifecycle=False,
                           _device_public=None):
    """Gen 3 batch W08 (verdict W08 AMEND): the actual faint resolution of delayed-attack KOs that are still queued.

    A futuremove slot's expiry runs its end handler through fieldEvent's duration branch, which `continue`s past the
    loop's resolveFaints (sim/battle.ts:530-537 against 578-583). The hit's own Update runs inside the hit loop
    (sim/battle-actions.ts:1030), but Gen 3 resolves no faint there (:1039 is gen >= 5), and the end handler's checkWin
    (data/conditions.ts:425) reads pokemonLeft, which only faintMessages lowers (sim/battle.ts:2617, 2676-2686). So the
    KO stays queued: the zero-HP holder is still active, not `.fainted`, with its ability, boosts and any weather
    suppression intact (faintMessages' clearVolatile, sim/battle.ts:2629, has not run). It resolves at the next Residual
    handler that is not an expiry (its resolveFaints, sim/battle.ts:582), or at runAction's after |upkeep
    (sim/battle.ts:2874, 2909). This is the same queue the Perish pass already models (its end path also continues).

    pending [B,2]: the actives whose delayed KO is queued. before_hp [B,2,6]: HP before every faint in the queue.
    queue_first [B]: the side whose faint is first in the queue. flush [B]: a handler reaches resolveFaints here. At the
    flush, a fainting Cloud Nine / Air Lock holder's End fires WeatherChange (Forecast, _forecast's fainted_since) and
    clearVolatile resets the boosts (_clear_fainted_boosts). Returns (state, pending, tape)."""
    flush=jnp.asarray(flush,bool) & jnp.any(pending,axis=1)
    state,_public_trace=_forecast(state,table,flush,fainted_since=before_hp,queue_first=queue_first,
        _public_trace=_public_trace,_lifecycle=_lifecycle,_device_public=_device_public)
    state=_clear_fainted_boosts(state,before_hp,eligible=flush)
    return state,pending & ~flush[:,None],_public_trace


def _speeds(state,table):
    rows,sides = jnp.arange(state.hp.shape[0])[:,None],jnp.arange(2)[None,:]
    stats = state.stats[rows,sides,state.active]
    boosts = state.boosts[rows,sides,state.active]
    status = state.status[rows,sides,state.active]
    speed = m.boosted_stat(stats[...,5],boosts[...,4])
    if table.held_extra is not None:
        # Gen 3 batch W21 (WIRE-RULINGS I4.R3, P8): Macho Brace inside the one ModifySpe chain and Quick Claw's 65535 for a
        # holder, alive or fainted, while quick_claw_draw is 0 (held_extra.action_speed; data/mods/gen3/scripts.ts:36-47),
        # with the CURRENT items. No activation line exists. Without either item it equals the composition below.
        doubled = jnp.zeros(speed.shape,bool)
        if table.entry is not None:
            ability = state.ability[rows,sides,state.active]
            weather = state.weather
            if table.weather is not None:
                weather = climate.effective(table.weather,weather,ability,state.hp[rows,sides,state.active])
            doubled = arrival.speed_modifier(table.entry,ability,weather[:,None],1) == 2
        return held_rules.action_speed(table.held_extra,state.item[rows,sides,state.active],speed,doubled=doubled,
            paralyzed=status == m.PAR,quick_claw_draw=state.quick_claw_draw[:,None],
            alive=state.hp[rows,sides,state.active] > 0,fainted_speed=stats[...,5])
    if table.entry is not None:
        ability = state.ability[rows,sides,state.active]
        weather = state.weather
        if table.weather is not None:
            weather = climate.effective(table.weather,weather,ability,state.hp[rows,sides,state.active])
        speed = arrival.speed_modifier(table.entry,ability,weather[:,None],speed)
    # Gen 3 paralysis is applied after the other Speed modifiers.
    live_speed = m.paralyzed_speed(speed,status == m.PAR)
    # faintMessages clears boosts; status/ability handlers no longer run for
    # fainted holders. Their pending instaswitch still has an outgoing speed.
    return jnp.where(state.hp[rows,sides,state.active] > 0,live_speed,stats[...,5])


def _forecast(state,table,eligible,*,entered=None,departed=None,weather_since=None,fainted_since=None,weather=None,queue_first=None,
              _public_trace=None,_lifecycle=False,_device_public=None):
    """Forecast at one Showdown WeatherChange point (gpu_engine/forecast.py). eligible: [B] rows where the point runs; the
    event that fires there (one keyword): entered=(before, side), one entry's events (forecast.entry_events);
    departed=(before, side), a living suppressor's End at its switch-out (it, and that side, stop suppressing);
    weather_since=before, the field weather changed since `before` (setWeather, clearWeather); fainted_since=hp, a
    suppressor's End at its faint since `hp`; queue_first names the first side in a potentially double-faint queue.
    None: every eligible row. weather: the field weather the event sees
    (default the state's). The device writes each re-formed active's |-formechange|...|[from] ability: Forecast as B2
    folds it (its live types and the Forecast reveal, device_public.forecast); in lifecycle mode a re-formed row's tape
    takes an unknown-status refusal. Returns (state, tape)."""
    if table.forecast is None or table.weather is None:return state,_public_trace
    rows=jnp.arange(state.hp.shape[0]);sides=jnp.arange(2)[None,:]
    eligible=jnp.broadcast_to(jnp.asarray(eligible,bool),rows.shape)[:,None]
    ending=None
    if entered is not None:eligible=eligible & forecasting.entry_events(entered[0],state,entered[1],table.weather)
    if departed is not None:
        ending=jnp.broadcast_to(sides==jnp.asarray(departed[1])[...,None],(rows.shape[0],2))
        eligible=eligible & forecasting.suppressor_departs(*departed,table.weather)[:,None] & ~ending
    if weather_since is not None:eligible=eligible & (state.weather!=weather_since.weather)[:,None]
    if fainted_since is not None:eligible=eligible & forecasting.suppressor_fainted(state,fainted_since,table.weather)[:,None]
    not_fainted=None if queue_first is None else forecasting.faint_recipients(state,fainted_since,queue_first)
    state,changed=forecasting.update(state,table.forecast,table.weather,eligible=eligible,weather=weather,ending=ending,
        not_fainted=not_fainted)
    if _device_public is not None:device_public.forecast(_device_public,state,changed)
    if _lifecycle:
        from . import engine_status_callbacks as _forecast_status
        _public_trace=_forecast_status.unknown(_public_trace,jnp.any(changed,axis=1))
    return state,_public_trace


def _run_switch_phase(state,table,entering,*,active_battle,startup=False,include_weather=False,tie_coin=0,speed=None,
                      _public_trace=None,_lifecycle=False,_device_public=None):
    """Gen 3 batched runSwitch (Showdown 24c80eef sim/battle-actions.ts:228-249, sim/battle.ts:499-585,1035-1057).

    speedSort(allActive) resolves Speed order (with `tie_coin` breaking ties) once before fieldEvent('SwitchIn').
    Handlers run in strict priority order:
      - priority 3: Turn-0 weather/Forecast (only when `include_weather`) and Pressure;
      - priority 2: Intimidate (pre-Trace ability);
      - priority 1: Trace (copies foe's current ability; Gen 3 setAbility does not run copied onStart);
      - priority 0: Truant clock, status SwitchIn (Toxic stage reset), and White Herb onAnySwitchIn on BOTH actives;
      - Update: post-Trace status-curing abilities and Own Tempo.

    `speed` is each active's STORED speed (sim/pokemon.ts updateSpeed): refreshed for all actives when the
    request's choices are committed (sim/battle.ts commitChoices) and for an entrant when its runSwitch is
    inserted (sim/battle-queue.ts insertChoice, after its EntryHazard and AfterEntryHazard), never by a later
    entrant's weather. None: the installed state's speeds (turn 0, where both leads insert before any weather).
    """
    rows = jnp.arange(state.hp.shape[0])
    if speed is None:speed = _speeds(state,table)
    first = jnp.where(speed[:,0] != speed[:,1],speed[:,1] > speed[:,0],tie_coin == 1).astype(jnp.int32)
    if include_weather:
        for order in range(2):
            side = jnp.where(order == 0,first,1-first)
            el = entering[rows,side]
            _forecast_before = state
            if _device_public is not None:_device_weather_before = state
            if _lifecycle:
                state,_public_trace = arrival.after_entry_hazard(state,side,table.entry,eligible=el,_weather_trace=_public_trace)
            else:
                state = arrival.after_entry_hazard(state,side,table.entry,eligible=el)
            if _device_public is not None:
                device_public.entry_weather(_device_public,_device_weather_before,state,side,table.entry,el)
            state,_public_trace = _forecast(state,table,el,entered=(_forecast_before,side),_public_trace=_public_trace,
                _lifecycle=_lifecycle,_device_public=_device_public)
    if _lifecycle:
        for order in range(2):
            side = jnp.where(order == 0,first,1-first)
            el = entering[rows,side]
            state,_public_trace = arrival.run_switch_pressure(state,side,table.entry,eligible=el,_weather_trace=_public_trace)
    for order in range(2):
        side = jnp.where(order == 0,first,1-first)
        el = entering[rows,side]
        if _device_public is not None:_device_before = state
        if _lifecycle:
            state,_public_trace = arrival.run_switch_intimidate(state,side,table.entry,eligible=el,_weather_trace=_public_trace)
        else:
            state = arrival.run_switch_intimidate(state,side,table.entry,eligible=el)
        if _device_public is not None:
            device_public.entry_intimidate(_device_public,_device_before,state,side,table.entry,el)
    for order in range(2):
        side = jnp.where(order == 0,first,1-first)
        el = entering[rows,side]
        state = arrival.run_switch_truant(state,side,table.entry,eligible=el,startup=startup)
    for order in range(2):
        side = jnp.where(order == 0,first,1-first)
        el = entering[rows,side]
        if _device_public is not None:_device_before = state
        if _lifecycle:
            state,_public_trace = arrival.run_switch_trace(state,side,table.entry,eligible=el,_weather_trace=_public_trace)
        else:
            state = arrival.run_switch_trace(state,side,table.entry,eligible=el)
        if _device_public is not None:
            device_public.entry_trace(_device_public,_device_before,state,side,table.entry,el)
    for order in range(2):
        side = jnp.where(order == 0,first,1-first)
        el = entering[rows,side]
        state = arrival.run_switch_post(state,side,table.entry,eligible=el,startup=startup)
    # Showdown 24c80eef data/mods/gen4/items.ts:465-468: White Herb onAnySwitchIn runs at priority 0
    # (after priority-2 Intimidate and priority-1 Trace) for BOTH actives inside fieldEvent('SwitchIn').
    state,_herb = _white_herb_pair(state,table,first,active_battle,_device_public=_device_public)
    if _lifecycle:
        from . import engine_status_callbacks as _herb_status
        _public_trace = _herb_status.unknown(_public_trace,jnp.any(_herb,axis=1))
    for order in range(2):
        side = jnp.where(order == 0,first,1-first)
        el = entering[rows,side]
        if _device_public is not None:_device_before = state
        if _lifecycle:
            state,_public_trace = arrival.run_switch_cures(state,side,table.entry,eligible=el,_weather_trace=_public_trace)
        else:
            state = arrival.run_switch_cures(state,side,table.entry,eligible=el)
        if _device_public is not None:
            device_public.entry_cures(_device_public,_device_before,state,side,table.entry,el)
    return state,_public_trace


def initialize(state,table,*,eligible=True,tie_coin=None,_weather_trace=None,_device_public=None):
    """Resolve initial entries before building the first policy observation.

    No turn, residual, hazard or ordinary-step RNG is consumed. A dedicated
    fold-in stream resolves initial speed ties, so explicit initialization and
    step's compatibility initialization produce identical ordinary trajectories.
    """
    # Raw evaluation pools receive the vocabulary here. Clear Sketch / Struggle before the first Update.
    # Only constructor slots qualify. Never reconstruct PP Ups from later copied moves or current PP.
    pp_table=getattr(table,"copy",None)
    if pp_table is None:pp_table=getattr(table,"berries",None)
    if pp_table is not None:
        fresh=(state.turn==0) & jnp.all(state.entry_pending,axis=1) & ~state.done & jnp.asarray(eligible)
        excluded=fresh[:,None,None,None] & pp_table.no_pp_boosts[state.moves]
        state=state._replace(pp_ups=jnp.where(excluded,0,state.pp_ups))
    if table.entry is None:
        if _weather_trace is not None:return state,_weather_trace
        return state
    live = ~state.done & jnp.asarray(eligible)
    coin = (jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys)
        if tie_coin is None else tie_coin)
    entering = live[:,None] & state.entry_pending
    pending_battle = live & jnp.any(state.entry_pending,axis=1)
    # Turn-0 switchIn skips AfterEntryHazard (sim/battle-actions.ts:202: turn > 0); all lead abilities
    # (including Weather/Forecast at priority 3, Intimidate at 2, Trace at 1, White Herb at 0) run in
    # one batched runSwitch fieldEvent('SwitchIn') (sim/battle.ts:1049-1053).
    state,_weather_trace = _run_switch_phase(state,table,entering,active_battle=pending_battle,
        startup=state.turn==0,include_weather=True,tie_coin=coin,
        _public_trace=_weather_trace,_lifecycle=_weather_trace is not None,_device_public=_device_public)
    state = state._replace(entry_pending=state.entry_pending & ~entering)
    if _weather_trace is not None:
        # Authored pending-entry states may carry a relation that Update cures.
        # Preserve the conservative refusal before the relation disappears.
        from . import engine_status_callbacks as status_callbacks
        _weather_trace=status_callbacks.unknown(_weather_trace,pending_battle
            & jnp.any((state.volatile&jnp.uint32(ATTRACT))!=0,axis=(1,2)))
        # Gen 3 batch W09: the same runSwitch Update (sim/battle.ts:2988-2990 after each runSwitch action) offers the I1
        # berries; a traced lane that eats is refused (_w09_update).
        state=_lum_update(state,table,pending_battle,_device_public=_device_public)
        return _w09_update(state,table,pending_battle,_weather_trace,_device_public=_device_public)
    state=_lum_update(state,table,pending_battle,_device_public=_device_public)
    return _w09_update(state,table,pending_battle,_device_public=_device_public)


class StepResult(NamedTuple):
    state: BattleState
    invalid_actions: jax.Array      # [B]; invalid live requests freeze that battle
    placeholder_moves: jax.Array   # [B]; every executed move is still a placeholder


class WeatherProfileTracedStep(NamedTuple):
    """Private owning-profile path only; legacy StepResult/TracedStep unchanged."""
    step: StepResult
    callbacks: object
    weather_profile: object


class ChanceInputs(NamedTuple):
    """Finite semantic inputs, not a claim of independent PRNG-key outcomes.

    ``draws`` bounds by column are 2,100,100,100,16,16,100,4,8,2,2,2.
    Auxiliary bounds are phazing/Static 60, secondary 100, Sleep Talk 60 and ties 2.
    Phazing and contact cannot occur on the same dispatched Gen3 move.
    Saved ordinary-turn draws override these during suspended replacements.
    Reused columns remain shared; enumeration must not break that correlation.
    ``effect`` (fidelity patch R, design 2.1) is an appended, independent
    stream with bounds 16,16,4,2,2; None means "the value sample_chance_inputs
    draws", so six-field explicit callers keep their exact trajectories.
    """
    draws: jax.Array               # [B,2,12]
    phazing: jax.Array             # [B,2]
    secondary: jax.Array           # [B,2]
    sleep_talk: jax.Array          # [B,2]
    entry_ties: jax.Array          # [B,2]
    initial_tie: jax.Array         # [B]
    effect: jax.Array | None = None  # [B,2,5]; appended, so positional six-field constructors still work
    shed_skin: jax.Array | None = None  # [B,2], independent uniform [0,100) residual cure rolls
    # Gen 3 batch W03b (WIRE-RULINGS X10): the ONE random_power stream, [B,2] uniform [0,30300), salt 2828427
    # (random_power.random_power_chance, re-exported by formula_moves); Psywave reads 50 + v % 101. W15 reuses it.
    random_power: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    # Gen 3 batch W13 (g01_multi_hit.md 3.2 residual_ties; WIRE-RULINGS X12): the order-10 residual pair ties of the new
    # kinds, [B,8] bound 2, salt RESIDUAL_TIES_SALT. Columns 0 Ingrain, 1 Nightmare, 2 Curse (read by W13); 3 Uproar,
    # 4 Taunt, 5 Disable, 7 spare (frozen by VERDICT-WAVE-PLAN-V3, unread until their waves); 6 the delayed order-11 pair
    # (read by W08: residual_order.FUTURE_TIE_COLUMN).
    residual_ties: jax.Array | None = None  # [B,8]; None means the value sample_chance_inputs draws
    # Gen 3 batch W05 (WIRE-RULINGS M01.R1/R5, X22; g01_multi_hit.md 3.3): the multihit stream, [B,2,20], salt 2645751,
    # column bounds 8 | 16 x8 | 100 x3 | 60 x4 | 4 x4 (multihit.MULTIHIT_BOUNDS). The ACTING side's row, 1-based by hit.
    multihit: jax.Array | None = None  # [B,2,20]; None means the value sample_chance_inputs draws
    # Gen 3 batch W08 (M07; g05_delayed_attack.md): the delayed_accuracy stream, [B,2] uniform [0,100), salt 3741657
    # (delayed_accuracy_chance), indexed by the LANDING TARGET's side: the order-11 impact's random(100) accuracy roll.
    delayed_accuracy: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    # Gen 3 batch W06 (WIRE-RULINGS M03.R8 P4, X17; g01_multi_hit.md 3.3 row lock_fatigue): the lockedmove fatigue
    # confusion draw, [B,2] bound 4, salt LOCK_FATIGUE_SALT, indexed by the holder's side. Its confusion lasts 2 + v,
    # independent of the lock-start duration coordinate draws[s][7]; read only when that confusion Start runs.
    lock_fatigue: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    # Gen 3 batch W19 (WIRE-RULINGS "W19: I2", Draws; g01_multi_hit.md 3.3 row item_pick): [B,2] bound ITEM_PICK_BOUND (60),
    # salt ITEM_PICK_SALT (4123105), indexed by the residual holder's side. A flavour-berry confusion Start at residual 10/4
    # reads 2 + v % 4 iff the Start runs; Oran and Sitrus read nothing. Appended after W06's lock_fatigue (wave-6
    # integration, position 13); read by name only. W20's Starf pick reuses this ONE stream.
    item_pick: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    # Gen 3 batch W21 (WIRE-RULINGS I4.R3/R5, P8): battle.quickClawRoll, one uniform [0,5) per battle and turn (lucky at 0),
    # salt 3464101 (held_extra.quick_claw_chance). Read only on a step that answers a move request.
    quick_claw: jax.Array | None = None  # [B]; None means the value sample_chance_inputs draws
    # Gen 3 batch W21 (WIRE-RULINGS I4.R5, P9, X22): the held_extra stream, salt 4242640, column bounds
    # held_extra.HELD_EXTRA_BOUNDS. The ACTING side's row: 0-5 King's Rock hits 1-6, 6-11 its target's Focus Band hits 1-6;
    # the holder's own row: 12 a delayed impact (W08), 13 its confusion self-hit, 14 its kick crash (W17).
    held_extra: jax.Array | None = None  # [B,2,15]; None means the value sample_chance_inputs draws
    # Gen 3 batch W18 (G8 binding text; WIRE-RULINGS W18 "Draws"): the crit_third stream, [B,2,6] bound 3, salt
    # critical.CRIT_THIRD_SALT (3605551). Read only at crit ratio 4, actor row, column hit-1: crit_third[s][h-1] == 0.
    # Appended after held_extra (wave-9 integration); never read by position.
    crit_third: jax.Array | None = None  # [B,2,6]; None means the value sample_chance_inputs draws
    # Gen 3 batch W26 (WIRE-RULINGS M13.R2, R8, X17; P7b), PROVISIONAL: Conversion / Conversion 2's own type draw, [B,2]
    # bound 12252240 = lcm(1..17), salt 4472135 (copy_moves.conversion_type_chance), the actor's column. Never caller_pick.
    conversion_type: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    # Gen 3 batch W27 (WIRE-RULINGS M15.R6, G9; g01_multi_hit.md 3.3 row bounce_accuracy): the reflecting holder's
    # bounced-copy accuracy roll, [B,2] bound 100, salt BOUNCE_ACCURACY_SALT, indexed by the REFLECTING HOLDER. Read only
    # when Magic Coat's fresh hasBounced copy reaches a numeric accuracy roll. Nothing reads this field by position.
    bounce_accuracy: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    # Gen 3 batch W25 (WIRE-RULINGS M12.R7; g01_multi_hit.md 3.3): the ACTING side's caller draws, one stream each.
    # caller_pick (salt 3162277, bound callers.CALLER_PICK_BOUND = lcm(1..20)): Assist reads draw % candidates.
    # metronome (salt 3316624, bound caller_wire.METRONOME_BOUND = 336): Metronome's rank in the simulator's num order.
    # Sleep Talk keeps sleep_talk, and Conversion has its own stream: neither ever reads these.
    caller_pick: jax.Array | None = None  # [B,2]; None means the value sample_chance_inputs draws
    metronome: jax.Array | None = None    # [B,2]; None means the value sample_chance_inputs draws


# Fidelity patch R (design 2.1): ChanceInputs.effect is fold_in(step key, EFFECT_SALT), drawn from the same
# split key as `draws` but through its own fold_in, so no existing field and no key advance reads it. The salt
# differs from 271828, 1618033, 1414213, 314159 and 982451653+n. Columns: [s][0] a second hit's critical roll,
# [s][1] a second hit's damage roll (85+d) (Bonemerang), [s][2] the residual Yawn sleep duration (2+d), and the
# residual pair ties [0][3] (partial trap) and [1][3] (Perish); M2 adds the last three consumers.
# The hand-written CUDA chance kernel (cuda/v2e_ffi.cu) does not draw this field yet: it is deferred to the
# CUDA option-A work (design 13 item 6), so `v2e_diff chance` and v2e_cuda_check p2 report it as differing.
EFFECT_SALT = 1732050
EFFECT_BOUNDS = (16, 16, 4, 2, 2)
INFATUATION_SALT = 2236067
SHED_SKIN_SALT = 2449489
# Gen 3 batch W13: ChanceInputs.residual_ties, fold_in(step key, 3872983) (g01_multi_hit.md 3.2 row residual_ties), its
# own fold_in from the same split key, so no existing field and no key advance reads it. Distinct from 271828, 1618033,
# 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489 and 2828427 (random_power).
RESIDUAL_TIES_SALT = 3872983
RESIDUAL_TIES_COLUMNS = 8
RESIDUAL_TIES_BOUND = 2
RESIDUAL_TIE_COLUMN = {"ingrain": 0, "nightmare": 1, "curse": 2}   # W13's order-10 readers; W08 reads column 6
# (residual_order.FUTURE_TIE_COLUMN, the order-11 slot pair); W06 reads column 3 (UPROAR_RESIDUAL_TIE_COLUMN);
# W10 adds column 4 ("taunt") below; 5 and 7 stay reserved
# Gen 3 batch W08 (M07): the impact's accuracy roll (data/mods/gen4/scripts.ts:169 randomChance(accuracy, 100), reached
# from data/conditions.ts:417-419). Its own fold_in salt on the step's split keys (distinct from every salt above and from
# multihit's 2645751), so no existing expression or key advance reads it; one column per landing target side.
DELAYED_ACCURACY_SALT = 3741657
DELAYED_ACCURACY_BOUND = 100
# Gen 3 batch W06 (X12; frozen column table, M09b.R1): residual_ties column 3 belongs to Uproar's 10/11 pair. No fresh
# residual tie stream. Kept apart from W13's pinned RESIDUAL_TIE_COLUMN literal.
UPROAR_RESIDUAL_TIE_COLUMN = 3
# Gen 3 batch W06 (M03.R8 P4): ChanceInputs.lock_fatigue, fold_in(step key, 4358898) (G01's previously unclaimed spare,
# registered before W06), its own fold_in from the same split key, so no existing field and no key advance reads it.
# Distinct from 271828, 1618033, 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489, 2828427, 3872983, 2645751
# (W05's multihit) and 3741657 (W08's delayed_accuracy).
LOCK_FATIGUE_SALT = 4358898
LOCK_FATIGUE_BOUND = 4
# Gen 3 batch W19: ChanceInputs.item_pick, fold_in(step key, ITEM_PICK_SALT) (g01_multi_hit.md 3.3 row item_pick; wave plan v3.1
# section 4 wave 6), its own fold_in from the same split key, so no existing field and no key advance reads it. Distinct
# from 271828, 1618033, 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489, 2828427, 3872983, 2645751, 3741657 and
# 4358898 (lock_fatigue). 60 is divisible by 4, so the confusion duration 2 + v % 4 is unbiased (G01 3.2 rule 3).
ITEM_PICK_SALT = 4123105
ITEM_PICK_BOUND = 60
# Gen 3 batch W26 (P7b), PROVISIONAL: ChanceInputs.conversion_type, fold_in(step key, 4472135) from the same split key
# (copy_moves.conversion_type_chance), so no existing field and no key advance reads it. Distinct from every salt above.
CONVERSION_TYPE_SALT = copy_moves.CONVERSION_TYPE_SALT
CONVERSION_TYPE_BOUND = copy_moves.CONVERSION_TYPE_BOUND
# Gen 3 batch W27 (G9): ChanceInputs.bounce_accuracy, fold_in(step key, 4582575) (g01_multi_hit.md 3.3 row
# bounce_accuracy), its own fold_in from the same split key, so no existing field and no key advance reads it. Distinct
# from every earlier salt. Uniform [0,100); the bounced copy hits when the draw is below its own accuracy.
BOUNCE_ACCURACY_SALT = 4582575
BOUNCE_ACCURACY_BOUND = 100
# The appended, key-derived ChanceInputs streams: None means "the value sample_chance_inputs draws". The six original
# fields are always required. Every name-keyed consumer of ChanceInputs reads this tuple rather than a positional cut.
OPTIONAL_CHANCE_FIELDS = (
    'effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick',
    'quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')
# Gen 3 batch W10 (WIRE-RULINGS M08.R5, X12): Taunt's 10/15 pair reads the frozen column 4. Disable has no residual order
# in Gen 3 (unnumbered tail, subOrder 2) and its tick is state-inert per holder, so column 5 stays unread (reserved).
RESIDUAL_TIE_COLUMN = {**RESIDUAL_TIE_COLUMN, "taunt": 4}


def shed_skin_chance(keys):
    """Independent residual stream; preserves every previously sampled coordinate."""
    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,SHED_SKIN_SALT),(2,),0,100))(keys)


def residual_ties_chance(keys):
    """Gen 3 batch W13: ChanceInputs.residual_ties [B,8] in {0,1} from the step's split keys (split(state.keys,2)[:,1])."""
    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,RESIDUAL_TIES_SALT),(RESIDUAL_TIES_COLUMNS,),0,
        RESIDUAL_TIES_BOUND))(keys)


def delayed_accuracy_chance(keys):
    """Gen 3 batch W08: ChanceInputs.delayed_accuracy [B,2] in [0,100) from the step's split keys (split(state.keys,2)[:,1])."""
    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,DELAYED_ACCURACY_SALT),(2,),0,
        DELAYED_ACCURACY_BOUND))(keys)


def lock_fatigue_chance(keys):
    """Gen 3 batch W06: ChanceInputs.lock_fatigue [B,2] in [0,4) from the step's split keys (split(state.keys,2)[:,1])."""
    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,LOCK_FATIGUE_SALT),(2,),0,
        LOCK_FATIGUE_BOUND))(keys)


def item_pick_chance(keys):
    """Gen 3 batch W19: ChanceInputs.item_pick [B,2] in [0, 60) from the step's split keys (split(state.keys,2)[:,1])."""
    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,ITEM_PICK_SALT),(2,),0,ITEM_PICK_BOUND))(keys)


def bounce_accuracy_chance(keys):
    """Gen 3 batch W27: ChanceInputs.bounce_accuracy [B,2] in [0,100) from the step's split keys (split(state.keys,2)[:,1]),
    column h = the reflecting holder on side h."""
    return jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,BOUNCE_ACCURACY_SALT),(2,),0,
        BOUNCE_ACCURACY_BOUND))(keys)


def effect_chance(keys):
    """ChanceInputs.effect from the step's split keys (split(state.keys, 2)[:, 1], as sample_chance_inputs uses)."""
    old=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,EFFECT_SALT),(2,4),0,
        jnp.array(EFFECT_BOUNDS[:4],jnp.int32)))(keys)
    attract=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,INFATUATION_SALT),(2,1),0,2))(keys)
    return jnp.concatenate((old,attract),axis=-1)


def sample_chance_inputs(state: BattleState) -> ChanceInputs:
    """The original streams, unchanged; the sampled API owns randomness here.

    The appended `effect` stream (design 2.1) is computed from the same split
    keys by its own fold_in; the six original expressions are untouched.
    """
    keys = jax.vmap(lambda key:jax.random.split(key,2))(state.keys)[:,1]
    draw = lambda salt,limit:jax.vmap(lambda key:jax.random.randint(
        jax.random.fold_in(key,salt),(2,),0,limit))(keys)
    return ChanceInputs(
        jax.vmap(lambda key:jax.random.randint(key,(2,12),0,
            jnp.array([2,100,100,100,16,16,100,4,8,2,2,2],jnp.int32)))(keys),
        draw(271828,60),draw(1618033,100),draw(1414213,60),
        jax.vmap(lambda key,count:jax.random.randint(jax.random.fold_in(
            key,jnp.uint32(982451653)+count.astype(jnp.uint32)),(2,),0,2))(
                state.keys,state.replacement_count),
        jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,314159),(),0,2))(state.keys),
        effect=effect_chance(keys),shed_skin=shed_skin_chance(keys),random_power=formula_rules.random_power_chance(keys),
        residual_ties=residual_ties_chance(keys),
        multihit=multihit_rules.multihit_chance(keys),
        delayed_accuracy=delayed_accuracy_chance(keys),
        lock_fatigue=lock_fatigue_chance(keys),
        item_pick=item_pick_chance(keys),
        quick_claw=held_rules.quick_claw_chance(keys),held_extra=held_rules.held_extra_chance(keys),
        crit_third=crits.crit_third_chance(keys),
        conversion_type=copy_moves.conversion_type_chance(keys),
        bounce_accuracy=bounce_accuracy_chance(keys),
        caller_pick=caller_rules.caller_pick_chance(keys),metronome=caller_wire.metronome_chance(keys))


def action_mask(state,table):
    """Current request mask with selected ability traps, without cached state.

    Use this rather than state.legal_actions for table-backed battle requests.
    Computing traps here immediately reflects switches/faints and preserves the
    original state byte-for-byte for invalid and terminal requests.
    """
    mask = legal_actions(state)
    restrictions = getattr(table,'restrictions',None)   # a caller may pass a view holding `combat` alone
    if restrictions is not None:
        # Gen 3 batch W10 (WIRE-RULINGS M08.R1): dispatch legality is the validator's PRIVATE set (request_law.move_offers:
        # Taunt, Torment and a foe's hidden Imprison on top of PP, the derived Disable slots, Choice and Encore). With no
        # legal slot every move choice the request shows is accepted and becomes Struggle (sim/side.ts:709-720). This mask
        # is PRIVATE: an observation or public request must use observed_action_mask instead.
        offers = request_law.move_offers(state,restrictions,usable=usable_moves(state))
        moves = jnp.where(offers.forced_struggle[...,None],offers.observed.at[...,0].set(True),offers.legal_private)
        moves &= ~forced_seats(state)[...,None] & ~state.done[:,None,None]
        mask = jnp.concatenate((moves,mask[...,4:]),axis=-1)
    if table.combat is None:
        return mask
    rows,sides = jnp.arange(state.hp.shape[0])[:,None],jnp.arange(2)[None,:]
    hp = state.hp[rows,sides,state.active]
    trapped = traits.switch_trapped(table.combat,state.ability[rows,sides,state.active],
        state.types[rows,sides,state.active],hp)
    forced = forced_seats(state)
    return jnp.concatenate((mask[...,:4],mask[...,4:] & ~(trapped & ~forced)[...,None]),axis=-1)


def observed_action_mask(state,table):
    """Gen 3 batch W10 (WIRE-RULINGS M08.R1): the PUBLIC request mask. Equal to action_mask except that a foe's Imprison
    is hidden (sim/pokemon.ts:1046-1048: the singles active is the last active), so the opposing imprisoner's moves never
    leak; returns (mask [B,2,9], maybe_disabled [B,2]). Without the restriction table it is action_mask with no flag."""
    mask = action_mask(state,table)
    restrictions = getattr(table,'restrictions',None)
    if restrictions is None:
        return mask,jnp.zeros(state.active.shape,jnp.bool_)
    offers = request_law.move_offers(state,restrictions,usable=usable_moves(state))
    moves = offers.observed.at[...,0].set(offers.observed[...,0] | ~jnp.any(offers.observed,axis=-1))
    moves &= ~forced_seats(state)[...,None] & ~state.done[:,None,None]
    return jnp.concatenate((moves,mask[...,4:]),axis=-1),offers.maybe_disabled & ~state.done[:,None]


def _reachable_moves(state,table,flag,actions,requested,replacement):
    """[B,2] bool: a move with `flag` [M] can execute for that seat in this step. Decided before any work or draw.

    A seat acts with its requested move slot, or, on a resumed suspended turn, with its saved one (queued_actor,
    queued_actions). From there: a charge or M03 lock (get_locked_move), an Encore already in force or landed first by
    the foe this turn (its last move), and every slot a Sleep Talk may call, whatever the pick would be. A Struggle or a
    recharge turn runs no such move. Include W25's potential callees before drawing a rank."""
    rows=jnp.arange(state.hp.shape[0])[:,None];sides=jnp.arange(2)[None,:];active=state.active
    resumed=state.pending_residual[:,None] & (state.queued_actor[:,None]==sides)
    acting=resumed | (~replacement[:,None] & requested & (actions<4))
    own=state.moves[rows,sides,active]
    slot=jnp.clip(jnp.where(resumed,state.queued_actions,actions),0,3)
    lock_choice=get_locked_move(state)
    chosen=jnp.where(lock_choice.held & (lock_choice.move>0),lock_choice.move,own[rows,sides,slot])
    acting&=~request_law.dispatches_struggle(state,table.restrictions,usable=usable_moves(state)) & ~(lock_choice.held & (lock_choice.move==0))

    def executes(candidate,wanted):
        found=wanted[candidate]
        if table.callers is not None:
            # W17's guarded moves and Encore are direct candidates. Mirror Move can also
            # copy a hit received earlier this turn, so consider the opposing roster.
            callers=table.callers.table
            kind=callers.kind[candidate]
            bench=jnp.arange(6)[None,None,:,None]!=active[:,:,None,None]
            assist=jnp.any(bench & callers.assist_callable[state.moves] & wanted[state.moves],axis=(2,3))
            mirror=jnp.any(~callers.no_mirror[state.moves] & wanted[state.moves],axis=(2,3))[:,::-1]
            found|=(kind==caller_rules.KIND_ASSIST) & assist
            found|=(kind==caller_rules.KIND_MIRROR_MOVE) & mirror
            found|=(kind==caller_rules.KIND_METRONOME) & jnp.any(wanted & (callers.metronome_rank>=0))
        if table.sleep_talk is not None:
            called=jnp.any(table.sleep_talk.callable[own] & wanted[own],axis=-1)
            found|=table.sleep_talk.move[candidate] & called
        return found
    reach=executes(chosen,flag)
    if table.encore is not None:
        index=state.last_action_index
        last=own[rows,sides,jnp.clip(index,0,3)]
        recorded=(state.last_action_kind==2) & (index>=0) & (index<4)
        foe_encore=(acting & executes(chosen,table.encore.move))[:,::-1]
        locked=recorded & ((state.encore_counter[rows,sides,active]>0) | (foe_encore & table.encore.allowed_last[last]))
        reach|=locked & executes(last,flag)
    return acting & reach


def _w17_refused(state,table,actions,requested,replacement):
    """Refuse invalid order for Assist or Beat Up, and missing species data for Low Kick or Beat Up."""
    rules=table.special_damage
    if rules is None and table.callers is None:return jnp.zeros_like(state.done)
    readers=jnp.zeros_like(table.type,dtype=bool) if rules is None else rules.beat_up
    if table.callers is not None:
        readers=readers | (table.callers.table.kind==caller_rules.KIND_ASSIST)
    order_reader=_reachable_moves(state,table,readers,actions,requested,replacement)
    refused=order_reader & ~party_order.state_valid(state)
    if rules is not None:
        species_reader=_reachable_moves(state,table,rules.low_kick|rules.beat_up,actions,requested,replacement)
        refused|=species_reader & ~jnp.asarray(rules.species_ready,bool)
    return jnp.any(refused,axis=1)


def step(state: BattleState, actions: jax.Array, table: MoveTable) -> StepResult:
    """Static-shape request: ordinary turn, pending residual, or replacement.

    Actions must be integer [B,2]. Ordinary requests draw a fixed chance block;
    suspended-turn replacements retain it until residuals finish. Standalone
    replacements do not tick an ordinary turn. Dead/invalid states stay identical.
    The ordinary turn integrates switches, priority/speed, status action gates,
    PP, confusion self-damage, Struggle recoil, static single-hit damage,
    major-status residuals and party exhaustion. Flinch uses volatile bit 0.
    Selected held items are integrated; broader switch/item/ability events remain
    incomplete. Every executed move is still flagged a placeholder.
    """
    return step_with_chance(state,actions,table,sample_chance_inputs(state))


def step_with_chance(state: BattleState, actions: jax.Array, table: MoveTable,
                     chance_inputs: ChanceInputs, *, _public_trace=None, _lifecycle_trace=False,
                     _weather_hp_context=None, _leftovers_context=None, _status_residual_context=None,
                     _direct_hit_context=None, _substitute_context=None, _toxic_context=None, _recoil_context=None, _calm_mind_context=None, _swords_dance_context=None, _spikes_context=None, _thunder_wave_context=None, _sleep_powder_context=None, _hypothetical_profile=None, _device_public=None) -> StepResult:
    """Same transition body with supplied finite chance inputs for the oracle.

    Callers must supply in-range integers under ``ChanceInputs``' finite law.
    This seam does not itself enumerate or certify probabilities. PRNG keys
    advance identically to the sampled API but do not choose semantic outcomes.
    """
    if _device_public is not None:
        if type(_device_public) is not device_public.Context or _public_trace is not None or _lifecycle_trace:
            raise ValueError('device public wrapper is independent of legacy capture')
    _hypothetical = _hypothetical_profile is not None
    _weather_observer_context = _weather_hp_context
    if _hypothetical:
        from . import v5_hypothetical_profile as hypothesis_profile
        if not _lifecycle_trace or _weather_hp_context is not None:
            raise ValueError('hypothetical observer is separate from ordinary birth context')
        hypothesis_profile.check_context(_hypothetical_profile,state.hp.shape[0])
        if (_leftovers_context is not None and type(_leftovers_context) is not hypothesis_profile.LeftoversContext
                or _status_residual_context is not None and type(_status_residual_context) is not hypothesis_profile.StatusContext):
            raise ValueError('hypothetical residual statics require their separate context types')
        _weather_observer_context=(_hypothetical_profile.record,_hypothetical_profile.data)
    _profile_qualified=(lambda record:record.qualified_origin) if _hypothetical else (lambda record:record.qualified_birth)
    if _lifecycle_trace and _public_trace is None:
        raise ValueError('lifecycle mode requires its actual registered callback tape')
    if _calm_mind_context is not None:
        from . import engine_calm_mind_callbacks as calm_mind_callbacks
        if not _lifecycle_trace or type(_calm_mind_context) is not calm_mind_callbacks.Context:
            raise ValueError('typed actual registered Calm Mind context required')
    if _swords_dance_context is not None:
        from . import engine_swords_dance_callbacks as swords_dance_callbacks
        if not _lifecycle_trace or type(_swords_dance_context) is not swords_dance_callbacks.Context:
            raise ValueError('typed actual registered Swords Dance context required')
    if _spikes_context is not None:
        from . import engine_spikes_callbacks as spikes_callbacks
        if not _lifecycle_trace or type(_spikes_context) is not spikes_callbacks.Context:
            raise ValueError('typed original registered Spikes context required')
    if _thunder_wave_context is not None:
        from . import engine_thunder_wave_callbacks as thunder_callbacks
        if not _lifecycle_trace or type(_thunder_wave_context) is not thunder_callbacks.Context:
            raise ValueError('typed actual registered Thunder Wave context required')
    if _sleep_powder_context is not None:
        from . import engine_sleep_powder_callbacks as powder_callbacks
        if not _lifecycle_trace or type(_sleep_powder_context) is not powder_callbacks.Context:
            raise ValueError('typed actual registered Sleep Powder context required')
    if _toxic_context is not None:
        from . import engine_toxic_callbacks as toxic_callbacks
        _toxic_registered=type(_toxic_context) is toxic_callbacks.RegisteredContext
        if (not _lifecycle_trace or type(_toxic_context) not in (toxic_callbacks.Context,toxic_callbacks.RegisteredContext)
                or type(_toxic_context.data) is not toxic_callbacks.Data):
            raise ValueError('typed actual lifecycle Toxic context required')
    if _substitute_context is not None:
        from . import engine_substitute_callbacks as substitute_callbacks
        _substitute_registered=type(_substitute_context) is substitute_callbacks.RegisteredContext
        if (not _lifecycle_trace or type(_substitute_context) not in
                (substitute_callbacks.Context,substitute_callbacks.RegisteredContext)
                or type(_substitute_context.data) is not substitute_callbacks.Data):
            raise ValueError('typed actual lifecycle Substitute context required')
    if _recoil_context is not None:
        from . import engine_recoil_callbacks as recoil_callbacks
        from . import engine_direct_hit_controls as direct_hit_controls
        if (not _lifecycle_trace or type(_recoil_context) is not recoil_callbacks.Context
            or _direct_hit_context is not _recoil_context.direct
            or type(_direct_hit_context) is not direct_hit_controls.RegisteredContext):
            raise ValueError('typed SAME original registered recoil/direct-hit context required')
    if _lifecycle_trace:
        _direct_hit_registered=False
    if _direct_hit_context is not None:
        from . import engine_direct_hit_controls as direct_hit_controls
        _direct_hit_registered=type(_direct_hit_context) is direct_hit_controls.RegisteredContext
        if _direct_hit_registered:from . import engine_direct_ko_callbacks as direct_ko_callbacks
        if (not _lifecycle_trace or type(_direct_hit_context) not in
                (direct_hit_controls.Context,direct_hit_controls.RegisteredContext)
                or type(_direct_hit_context.data) is not direct_hit_controls.Data):
            raise ValueError('typed owning lifecycle direct-hit context required')
    if _status_residual_context is not None:
        from . import engine_lifecycle_callbacks as lifecycle_callbacks
        from . import engine_status_residual_callbacks as status_residual_callbacks
        _status_registered=(type(_status_residual_context) is status_residual_callbacks.RegisteredStatusResidualContext
            or (_hypothetical and type(_status_residual_context) is hypothesis_profile.StatusContext))
        if (not _lifecycle_trace or type(_status_residual_context) not in
                (lifecycle_callbacks.StatusResidualContext,status_residual_callbacks.RegisteredStatusResidualContext)
                    + ((hypothesis_profile.StatusContext,) if _hypothetical else ())
                or type(_status_residual_context.data) is not status_residual_callbacks.Data):
            raise ValueError('typed owning lifecycle status residual context required')
        if _status_registered:
            from . import engine_weather_speed_profile as weather_speed_profile
            if (type(_status_residual_context.weather_profile_data) is not weather_speed_profile.ProfileData
                    or type(_weather_observer_context) is not tuple or len(_weather_observer_context)!=2
                    or (not _hypothetical and type(_weather_observer_context[0]) is not weather_speed_profile.BirthRecord)
                    or _weather_observer_context[1] is not _status_residual_context.weather_profile_data):
                raise ValueError('registered status residual requires actual birth and same original profile')
            if _status_residual_context.hook_context is not None:
                raise ValueError('kernel-event observer does not accept original hook/history context')
            # This private registration observes the ACTUAL kernel write.
            # Original Showdown hook differences belong to physics fidelity,
            # never to an invented source event or a caller proof boolean.
    if _leftovers_context is not None:
        from . import engine_lifecycle_callbacks as lifecycle_callbacks
        from . import engine_leftovers_callbacks as leftovers_callbacks
        _leftovers_registered=(type(_leftovers_context) is leftovers_callbacks.RegisteredLeftoversContext
            or (_hypothetical and type(_leftovers_context) is hypothesis_profile.LeftoversContext))
        if (not _lifecycle_trace or type(_leftovers_context) not in
                (lifecycle_callbacks.LeftoversContext,leftovers_callbacks.RegisteredLeftoversContext)
                    + ((hypothesis_profile.LeftoversContext,) if _hypothetical else ())
                or type(_leftovers_context.data) is not leftovers_callbacks.Data):
            raise ValueError('typed owning lifecycle Leftovers context required')
        if _leftovers_registered:
            if _leftovers_context.no_output_tables is not None:
                from . import engine_leftovers_no_output as _leftovers_no_output
                if (type(_leftovers_context.no_output_tables) is not _leftovers_no_output.Tables
                        or _leftovers_context.no_output_tables.leftovers is not _leftovers_context.data
                        or _leftovers_context.no_output_tables.profile is not _leftovers_context.weather_profile_data
                        or getattr(_public_trace,'execution',None) is None):
                    raise ValueError('original no-output metadata and actual owning accounting required')
            from . import engine_weather_speed_profile as weather_speed_profile
            if (type(_leftovers_context.weather_profile_data) is not weather_speed_profile.ProfileData
                    or type(_weather_observer_context) is not tuple or len(_weather_observer_context)!=2
                    or (not _hypothetical and type(_weather_observer_context[0]) is not weather_speed_profile.BirthRecord)
                    or _weather_observer_context[1] is not _leftovers_context.weather_profile_data):
                raise ValueError('registered Leftovers requires actual owning birth and same original profile')
    if _lifecycle_trace:
        from . import engine_execution_completeness as execution_accounting
        from .state import LEECH_SEED as _execution_leech_seed
        from . import engine_status_callbacks as status_callbacks
        from . import engine_weather_effect_callbacks as weather_effect_callbacks
        from . import engine_weather_order_callbacks as weather_order_callbacks
        if _weather_observer_context is not None:
            from . import engine_weather_hp_segment as weather_hp_segment
            from . import engine_weather_speed_profile as weather_speed_profile
            if (type(_weather_observer_context) is not tuple or len(_weather_observer_context)!=2
                    or (not _hypothetical and type(_weather_observer_context[0]) is not weather_speed_profile.BirthRecord)
                    or type(_weather_observer_context[1]) is not weather_speed_profile.ProfileData):
                raise ValueError('owning birth record and original static weather profile required')
            _weather_hp_record=_weather_observer_context[0]
    batch = state.hp.shape[0]
    # Name-keyed (Gen 3 batch W19: no positional reads of ChanceInputs); a ChanceInputs field without a declared shape fails.
    # W05's multihit is [B,2,20] (bounds multihit.MULTIHIT_BOUNDS), W08's delayed_accuracy [B,2] (bound DELAYED_ACCURACY_BOUND),
    # W06's lock_fatigue [B,2] (bound LOCK_FATIGUE_BOUND), W19's item_pick [B,2] (bound ITEM_PICK_BOUND), W21's
    # quick_claw [B] and held_extra [B,2,15], W18's crit_third [B,2,6], W26's conversion_type [B,2], W27's
    # bounce_accuracy [B,2], and W25's caller_pick / metronome [B,2], optional like effect / shed_skin / random_power /
    # residual_ties; no bounds table exists here for any stream, so only the shape is checked.
    shapes = dict(draws=(batch,2,12),phazing=(batch,2),secondary=(batch,2),sleep_talk=(batch,2),entry_ties=(batch,2),
        initial_tie=(batch,),effect=(batch,2,5),shed_skin=(batch,2),random_power=(batch,2),residual_ties=(batch,8),
        multihit=(batch,2,multihit_rules.MULTIHIT_WIDTH),delayed_accuracy=(batch,2),lock_fatigue=(batch,2),item_pick=(batch,2),
        quick_claw=(batch,),held_extra=(batch,2,held_rules.HELD_EXTRA_WIDTH),crit_third=(batch,2,crits.CRIT_THIRD_HITS),
        conversion_type=(batch,2),bounce_accuracy=(batch,2),caller_pick=(batch,2),metronome=(batch,2))
    if getattr(chance_inputs,'_fields',None)!=tuple(shapes):
        raise ValueError('chance inputs must have declared integer batch shapes')
    for name,shape in shapes.items():
        value=getattr(chance_inputs,name)
        if value is None and name in OPTIONAL_CHANCE_FIELDS:continue   # optional streams derive from keys
        compatible=(name=='effect' and value is not None and value.shape==(batch,2,4))
        if value is None or (value.shape != shape and not compatible) or not jnp.issubdtype(value.dtype,jnp.integer):
            raise ValueError('chance inputs must have declared integer batch shapes')
    if actions.shape != state.active.shape or not jnp.issubdtype(actions.dtype, jnp.integer):
        raise ValueError("actions must be integer [B,2]")
    rows = jnp.arange(state.hp.shape[0])
    sides = jnp.arange(2)[None, :]
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    # gpu_engine.request_law: a boundary whose only forced seats are suspended requests nothing and is refused.
    _requests = request_law.seat_requests(state, hp=active_hp)
    has_queued_sw, forced, replacement, requested = (_requests.suspended, _requests.forced,
        _requests.replacement, _requests.requested)
    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]
    # Gen 3 batch W17 (gate G1): a reachable party-order reader on an invalid order freezes the row like an invalid action.
    invalid = ~state.done & (jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1) | _requests.refused
        | _w17_refused(state,table,actions,requested,replacement))
    live = ~state.done & ~invalid
    if _public_trace is not None:
        from . import engine_public_events as public_callbacks
        # Diagnostic receipts only. Uninstrumented consumers keep every trace
        # partial; this must never authorize a full observation or B4 gate.
        if _lifecycle_trace:
            from . import engine_lifecycle_callbacks as lifecycle_callbacks
            from . import engine_kernel_frame_risk as kernel_risks
            _public_trace=lifecycle_callbacks.begin(_public_trace,state,live,invalid)
        _public_trace = _public_trace._replace(
            turn=_public_trace.turn if _lifecycle_trace else state.turn+(live & ~replacement).astype(jnp.int32),
            refusal=_public_trace.refusal | jnp.where(live,public_callbacks.UNINSTRUMENTED,0)
                | jnp.where(invalid,public_callbacks.INVALID_ACTION,0))
    resuming = live & state.pending_residual
    splits = jax.vmap(lambda key: jax.random.split(key, 2))(state.keys)
    draws = chance_inputs.draws
    draws = jnp.where(resuming[:,None,None],state.residual_draws,draws)
    # Extend the ordinary chance block without changing its existing twelve
    # columns. One fixed roll per seat gives unbiased 1..5-bench selection.
    phazing_draws=chance_inputs.phazing
    phazing_draws=jnp.where(resuming[:,None],state.phazing_draws,phazing_draws)
    secondary_draws=chance_inputs.secondary
    secondary_draws=jnp.where(resuming[:,None],state.secondary_draws,secondary_draws)
    sleep_talk_draws=chance_inputs.sleep_talk
    sleep_talk_draws=jnp.where(resuming[:,None],state.sleep_talk_draws,sleep_talk_draws)
    # Fidelity patch R (design 2.1): the appended effect stream. A caller without it gets exactly what
    # sample_chance_inputs draws from these keys; a resumed suspended turn replays its saved block.
    effect_draws=chance_inputs.effect
    if effect_draws is None:effect_draws=effect_chance(splits[:,1])
    elif effect_draws.shape[-1]==4:
        # Legacy explicit callers did not bind infatuation. Keep their four
        # coordinates and use the independent sampled column for the new gate.
        effect_draws=jnp.concatenate((effect_draws,effect_chance(splits[:,1])[...,4:]),axis=-1)
    effect_draws=jnp.where(resuming[:,None,None],state.effect_draws,effect_draws)
    shed_skin_draws=chance_inputs.shed_skin
    if shed_skin_draws is None:shed_skin_draws=shed_skin_chance(splits[:,1])
    shed_skin_draws=jnp.where(resuming[:,None],state.shed_skin_draws,shed_skin_draws)
    # Gen 3 batch W03b (X10): the random_power stream; a caller without it gets what sample_chance_inputs draws from these
    # keys, and a resumed suspended turn replays its saved copy (state.random_power_draws), like shed_skin_draws above.
    random_power_draws=chance_inputs.random_power
    if random_power_draws is None:random_power_draws=formula_rules.random_power_chance(splits[:,1])
    random_power_draws=jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)
    # Gen 3 batch W13: the residual_ties stream, the same way: sampled from these keys when absent, and a resumed suspended
    # turn replays its saved copy (state.residual_tie_draws) verbatim, so the order-10 list it sorts is the original one.
    residual_tie_draws=chance_inputs.residual_ties
    if residual_tie_draws is None:residual_tie_draws=residual_ties_chance(splits[:,1])
    residual_tie_draws=jnp.where(resuming[:,None],state.residual_tie_draws,residual_tie_draws)
    # Gen 3 batch W05 (M01.R5, X22): the multihit stream, exactly like random_power_draws above: a caller without it gets
    # what sample_chance_inputs draws from these keys (its own fold_in, no key advance), a resumed turn replays its copy.
    multihit_draws=chance_inputs.multihit
    if multihit_draws is None:multihit_draws=multihit_rules.multihit_chance(splits[:,1])
    multihit_draws=jnp.where(resuming[:,None,None],state.multihit_draws,multihit_draws)
    # Gen 3 batch W08 (M07): the delayed_accuracy stream, the same pattern: a caller without it gets what
    # sample_chance_inputs draws from these keys; a resumed suspended turn replays its ORIGINAL saved copy. The order-11
    # pair's exact-Speed tie is residual_tie_draws column 6 above (key-derived when absent, saved when resumed).
    delayed_accuracy_draws=chance_inputs.delayed_accuracy
    if delayed_accuracy_draws is None:delayed_accuracy_draws=delayed_accuracy_chance(splits[:,1])
    delayed_accuracy_draws=jnp.where(resuming[:,None],state.delayed_accuracy_draws,delayed_accuracy_draws)
    # Gen 3 batch W06 (M03.R8 P4; the residual block's suspension rules): the lock_fatigue stream, the same way. A
    # resumed suspended turn replays the ORIGINAL saved draw (state.lock_fatigue_draws, saved when the turn first suspended
    # and carried unchanged through every repeated suspension below); a fresh input never replaces it on a resume.
    lock_fatigue_draws=chance_inputs.lock_fatigue
    if lock_fatigue_draws is None:lock_fatigue_draws=lock_fatigue_chance(splits[:,1])
    lock_fatigue_draws=jnp.where(resuming[:,None],state.lock_fatigue_draws,lock_fatigue_draws)
    # Gen 3 batch W19: the item_pick stream, the same way. A resumed suspended turn replays its saved copy
    # (state.item_pick_draws) and the suspension save below re-saves that replayed value, so a turn that suspends, resumes and
    # suspends again keeps the ORIGINAL draw (wave plan v3.1 section 4, amended "saved" policy); never fresh input on resume.
    item_pick_draws=chance_inputs.item_pick
    if item_pick_draws is None:item_pick_draws=item_pick_chance(splits[:,1])
    item_pick_draws=jnp.where(resuming[:,None],state.item_pick_draws,item_pick_draws)
    # Gen 3 batch W21 (I4.R5, P9): the held_extra stream, the same way. quick_claw (I4.R3, P8) is one battle-wide roll per
    # turn: fresh only on a step that answers a move request, else the saved draw (a resumed turn, replacement choices).
    held_extra_draws=chance_inputs.held_extra
    if held_extra_draws is None:held_extra_draws=held_rules.held_extra_chance(splits[:,1])
    held_extra_draws=jnp.where(resuming[:,None,None],state.held_extra_draws,held_extra_draws)
    quick_claw_draw=chance_inputs.quick_claw
    if quick_claw_draw is None:quick_claw_draw=held_rules.quick_claw_chance(splits[:,1])
    quick_claw_draw=held_rules.turn_quick_claw_draw(state.quick_claw_draw,quick_claw_draw,ordinary_turn=live & ~replacement)
    # Gen 3 batch W18 (G8 binding text): the crit_third stream, the same way: sampled from these keys when absent, and a
    # resumed suspended turn replays its saved copy (state.crit_third_draws) verbatim, never a fresh or supplied value, so
    # a queued ratio-4 actor (the faster-Baton / slower-Focus-Energy counterexample) reads the draw it would have read
    # unsuspended, through any number of repeated replacement / hazard pauses.
    crit_third_draws=chance_inputs.crit_third
    if crit_third_draws is None:crit_third_draws=crits.crit_third_chance(splits[:,1])
    crit_third_draws=jnp.where(resuming[:,None,None],state.crit_third_draws,crit_third_draws)
    # Gen 3 batch W26 (P7b): the conversion_type stream, the same way: sampled from these keys when absent, and a resumed
    # suspended turn replays its saved copy (state.conversion_type_draws), never a fresh or Baton-supplied value.
    conversion_type_draws=chance_inputs.conversion_type
    if conversion_type_draws is None:conversion_type_draws=copy_moves.conversion_type_chance(splits[:,1])
    conversion_type_draws=jnp.where(resuming[:,None],state.conversion_type_draws,conversion_type_draws)
    # Gen 3 batch W27 (G9; amended saved policy): the bounce_accuracy stream, the same way: sampled from these keys when
    # absent, and a resumed suspended turn replays its saved copy (state.bounce_accuracy_draws) verbatim; the save below
    # re-saves that replayed value on a repeated suspension, so the ORIGINAL draw is kept, never a fresh one.
    bounce_accuracy_draws=chance_inputs.bounce_accuracy
    if bounce_accuracy_draws is None:bounce_accuracy_draws=bounce_accuracy_chance(splits[:,1])
    bounce_accuracy_draws=jnp.where(resuming[:,None],state.bounce_accuracy_draws,bounce_accuracy_draws)
    # Gen 3 batch W25 (M12.R7): the two caller streams, the same way.
    caller_pick_draws=chance_inputs.caller_pick
    if caller_pick_draws is None:caller_pick_draws=caller_rules.caller_pick_chance(splits[:,1])
    caller_pick_draws=jnp.where(resuming[:,None],state.caller_pick_draws,caller_pick_draws)
    metronome_draws=chance_inputs.metronome
    if metronome_draws is None:metronome_draws=caller_wire.metronome_chance(splits[:,1])
    metronome_draws=jnp.where(resuming[:,None],state.metronome_draws,metronome_draws)
    # Replacement requests do not consume another ordinary-turn chance block.
    # A separate counted fold-in distinguishes repeated hazard-KO entry ties.
    entry_ties = chance_inputs.entry_ties
    # nextTurn increments activeTurns before an ordinary request. switchIn
    # later resets an entrant to zero, excluding its entry turn's Speed Boost.
    age = state.active_turns + ((live & ~replacement)[:,None] & (active_hp > 0)).astype(jnp.int32)
    if _lifecycle_trace:
        _public_trace=status_callbacks.initial_context(_public_trace,state,table,live)
    if _lifecycle_trace:
        work,_public_trace=initialize(state,table,eligible=live,tie_coin=chance_inputs.initial_tie,
            _weather_trace=_public_trace,_device_public=_device_public)
        work=work._replace(keys=jnp.where(resuming[:,None],state.keys,splits[:,0]),active_turns=age)
    else:
        work = initialize(state,table,eligible=live,tie_coin=chance_inputs.initial_tie,_device_public=_device_public)._replace(
            keys=jnp.where(resuming[:,None],state.keys,splits[:,0]),active_turns=age)
    # Gen 3 batch W21: installed AFTER initialize, so a lead entry resolved inside this step still sees -1 (I4.R3).
    work=work._replace(quick_claw_draw=quick_claw_draw)
    # Infatuation sources (state.attract_source): which simulator Updates actually run decides when a departed source's
    # relation ends (infatuation.update): an ordinary turn's beforeTurn action ends with an Update; a replacement step
    # has none before its runSwitch. The step never rebinds a source; a saved or reconstructed root binds or refuses first.
    _turn_start_update = live & ~replacement
    # Gen 3 batch W25 (P14, M12.R5): sim/battle.ts:1737-1744 drops the attackedBy entries of a source that is not active,
    # once per ACTUAL turn start: before this turn's switches, and never on a replacement or a resumed turn.
    if table.callers is not None:work = caller_wire.turn_start(work,_turn_start_update & ~state.pending_residual)
    if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live,_public_trace,_device_public=_device_public,
        _source_update=_turn_start_update)
    else:work = _lum_update(work,table,live,_device_public=_device_public,_source_update=_turn_start_update)
    # Gen 3 batch W09: the beforeTurn action's Update (sim/battle.ts:2988-2990; a replacement step has none).
    if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_turn_start_update,_public_trace,_device_public=_device_public)
    else:work=_w09_update(work,table,_turn_start_update,_device_public=_device_public)
    # All action speeds are frozen before ordinary switches. In Gen 3 a
    # switch-in weather change does not reorder the remaining move queue.
    speed = _speeds(work,table)
    switches = live[:, None] & requested & (actions >= 4)
    # An interrupted direct Baton resumes the already chosen foe slot, never
    # the ignored action supplied alongside the forced replacement request.
    saved_actor = jnp.where(live & state.pending_residual,state.queued_actor,-1)
    move_actions = jnp.where((saved_actor[:,None] == sides),state.queued_actions,actions)
    slot = jnp.clip(move_actions, 0, 3)
    struggle = ~jnp.any(usable_moves(state), axis=-1)
    if table.restrictions is not None:
        # Gen 3 batch W10 (WIRE-RULINGS M08.R1): the dispatched move follows the validator's PRIVATE legality, so a side
        # whose every slot is removed by Taunt, Torment, a hidden Imprison or the derived Disable slots uses Struggle,
        # whichever shown slot it chose (sim/side.ts:709-720; action_mask accepts every shown slot in that case).
        struggle = request_law.move_offers(state,table.restrictions,usable=usable_moves(state)).forced_struggle
    moves = state.moves[rows[:, None], sides, state.active, slot]
    charge_moves=state.charge_move[rows[:,None],sides,state.active]
    moves=jnp.where(charge_moves>0,charge_moves,moves)
    # Gen 3 batch W06 (WIRE-RULINGS M03.R1, R3, R8; X16): the ONE locked choice (state.get_locked_move): the oldest present
    # LockMove answerer (the five M03 slots, twoturnmove, mustrecharge) decides the queued move, BEFORE priority, target and
    # Focus Punch preparation, so the charge substitution above no longer has absolute precedence: an older lock overrides
    # it. The locked identity is the actual move (a slot-0 transport index is never executed in its place).
    _w06_choice=get_locked_move(state)
    moves=jnp.where(_w06_choice.held & (_w06_choice.move>0),_w06_choice.move,moves)
    moves = jnp.where(struggle, table.struggle, moves)
    # Fidelity M1: a mustrecharge holder's queued action is the pseudo-move 'recharge' (sim/side.ts
    # chooseMove, getLockedMove). It is no move (dex.moves.get misses): priority 0 and the user's
    # Speed order it, and no Focus Punch preparation or Pursuit can fire. Move id 0 has exactly that.
    # Gen 3 batch W06: the external recharge answer is the oldest answerer's transport move 0 (held, move 0); a zero
    # transport move does not erase it, and a younger recharge no longer overrides an older lock.
    _recharging = _w06_choice.held & (_w06_choice.source==locks.N_SLOTS+1)
    moves = jnp.where(_recharging, 0, moves)
    if _lifecycle_trace:_focus_capture=None
    if table.focus_punch is not None:
        if _lifecycle_trace:
            from . import engine_focus_punch_callbacks as focus_callbacks
            _public_trace,_focus_pending=focus_callbacks.begin(_public_trace,work,moves,slot,
                _direct_hit_context if _direct_hit_registered else None,table.focus_punch,
                ordinary=live & ~replacement,move_requests=(actions<4) & ~struggle)
        work=focusing.prepare(work,moves,table.focus_punch,ordinary=live & ~replacement,
            move_requests=(actions<4) & ~struggle)
        if _device_public is not None:
            # Two move choices cannot use the ordinary switch-order draw.
            # Keep it independent of the separate attack-order draw.
            _focus_first=jnp.where(speed[:,0]==speed[:,1],draws[:,0,11],
                (speed[:,1]>speed[:,0]).astype(jnp.int32))
            for _device_side in (_focus_first,1-_focus_first):
                device_public.move(_device_public,work,_device_side,moves[rows,_device_side],
                    live & ~replacement & ((_active(work.volatile,work,_device_side)&FOCUS_PUNCH)!=0),
                    pp_use=False,count_turn=False,preparation=True)
        if _lifecycle_trace:
            _public_trace,_focus_capture=focus_callbacks.finish(_public_trace,_focus_pending,work)
    pursuit_used = jnp.zeros_like(switches)
    pursuit_faint = jnp.zeros_like(state.done)
    if table.pursuit is not None:
        for side in range(2):
            initial_status = _active(state.status,state,side)
            initial_loaf = jnp.zeros_like(live)
            if table.entry is not None and table.entry.truant is not None:
                # Showdown 24c80eef data/mods/gen3/moves.ts:491: Pursuit checks source.volatiles['truant'].
                initial_loaf = (table.entry.truant[_active(state.ability,state,side)]
                    & ((_active(state.volatile,state,side) & jnp.uint32(TRUANT)) != 0))
            eligible = (live & ~replacement & (actions[:,side]<4) & switches[:,1-side]
                & ~struggle[:,side] & (initial_status!=m.SLP) & (initial_status!=m.FRZ)
                & ~initial_loaf)
            _faint_before_hp=work.hp
            if _device_public is not None:_device_pursuit_before=work
            _nightmare_before=work   # Gen 3 batch W13: the intercept's Effect Spore sleep on the pursuer
            # Gen 3 batch W18 (WIRE-RULINGS W18 "Order"): the interception's crit, computed ONCE on this pre-interception
            # state with the full ratio and handed to the intercept and to both device consumers below.
            _pursuit_crit=intercepts.intercept_critical(work,side,moves[:,side],draws[:,side],table,
                crit_third=crit_third_draws[:,side,0])
            work,used,fainted,_contact_reveals = intercepts.intercept(work,side,slot[:,side],moves[:,side],
                draws[:,side],table,eligible=eligible,contact_roll=phazing_draws[:,side],
                sleep_roll=effect_draws[:,side,2],_reveal_masks=True,   # tier D: an Effect Spore sleep's 2+effect[s][2]
                held_row=held_extra_draws[:,side],   # Gen 3 batch W21 (I4.R4): Focus Band hit 1, then Shell Bell
                critical=_pursuit_crit)
            _w21_pursuit_band,_w21_pursuit_bell=(_contact_reveals[2:] if len(_contact_reveals)==4
                else (jnp.zeros_like(used),jnp.zeros_like(used)))
            # Gen 3 batch W26 (P7a): the intercept is Pursuit's own useMove (gen3/moves.ts:513-516), so lastMoveUsed records
            # Pursuit with its type (Dark; no ModifyMove changes it) on the pursuer, as pursuit.py records last_move.
            _w26_pursuer=work.active[:,side]
            work=work._replace(last_used_move=work.last_used_move.at[jnp.arange(work.hp.shape[0]),side,_w26_pursuer].set(
                    jnp.where(used,moves[:,side],work.last_used_move[jnp.arange(work.hp.shape[0]),side,_w26_pursuer])),
                last_used_type=work.last_used_type.at[jnp.arange(work.hp.shape[0]),side,_w26_pursuer].set(
                    jnp.where(used,table.type[moves[:,side]].astype(jnp.int8),
                        work.last_used_type[jnp.arange(work.hp.shape[0]),side,_w26_pursuer])))
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
            if _device_public is not None and device_public.set_posterior_enabled(_device_public):
                # Use the hard support after the tagged move declaration, before contact ability or item reveals.
                # The read-only snapshot preserves the normal tracker write order, including with narrowing enabled.
                _sp_before=_device_pursuit_before;_sp_move=moves[:,side]
                _sp_crit=_pursuit_crit   # Gen 3 batch W18: the intercept's own resolved crit, not a recomputation
                _,_sp_num,_sp_den=intercepts._effectiveness(_sp_before,side,_sp_move,table)
                _sp_hp,_sp_after=_active(_sp_before.hp,_sp_before,1-side),_active(work.hp,work,1-side)
                _sp_sub=_active(_sp_before.substitute_hp,_sp_before,1-side)>0
                _sp_hit=_sp_sub & (_active(work.substitute_hp,work,1-side)<_active(_sp_before.substitute_hp,_sp_before,1-side))
                _sp_hard=device_public.posterior_move_hard(_device_public,_sp_before,side,_sp_move,used)
                device_public.set_posterior_strike(_device_public,_sp_before,side,_sp_move,_sp_move,_sp_crit,_sp_sub,
                    _w21_pursuit_band,jnp.where(_sp_sub,0,_sp_hp-_sp_after),_sp_hp,_sp_after,_sp_num,_sp_den,
                    used & ((_sp_hp>_sp_after) | _sp_hit),pursuit=True,hard_mask=_sp_hard)
            if _device_public is not None and device_public.law3_enabled(_device_public):
                # Set-posterior law 3: the intercept's damage reveal (engine_device_law.strike), on the hard support after
                # the tagged move declaration, as narrowing A reads it.
                _lw_before=_device_pursuit_before;_lw_move=moves[:,side]
                _lw_crit=_pursuit_crit   # Gen 3 batch W18: the intercept's own resolved crit, not a recomputation
                _,_lw_num,_lw_den=intercepts._effectiveness(_lw_before,side,_lw_move,table)
                _lw_hp,_lw_after=_active(_lw_before.hp,_lw_before,1-side),_active(work.hp,work,1-side)
                _lw_sub0=_active(_lw_before.substitute_hp,_lw_before,1-side);_lw_sub1=_active(work.substitute_hp,work,1-side)
                _lw_sub=_lw_sub0>0;_lw_hit=_lw_sub & (_lw_sub1<_lw_sub0)
                _lw_hard=device_public.law_move_hard(_device_public,_lw_before,side,_lw_move,used)
                device_public.law_strike(_device_public,_lw_before,side,_lw_move,_lw_move,_lw_crit,_lw_sub,
                    _w21_pursuit_band,jnp.where(_lw_sub,0,_lw_hp-_lw_after),_lw_hp,_lw_after,_lw_num,_lw_den,
                    used & ((_lw_hp>_lw_after) | _lw_hit),sub_before=_lw_sub0,sub_after=_lw_sub1,pursuit=True,
                    hard_mask=_lw_hard)
            # Tier D: the intercept's public ability reveals (it runs no device hooks): a Wonder Guard holder's TryHit line
            # on a blocked Pursuit (a Traced one: Pursuit is Dark, super-effective on Shedinja), the target's contact
            # ability's -status/-damage [from] ability line, and the pursuer's Synchronize. The target has not switched yet.
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,1-side,(used & intercepts.wonder_guard_blocked(work,side,moves[:,side],table))
                    | _contact_reveals[0])
                device_public.reveal_ability(_device_public,work,side,_contact_reveals[1])
            # BUG F (damage credit): the intercept's |-damage|, after its |move|...|[from] Pursuit line, is an untagged hit in the
            # pursuer's move window: B2 credits it to the pursuer's dealt sums (public_damage.apply) and the switching target's
            # taken, as the ordinary hit's damage/negative_hp_line/observe triple does below. A Substitute takes the hit with no
            # -damage line, so the target's HP drop is the credit (0 there).
            if _device_public is not None:
                _pursuit_dealt=_active(_device_pursuit_before.hp,_device_pursuit_before,1-side)-_active(work.hp,work,1-side)
                device_public.damage(_device_public,work,side,_pursuit_dealt,_pursuit_dealt,used)
                device_public.negative_hp_line(_device_public,work,1-side,used & (_pursuit_dealt>0),
                    source_class=device_public.negative_items.HP_ACTION)
                device_public.observe(_device_public,work,used)
                # Gen 3 batch W21: -heal|USER|..|[from] item: Shell Bell names the item (public_items INLINE); Focus Band's
                # -activate|..|item: Focus Band does not (no -enditem and no [from] item tag), so nothing is revealed there.
                device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),_w21_pursuit_bell)
                device_public.hp_line(_device_public,work,side,_w21_pursuit_bell,source_class=device_public.HP_ACTION)
            # END BUG F (damage credit)
            if _lifecycle_trace:
                _public_trace=status_callbacks.unknown(_public_trace,used)
            if _lifecycle_trace:work,_public_trace=_lum_update(work,table,used,_public_trace,_device_public=_device_public)
            else:work = _lum_update(work,table,used,_device_public=_device_public)
            # Gen 3 batch W09: the intercept's useMove post-hit Update (data/mods/gen3/scripts.ts:492), skipped where :490
            # returns first (a miss, a block, or a Substitute hit: no HP lost by the target).
            _w09_pursuit=used & (_active(work.hp,work,1-side)<_active(_faint_before_hp,work,1-side))
            if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_w09_pursuit,_public_trace,_device_public=_device_public)
            else:work=_w09_update(work,table,_w09_pursuit,_device_public=_device_public)
            if table.restrictions is not None:
                # Gen 3 batch W10 (WIRE-RULINGS M08.R2, X21): Grudge at the intercept faint. The interception is not a
                # runMove, so its Faint event fires in faint processing (runPursuitActivation's resolveFaints, sim/battle-
                # actions.ts:62-69; Gen <= 4 sim/battle.ts:2611-2615), before the holder departs. The effect is the
                # Pursuit Move (no futuremove) and the source's THEN-CURRENT lastMove is Pursuit (the intercept's own
                # moveUsed, pursuit.intercept). Every source slot with that id goes to 0 PP, permanently. Destiny Bond and
                # Grudge cannot both be held (each is removed at its holder's next move attempt), so the order between
                # this hook and the bond below never matters.
                _w10_grudge=restriction_rules.grudge_on_faint(table.restrictions,
                    holder_volatile=_active(work.volatile,work,1-side),
                    cause=jnp.where(fainted,restriction_rules.FAINT_PURSUIT_INTERCEPT,restriction_rules.FAINT_OTHER),
                    source_hp=_active(work.hp,work,side),source_last_move=_active(work.last_move,work,side),
                    source_moves=_active(work.moves,work,side),source_pp=_active(work.pp,work,side))
                work=work._replace(pp=work.pp.at[rows,side,work.active[rows,side]].set(_w10_grudge.pp))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w10_grudge.activated)
            # Destiny Bond holds through a switch until switch-out (gen4 pursuit's onBeforeSwitchOut,
            # inherited by Gen 3, does not remove it, unlike later gens): a Pursuit KO of the bonded
            # switcher faints the pursuer at faintMessages. useMove runs no BeforeMove, so the
            # pursuer's own bond is untouched (B2 still expires its bag on the Pursuit move line).
            _pursuit_bond=(fainted & ((_active(work.volatile,work,1-side)&jnp.uint32(DESTINY_BOND))!=0)
                & (_active(work.hp,work,side)>0))
            work=work._replace(hp=_set_active(work.hp,work,side,jnp.where(_pursuit_bond,0,_active(work.hp,work,side))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_pursuit_bond)
            if _device_public is not None:
                device_public.observe(_device_public,work,_pursuit_bond,record_damage=False)
                device_public.volatile(_device_public,work,side,'destinybond',jnp.zeros_like(used),used)
            work=_clear_fainted_boosts(work,_faint_before_hp,eligible=used)
            if _device_public is not None:
                # BUG F (last move): the intercept's move line carries [from] Pursuit; the device copies B2 (from_tag: no last
                # move, Choice lock or Truant anchor), and B2's STALL_ATTEMPT 0 on that line (a non-stall move) breaks the
                # public stall counter, which the ordinary move path below resets for a non-stall move too.
                device_public.move(_device_public,work,side,moves[:,side],used,pp_use=True,from_tag=True,
                    target_hp=_active(_device_pursuit_before.hp,_device_pursuit_before,1-side))
                device_public.feature(_device_public,side,work.active[:,side],'stall_counter',jnp.zeros_like(used,jnp.int32),used)
                # END BUG F (last move)
                device_public.port_count(_device_public,side,used,'pursuit')
                device_public.item_changes(_device_public,_device_pursuit_before,work,used)
            pursuit_used = pursuit_used.at[:,side].set(used)
            pursuit_faint |= fainted
    # Forecast: a Pursuit KO of a switching Cloud Nine / Air Lock holder runs its End at that faint (no earlier faint in the
    # step: the step's own HP is the baseline). Its switch then installs with no second End (switchIn's unfaintedActive).
    work,_public_trace=_forecast(work,table,live,fainted_since=state.hp,_public_trace=_public_trace,_lifecycle=_lifecycle_trace,
        _device_public=_device_public)
    bench = bench_indices(state.active)
    action_target = jnp.take_along_axis(bench, jnp.clip(actions - 4, 0, 4)[..., None], axis=2)[..., 0]
    switch_coin = jnp.where(resuming,entry_ties[:,0],draws[:,0,11])
    switch_first = jnp.where(speed[:,0] != speed[:,1],speed[:,1] > speed[:,0],switch_coin == 1).astype(jnp.int32)
    # Showdown 24c80eef sim/battle.ts:3080-3095 (commitChoices): when resuming after a Spikes-KO replacement,
    # the newly submitted instaswitch (newQueue) runs BEFORE the suspended instaswitch (oldQueue).
    instaswitch_first = jnp.where(has_queued_sw[:,0],1,jnp.where(has_queued_sw[:,1],0,switch_first)).astype(jnp.int32)
    active_first = jnp.where(replacement,instaswitch_first,switch_first)
    wants_switch = switches | (live[:,None] & replacement[:,None] & has_queued_sw)
    target = jnp.where(replacement[:,None] & has_queued_sw,state.queued_switch_target,action_target)
    entry_coin = jnp.where(resuming,entry_ties[:,1],draws[:,1,10])
    ord_ran = jnp.zeros_like(state.done)
    switch_faint = jnp.zeros_like(state.done)
    next_queued_switch_target = jnp.full_like(state.queued_switch_target,-1)
    run_switch_ready = state.queued_run_switch & (live & replacement)[:,None]
    # Each active's stored speed for runSwitch's speedSort: every active's at commitChoices (the frozen action
    # speeds above), then an entrant's own when its runSwitch is inserted, after its hazards and weather.
    stored_speed = speed
    for order in range(2):
        side = jnp.where(order == 0,active_first,1-active_first)
        old_active = work.active[rows,side]
        continues = jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)
        # Showdown 24c80eef data/mods/gen3/scripts.ts:16-33 (checkFainted): if the first simultaneous
        # replacement faints to Spikes while the battle continues, the second instaswitch stays queued
        # in oldQueue while the fainted side chooses its next replacement.
        suspend = (order == 1) & replacement & wants_switch[rows,side] & continues & switch_faint
        next_queued_switch_target = next_queued_switch_target.at[rows,side].set(
            jnp.where(suspend,target[rows,side],next_queued_switch_target[rows,side]))
        # Showdown 24c80eef sim/battle-actions.ts:69,116 & sim/battle.ts:2646 (commit 437926906):
        # runPursuitActivation calls resolveFaints({checkWin: false}) in Gen <= 4 and suppresses
        # checkWin even when Destiny Bond (or contact recoil) KOs the Pursuer's last Pokemon.
        # The switching side's bench Pokemon still enters (EntryHazard + AfterEntryHazard) before
        # runAction's resolveFaints({checkWinIfNoFaints: true, checkWin: true}) checks for a win.
        pursuit_switch = ~replacement & pursuit_used[rows,1-side]
        do_switch = wants_switch[rows,side] & (continues | pursuit_switch) & ~switch_faint
        if _lifecycle_trace:
            switch_baton=work.baton_pass[rows,side]
            # Retain outgoing Natural Cure before departure for the exact same-call
            # receipt below; unported incoming cures still refuse immediately.
            departure=jnp.zeros_like(do_switch)
            if table.entry is not None:
                departure=(_active(work.status,work,side)!=m.NONE) & (_active(work.hp,work,side)>0) & table.entry.natural_cure[_active(work.ability,work,side)]
            incoming=status_callbacks.entry_cure_possible(table,work.status[rows,side,target[rows,side]])
            _public_trace=status_callbacks.unknown(_public_trace,do_switch & incoming)
        if _lifecycle_trace:
            from . import engine_baton_pass_callbacks as baton_callbacks
            _public_trace,_baton_copy=baton_callbacks.before_copy(_public_trace,work,side,target[rows,side],
                _direct_hit_context if _direct_hit_registered else None,eligible=do_switch)
        work = passing.copy_to_recipient(work,side,target[rows,side],
            eligible=do_switch & work.baton_pass[rows,side])
        if _lifecycle_trace:
            _public_trace=baton_callbacks.after_copy(_public_trace,_baton_copy,work)
        if _lifecycle_trace:
            from . import engine_flash_fire_end_callbacks as _flash_end
            _public_trace,_flash_pending=_flash_end.begin(_public_trace,work,side,
                eligible=do_switch,baton=switch_baton,
                context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None)
        if _lifecycle_trace:
            from . import engine_natural_cure_callbacks as natural_cure_callbacks
            _public_trace,_natural_cure_pending=natural_cure_callbacks.begin(_public_trace,work,side,target[rows,side],table,
                _direct_hit_context if _direct_hit_registered else None,eligible=do_switch,baton=switch_baton)
            _public_trace=status_callbacks.unknown(_public_trace,do_switch & departure & ~natural_cure_callbacks.prospective(_natural_cure_pending))
        if _device_public is not None:
            _device_depart_before=work
            _device_baton=work.baton_pass[rows,side]
            device_public.switch_decision(_device_public,work,side,do_switch & ~replacement,baton=_device_baton)
        _forecast_before=work
        work=arrival.depart(work,side,table.entry,eligible=do_switch,copy_table=table.copy)   # W26: Mimic after Transform
        if _device_public is not None:device_public.depart(_device_public,_device_depart_before,work,side,table.entry,do_switch)
        if _lifecycle_trace:
            _public_trace=natural_cure_callbacks.finish(_public_trace,_natural_cure_pending,work)
        if _lifecycle_trace:
            _public_trace=_flash_end.finish(_public_trace,_flash_pending,work)
        # Forecast: a living Cloud Nine / Air Lock holder's End at this switch-out (its current ability, a Trace copy too),
        # before the incoming mon is installed: neither suppresses for this event.
        work,_public_trace=_forecast(work,table,do_switch,departed=(_forecast_before,side),_public_trace=_public_trace,
            _lifecycle=_lifecycle_trace,_device_public=_device_public)
        # Gen 3 batch W17 (gate G1): this installation (voluntary, replacement, Baton Pass or a resumed queued switch) swaps
        # the incoming member's party position with position 0 (sim/battle-actions.ts:145, :151-153), once, in this order.
        work = party_order.install_side(work,side,target[rows,side],eligible=do_switch)
        work = work._replace(active=work.active.at[rows,side].set(jnp.where(do_switch,target[rows,side],old_active)),
            baton_pass=work.baton_pass.at[rows,side].set(work.baton_pass[rows,side] & ~do_switch),
            forced_switch=work.forced_switch.at[rows,side].set(jnp.where(do_switch,False,work.forced_switch[rows,side])),
            active_turns=work.active_turns.at[rows,side].set(jnp.where(do_switch,0,work.active_turns[rows,side])))
        if table.items is not None:
            # Target pin 24c80eef (#12374, sim/battle-actions.ts:162-166): in Gens 3-4, a knocked-off Pokemon
            # loses any held item every time it switches in (before itemState/EntryHazard/SwitchIn; emits only
            # |-hint|, no |-enditem|, and keeps itemKnockedOff True).
            _knock_strip = do_switch & _active(work.item_knocked,work,side) & (_active(work.item,work,side)>0)
            work = work._replace(item=_set_active(work.item,work,side,jnp.where(_knock_strip,0,_active(work.item,work,side))))
            if _lifecycle_trace:_public_trace = status_callbacks.unknown(_public_trace,_knock_strip)
        if _lifecycle_trace:
            _public_trace=lifecycle_callbacks.installed(_public_trace,work,side,old_active,target[rows,side],
                eligible=do_switch,replacement=replacement,baton=switch_baton)
            _public_trace=baton_callbacks.finish_install(_public_trace,work,side,eligible=do_switch)
        if _device_public is not None:
            device_public.install(_device_public,work,side,do_switch)
            device_public.baton_copy(_device_public,work,side,old_active,do_switch & _device_baton)
            device_public.withdraw(_device_public,work,side,old_active,do_switch)
        work=history.record_switch(work,side,target[rows,side],eligible=do_switch)
        if table.entry is not None:
            # Showdown 24c80eef sim/battle-actions.ts:195-206: on turn > 0, EntryHazard (Spikes) and
            # AfterEntryHazard (weather setters & Forecast) run per-entrant inside switchIn before
            # the next Pokemon switches in.
            if _device_public is not None:_device_entry_before=work
            _faint_before_hp=work.hp
            _forecast_before=work
            if _lifecycle_trace:
                work,knocked_out,_public_trace = arrival.entry_hazards(work,side,table.entry,
                    eligible=do_switch,_weather_trace=_public_trace)
            else:
                work,knocked_out = arrival.entry_hazards(work,side,table.entry,eligible=do_switch)
            if _device_public is not None:device_public.entry_spikes(_device_public,_device_entry_before,work,side,do_switch)
            work=_clear_fainted_boosts(work,_faint_before_hp,eligible=do_switch)
            survived = do_switch & ~knocked_out
            if _device_public is not None:_device_weather_before=work
            if _lifecycle_trace:
                work,_public_trace = arrival.after_entry_hazard(work,side,table.entry,
                    eligible=survived,_weather_trace=_public_trace)
            else:
                work = arrival.after_entry_hazard(work,side,table.entry,eligible=survived)
            if _device_public is not None:
                device_public.entry_weather(_device_public,_device_weather_before,work,side,table.entry,survived)
            stored_speed = stored_speed.at[rows,side].set(jnp.where(survived,_speeds(work,table)[rows,side],stored_speed[rows,side]))
            # Forecast: this switchIn's own Forecast AfterEntryHazard, a weather its AfterEntryHazard set,
            # or a suppressor entrant's hazard faint End — BEFORE any second replacement installs.
            work,_public_trace=_forecast(work,table,do_switch,entered=(_forecast_before,side),
                _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)
            # Ordinary switch (order 103) inserts runSwitch (order 101) ahead of any second ordinary switch,
            # so its runSwitch resolves immediately here — unless runAction's resolveFaints({checkWinIfNoFaints:
            # true, checkWin: true}) (sim/battle.ts:2909) ends the battle right after switchIn (e.g. Pursuit +
            # Destiny Bond KO'd the Pursuer's last Pokemon), in which case the queued runSwitch never runs.
            post_switch_continues = jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)
            ord_survived = survived & ~replacement & post_switch_continues
            ord_entering = jnp.zeros_like(switches).at[rows,side].set(ord_survived)
            ord_coin = jnp.where(ord_ran,entry_ties[:,0],entry_coin)
            work,_public_trace = _run_switch_phase(work,table,ord_entering,active_battle=ord_survived,
                startup=False,include_weather=False,tie_coin=ord_coin,speed=stored_speed,
                _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)
            ord_ran = ord_ran | ord_survived
            if _lifecycle_trace:work,_public_trace=_lum_update(work,table,ord_survived,_public_trace,_device_public=_device_public)
            else:work = _lum_update(work,table,ord_survived,_device_public=_device_public)
            # Gen 3 batch W09: the ordinary switch's runSwitch action Update (sim/battle.ts:2988-2990; runSwitch is not
            # isSwitch).
            if _lifecycle_trace:work,_public_trace=_w09_update(work,table,ord_survived,_public_trace,_device_public=_device_public)
            else:work=_w09_update(work,table,ord_survived,_device_public=_device_public)
            # Forced instaswitch (order 3) queues runSwitch (order 101) behind any remaining instaswitch.
            run_switch_ready = run_switch_ready.at[rows,side].set(run_switch_ready[rows,side] | (survived & replacement))
            switch_faint |= knocked_out
        else:
            work=arrival.switch_in_status(work,side,eligible=do_switch & jnp.all(jnp.any(work.hp > 0,axis=2),axis=1))
    if table.entry is not None:
        # Batched runSwitch for all queued forced-replacement entrants once no Spikes KO paused the batch.
        continues = jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)
        run_now = replacement & continues & ~switch_faint & jnp.any(run_switch_ready,axis=1)
        batch_entering = run_switch_ready & run_now[:,None]
        work,_public_trace = _run_switch_phase(work,table,batch_entering,active_battle=run_now,
            startup=False,include_weather=False,tie_coin=entry_coin,speed=stored_speed,
            _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)
        next_queued_run_switch = jnp.where((replacement & continues & switch_faint)[:,None],run_switch_ready,False)
    else:
        next_queued_run_switch = jnp.zeros_like(state.queued_run_switch)
    post_switches_continues = jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)
    # The switch phase's Update runs after a runSwitch action. An entrant that faints to Spikes inside switchIn schedules
    # none, and the replacement request (or the battle's end) returns before any Update (sim/battle-actions.ts:195-214;
    # sim/battle.ts:2909-2911,2981-2990): a departed source's infatuation then survives to that boundary.
    _switch_update = live & post_switches_continues & ~switch_faint
    if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live & post_switches_continues,_public_trace,
        _device_public=_device_public,_source_update=_switch_update)
    else:work = _lum_update(work,table,live & post_switches_continues,_device_public=_device_public,_source_update=_switch_update)
    # Gen 3 batch W09: the switch phase's runSwitch Update, under the same mask as the infatuation source test (a Spikes KO
    # entrant's replacement request returns before it).
    if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_switch_update,_public_trace,_device_public=_device_public)
    else:work=_w09_update(work,table,_switch_update,_device_public=_device_public)
    priority = table.priority[moves]
    first = jnp.where(priority[:, 0] != priority[:, 1], priority[:, 1] > priority[:, 0],
        jnp.where(speed[:, 0] != speed[:, 1], speed[:, 1] > speed[:, 0], draws[:, 0, 0] == 1)).astype(jnp.int32)
    placeholders = jnp.sum(pursuit_used,axis=1,dtype=jnp.int32)
    # A Pursuit KO still installs the chosen switch in Gen 3. It cancels moves,
    # not that requeued switch; separate it from ordinary hazard cancellation.
    moves_cancelled = switch_faint | pursuit_faint
    protected = jnp.zeros_like(state.active,dtype=jnp.bool_)
    enduring = jnp.zeros_like(protected)
    # Stall lasts through the next ordinary turn unless refreshed by success.
    old_stall = work.protect_counter
    saved_stall = jnp.where(state.pending_residual[:,None],state.queued_stall,
        old_stall[rows[:,None],sides,work.active])
    queued_actor = jnp.full_like(state.queued_actor,-1)
    paused = jnp.zeros_like(live)
    displaced=jnp.zeros_like(state.active,dtype=jnp.bool_)
    work = work._replace(protect_counter=jnp.where(
        (live & ~replacement)[:,None,None],0,work.protect_counter))
    # Counter/Mirror Coat (design 3.A2.3): the 1-turn volatile's record of the last foe Move hit
    # on the Pokemon this turn. Priority -5 and Gen 3's faint cancellation keep the hit and the
    # reply in one step (a suspension follows only a Baton Pass, which deals no damage).
    _taken_amount=jnp.zeros_like(state.active)
    _taken_kind=jnp.zeros_like(state.active)    # 0 none, 1 Counter-able, 2 Mirror Coat-able
    # Gen 3 batch W12: [B,2] Revenge's attackedBy test (data/moves.ts:15062-15071): side s's active lost HP to the other
    # side's move this turn, the LAST hit's value (data/mods/gen3/scripts.ts:470; a Substitute hit records 0). Step-local
    # like the Counter record (thisTurn, sim/battle.ts:1737-1744): the same one-step argument as above.
    _w12_damaged=jnp.zeros_like(state.active,dtype=jnp.bool_)
    # Narrowing A: [B,2] a side's active was hit by the other side's move earlier this turn (HP or Substitute), the
    # Revenge condition set_posterior refuses (built only with the producer, so flag-off programs are unchanged).
    _sp_hit_by=jnp.zeros_like(state.active,dtype=jnp.bool_) if _device_public is not None and device_public.set_posterior_enabled(_device_public) else None
    # Set-posterior law 3 (engine_device_law): the same Revenge record for the law's strike verdicts.
    _law_hit_by=jnp.zeros_like(state.active,dtype=jnp.bool_) if _device_public is not None and device_public.law3_enabled(_device_public) else None
    for order in range(2):
        _faint_before_hp=work.hp
        side = jnp.where(order == 0, first, 1 - first)
        foe = 1 - side
        # Gen 3 batch W27 (M15; X7 scope note): the runMove actor of this action. A Snatch steal (X7 5.1) or a Magic Coat
        # bounce (X7 8.2) re-points `side` / `foe` at the EFFECTIVE user and target for the redirected useMove (positions
        # 5-13, X13); every runMove-level write (PP, last_move, Choice lock, AfterMove onward) keeps this actor.
        _w27_actor=side
        _w27_stolen=jnp.zeros_like(live)
        _w27_bounced=jnp.zeros_like(live)
        _bond_foe_hp=_active(work.hp,work,foe)
        move = moves[rows, side]
        chosen_slot=slot[rows,side]
        move,chosen_slot=repeating.override(work,side,move,chosen_slot,struggle=struggle[rows,side])
        caller_move=move
        charge_locked=_active(work.charge_move,work,side)>0
        _w06_action_before=work   # Gen 3 batch W06: the action's twoturnmove / mustrecharge starts (_lock_stamp_starts)
        chance = draws[rows, side]
        move_context = ~replacement | (state.pending_residual & (saved_actor == side))
        eligible = (live & move_context & ~paused & ~moves_cancelled & ~switches[rows, side]
            & ~pursuit_used[rows,side] & ~displaced[rows,side] & (_active(work.hp, work, side) > 0))
        # This actor's move action runs (a recharge or immobilised turn included) and ends with an Update; a cancelled,
        # paused or displaced action runs none (the infatuation source test below).
        _move_action_ran = eligible
        # Gen 3 batch W09: this action's drag Update (already run at the drag site) and Baton Pass switch request (no
        # closing Update); the end-of-action _w09_update below excludes both.
        _w09_dragged = jnp.zeros_like(eligible)
        _w09_passed = jnp.zeros_like(eligible)
        # Gen 3 batch W12 (M11b.R2, X7 position 1): runMove's `pokemon.activeMoveActions++` (sim/battle-actions.ts:274), once
        # per move action that runs, before mustrecharge, sleep, freeze, flinch, paralysis, confusion or Truant can stop it.
        # A cancelled (Gen 3 faint, sim/battle.ts:2655-2664), paused, switching, displaced or Pursuit-used actor runs no
        # runMove; the switch-time Pursuit interception (pursuit_used) is a useMove (data/mods/gen3/moves.ts:513-519) and the
        # called move below (Sleep Talk's dispatch) is never counted.
        work=work._replace(active_move_actions=work.active_move_actions.at[rows,side].set(
            gated.count_move_action(work.active_move_actions[rows,side],_move_action_ran)))
        # Destiny Bond ends at the holder's next move attempt: its onBeforeMove (priority -1), or
        # MoveAborted when sleep, freeze, flinch, paralysis, a confusion self-hit or Truant stops the
        # move (data/moves.ts destinybond condition). A Destiny Bond executed below sets it again
        # (gen6 onPrepareHit, inherited by Gen 3: consecutive uses succeed).
        work=work._replace(volatile=_set_active(work.volatile,work,side,jnp.where(eligible,
            _active(work.volatile,work,side)&jnp.uint32(~DESTINY_BOND&0xffffffff),_active(work.volatile,work,side))))
        if _device_public is not None:device_public.destiny_bond(_device_public,work,side,eligible)
        # Gen 3 batch W14 (M09c; X7 2.1): Rage's onBeforeMove (priority 100, data/moves.ts:14578-14582) removes it at every
        # move attempt that reaches BeforeMove, whatever stops the move afterwards (recharge, sleep, freeze, flinch,
        # confusion, paralysis, Truant): the Destiny Bond mask above. The switch-time Pursuit interception is not a runMove
        # (X21) and never reaches this loop (pursuit_used). Silent (debug only), so no public write: B2 keeps a published
        # 'rage' until switch or faint (src/pokezero/showdown.py _SINGLEMOVE_VOLATILES lacks it).
        work=work._replace(volatile=_set_active(work.volatile,work,side,
            power_markers.clear_before_move(_active(work.volatile,work,side),attempted=eligible).volatile))
        if table.restrictions is not None:
            # Gen 3 batch W10 (WIRE-RULINGS M08.R4, X7.2 item 1): Grudge's onBeforeMove, priority 100, the first gate: it is
            # removed at EVERY move attempt of its holder, a recharge turn included (restrictions.grudge_clear), before the
            # recharge gate (11). runMove only: the Pursuit interception above runs no BeforeMove (X21).
            work=work._replace(volatile=_set_active(work.volatile,work,side,
                restriction_rules.grudge_clear(_active(work.volatile,work,side),attempt=eligible)))
        # Fidelity M1: mustrecharge's onBeforeMove (data/conditions.ts, priority 11) runs before sleep (10),
        # freeze, flinch, confusion and Gen 3 Truant: cant|X|recharge, the volatile ends, the move stops
        # (MoveAborted, so Destiny Bond above still ended). No sleep or confusion tick, Truant not shown.
        _recharge_turn=eligible & (_active(work.recharge_counter,work,side)>0)
        work=work._replace(recharge_counter=_set_active(work.recharge_counter,work,side,
            jnp.where(_recharge_turn,0,_active(work.recharge_counter,work,side))))
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_recharge_turn)
        if _device_public is not None:device_public.recharge_turn(_device_public,work,side,_recharge_turn)
        eligible=eligible & ~_recharge_turn
        # Gen 3 batch W14: the recharge stop is a BeforeMove false, so runMove runs MoveAborted (Charge's removal below).
        _w14_aborted=_recharge_turn
        sleep_usable=jnp.zeros_like(live);early_bird=jnp.zeros_like(live)
        if table.sleep_talk is not None:
            sleep_usable=table.sleep_talk.move[move]
            early_bird=table.sleep_talk.early_bird[_active(work.ability,work,side)]
        # Gen 3 batch W12 (M11b.R3, X3): Snore's sleepUsable (data/moves.ts:17165) is its sleep ELIGIBILITY only: it reaches
        # the slp onBeforeMove (cant slp, then the move continues and skippedTime counts the turn,
        # data/mods/gen3/conditions.ts:24-41) through `_sleep_eligible`, never the Sleep Talk dispatch below, which stays
        # keyed on `sleep_usable` (Sleep Talk only). The lifecycle observers model Sleep Talk only: a Snore lane fails closed.
        _snore_usable=jnp.zeros_like(live)
        if table.gated_moves is not None:
            _snore_usable=gated.sleep_usable(table.gated_moves,move)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,eligible & _snore_usable)
        _sleep_eligible=sleep_usable | _snore_usable
        loafing=jnp.zeros_like(live)
        if table.entry is not None and table.entry.truant is not None:
            # Showdown 24c80eef data/mods/gen4/abilities.ts:570-575 (inherited by Gen 3): checks volatiles['truant'].
            loafing=table.entry.truant[_active(work.ability,work,side)] & ((_active(work.volatile,work,side) & jnp.uint32(TRUANT)) != 0)
        if _lifecycle_trace:
            from . import engine_sleep_blocked_callbacks as sleep_blocked_callbacks
            _sleep_blocked_old_work=work
            _public_trace,_sleep_blocked_pending=sleep_blocked_callbacks.begin(_public_trace,work,side,move,
                _direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,table.sleep_talk,
                eligible=eligible,sleep_usable=sleep_usable,early_bird=early_bird,loafing=loafing)
        if _lifecycle_trace:
            from . import engine_before_move_blocked_callbacks as before_move_blocked_callbacks
            _public_trace,_before_move_blocked_pending=before_move_blocked_callbacks.begin(_public_trace,work,side,move,caller_move,chance[:,1:4],
                _direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,
                eligible=eligible,sleep_usable=sleep_usable,loafing=loafing)
        if _lifecycle_trace:
            from . import engine_sleep_talk_callbacks as sleep_talk_callbacks
            _public_trace,_sleep_talk_pending=sleep_talk_callbacks.begin(_public_trace,work,side,caller_move,chosen_slot,
                _direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,table.sleep_talk,
                choice_roll=sleep_talk_draws[rows,side],eligible=eligible,sleep_usable=sleep_usable,early_bird=early_bird,loafing=loafing)
        if _device_public is not None:_device_before_move=work
        # Fidelity WH (C-lite): a defrost move (Sacred Fire). Gen 3's frz onBeforeMove (data/mods/gen4/conditions.ts:
        # 89-97) consumes the 20% thaw roll first (draws[s][1] < 20 thaws it); failing it, a defrost move still proceeds
        # frozen (confusion and flinch can then stop it), and frz's onModifyMove thaws it in useMove below. Without the
        # effects table no move is a defrost move. The lifecycle path refuses a frozen defrost user.
        _defrost=table.effects.defrost[move] if table.effects is not None else False
        # Gen 3 batch W10 (WIRE-RULINGS M08.R4, X7.2; restrictions.before_move_block): Disable (priority 7) and a foe's
        # Imprison (4) run after flinch (8) and before confusion (3); Taunt (0) after paralysis (1). `move` is the outer move
        # after Encore's OverrideAction (a Sleep Talk call is not re-checked: useMove runs no BeforeMove). Disable compares
        # the CANONICAL id with disable_move, never a slot. Nothing sits between flinch and Disable, so a Disable or Imprison
        # failure enters mechanics.before_move as a flinch-position block: sleep, freeze and Truant above it still run,
        # and confusion, attraction and paralysis below it do not tick or roll. Each block is a BeforeMove false, so it runs
        # the existing MoveAborted cleanup (Destiny Bond above; the two-turn charge via charging.clear and W06's Bide via
        # bide_before_move(can_act=) below) and reaches neither PP nor moveUsed: last_move keeps the previous identity.
        _w10_block=None
        _w10_flinched=(_active(work.volatile, work, side) & FLINCH) != 0
        if table.restrictions is not None:
            _w10_block=restriction_rules.before_move_block(table.restrictions,move,
                taunt_counter=_active(work.taunt_counter,work,side),disable_move=_active(work.disable_move,work,side),
                disable_counter=_active(work.disable_counter,work,side),foe_volatile=_active(work.volatile,work,foe),
                foe_moves=_active(work.moves,work,foe),foe_alive=_active(work.hp,work,foe)>0)
            _w10_flinched=_w10_flinched | (eligible & (_w10_block.disable | _w10_block.imprison))
        before = m.before_move(_active(work.status, work, side), _active(work.status_counter, work, side),
            _active(work.confusion_counter, work, side), thaw_roll=chance[:, 1],
            paralysis_roll=chance[:, 2], confusion_roll=chance[:, 3],
            flinched=_w10_flinched,
            sleep_usable=_sleep_eligible,early_bird=early_bird,loafing=loafing,defrost_move=_defrost,
            infatuated=((_active(work.volatile,work,side)&jnp.uint32(ATTRACT))!=0)
                & (_active(work.hp,work,foe)>0),attract_roll=effect_draws[rows,side,4])
        if _w10_block is not None:
            # Taunt (priority 0) fails a Status move that passed every earlier gate (paralysis included).
            _w10_taunt=eligible & before.can_act & _w10_block.taunt
            before=before._replace(can_act=before.can_act & ~_w10_taunt)
            if _lifecycle_trace:
                # No owning lifecycle receipt exists for the three cant lines: UNKNOWN there (fail closed).
                _public_trace=status_callbacks.unknown(_public_trace,eligible & _w10_block.blocked)
        if _lifecycle_trace and table.effects is not None:
            _public_trace=status_callbacks.unknown(_public_trace,eligible & _defrost & (_active(work.status,work,side)==m.FRZ))
        if _device_public is not None:device_public.before_move(_device_public,work,side,before,eligible,loafing=loafing,sleep_usable=_sleep_eligible)
        if _lifecycle_trace:
            from . import engine_outcome_diagnostics as _before_move_diagnostics
            _public_trace=_before_move_diagnostics.record_before_move_on_tape(_public_trace,before,side,
                work.active[rows,side],move,caller_move,_active(work.status,work,side),
                _active(work.status_counter,work,side),_active(work.confusion_counter,work,side),
                hp=_active(work.hp,work,side),maximum=_active(work.max_hp,work,side),ability=_active(work.ability,work,side),
                thaw_roll=chance[:,1],paralysis_roll=chance[:,2],confusion_roll=chance[:,3],
                flinched=(_active(work.volatile,work,side)&FLINCH)!=0,
                sleep_usable=sleep_usable,early_bird=early_bird,loafing=loafing,eligible=eligible,active=live)
        if _lifecycle_trace:
            old_status=_active(work.status,work,side)
            _public_trace=status_callbacks.changed(_public_trace,side,work.active[rows,side],old_status,
                before.status,jnp.where(old_status==m.SLP,status_callbacks.WAKE,status_callbacks.THAW),
                eligible=eligible & (old_status!=m.NONE) & (before.status==m.NONE))
        _nightmare_before=work   # Gen 3 batch W13: the natural wake (slp's onBeforeMove cureStatus) ends Nightmare
        work=talking.before_move(work,side,before.status,eligible=eligible,sleep_usable=_sleep_eligible)
        for name, value in (("status", before.status), ("status_counter", before.counter),
                            ("confusion_counter", before.confusion_counter)):
            current = getattr(work, name)
            work = work._replace(**{name: _set_active(current, work, side,
                jnp.where(eligible, value, _active(current, work, side)))})
        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
        if _lifecycle_trace:
            _public_trace,_sleep_blocked_capture=sleep_blocked_callbacks.finish(_public_trace,_sleep_blocked_pending,work,before)
            _public_trace,_before_move_blocked_capture=before_move_blocked_callbacks.finish(_public_trace,_before_move_blocked_pending,work,before)
            _public_trace=kernel_risks.pre_move_on_tape(_public_trace,_sleep_blocked_old_work,side,before,
                eligible=eligible,active=live,captured_sleep=_sleep_blocked_capture,captured_before_move=_before_move_blocked_capture)
        if _device_public is not None:device_public.observe(_device_public,work,eligible)
        own_stats = _active(work.stats, work, side)
        own_boosts = _active(work.boosts, work, side)
        confusion_num,confusion_den = (1,1)
        if table.items is not None:
            confusion_num,confusion_den = held.attack_modifier(table.items,
                _active(work.item,work,side),_active(work.species,work,side),jnp.ones_like(eligible))
        guts = jnp.zeros_like(eligible)
        hustle = jnp.zeros_like(eligible)
        confusion_defense_num,confusion_defense_den = (1,1)
        if table.items is not None:
            # Gen 3 batch W22 (I6): the self-hit is getDamage(pokemon, pokemon, 40), a Physical hit on the user itself
            # (data/mods/gen4/conditions.ts:77; sim/battle-actions.ts:1649-1655), so the holder's own Def item applies
            # (Metal Powder on an untransformed Ditto), chained with its ability below through the same Q12 ModifyDef
            # chain as an ordinary hit. The flag is the acting side's own pokemon.transformed.
            confusion_defense_num,confusion_defense_den = held.defense_modifier(table.items,
                _active(work.item,work,side),_active(work.species,work,side),jnp.ones_like(eligible),
                transformed=work.transformed[rows,side])
        if table.combat is not None:
            ability = _active(work.ability,work,side)
            guts = table.combat.guts[ability]
            hustle = table.combat.hustle[ability]
            confusion_num,confusion_den = traits.attack_modifier(table.combat,ability,
                _active(work.status,work,side),True,item_num=confusion_num,item_den=confusion_den)
            # Damage modifiers: the self-hit is getDamage(pokemon, pokemon, 40), so a statused Marvel Scale holder's own
            # ModifyDef applies (combat.defense_modifier); the typeless move takes no type item.
            confusion_defense_num,confusion_defense_den = traits.defense_modifier(table.combat,ability,
                _active(work.status,work,side),True,item_num=confusion_defense_num,item_den=confusion_defense_den)
        confusion_damage = m.gen3_damage(level=_active(work.level, work, side), power=40,
            attack=own_stats[:, 1], defense=own_stats[:, 2],
            attack_stage=own_boosts[:, 0], defense_stage=own_boosts[:, 1],
            typeless=True, burned=_active(work.status, work, side) == m.BRN,
            guts=guts,hustle=hustle,
            attack_num=confusion_num,attack_den=confusion_den,
            defense_num=confusion_defense_num,defense_den=confusion_defense_den,
            roll=85 + chance[:, 5])
        hp = _active(work.hp, work, side)
        if _lifecycle_trace:
            _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.CONFUSION_HP,
                eligible & before.confusion_self_hit,active=live)
        _w21_confusion_band = jnp.zeros_like(eligible)
        if table.held_extra is not None:
            # Gen 3 batch W21 (WIRE-RULINGS I4.R1): the self-hit is Move damage (data/mods/gen4/conditions.ts:77-84), so the
            # holder's own Focus Band can leave it at 1 HP (its own row's column 13). Nothing then faints, so the queue is
            # not cancelled below. `enduring` is the holder's own Endure this turn, which would cap the hit first.
            _w21_confusion_band = held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),hp,confusion_damage,
                held_rules.focus_band_confusion_roll(held_extra_draws[rows,side]),enduring=enduring[rows,side],
                eligible=eligible & before.confusion_self_hit).activated
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_confusion_band)
        hp = jnp.where(eligible & before.confusion_self_hit,
            jnp.maximum(_w21_confusion_band.astype(hp.dtype), hp - confusion_damage), hp)
        work = work._replace(hp=_set_active(work.hp, work, side, hp))
        # Fidelity patch B: the self-hit's -damage|X|..|[from] confusion is an HP line; B2's absent-item evidence
        # takes it as action-phase HP in either phase (pokezero.belief _ACTION_PHASE_ONLY_HP_TAGS).
        if _device_public is not None:device_public.hp_line(_device_public,work,side,eligible & before.confusion_self_hit,source_class=device_public.HP_ACTION)
        # Gen 3 singles cancels all queued actions after any faint, not only
        # the fainted mon's move. A confusion self-KO therefore skips the foe.
        moves_cancelled |= eligible & (hp == 0)
        if table.solar_beam is not None or table.two_turn is not None:
            # twoturnmove's onMoveAborted (data/conditions.ts:320-322; sim/battle-actions.ts:314): a BeforeMove failure
            # (sleep, freeze, flinch, Truant, confusion self-hit, attraction, full paralysis) clears the charge. Gen 3 batch
            # W07 (M04.R2): the same shared leaves and the same clear for the seven two-turn members as for Solar Beam.
            if _lifecycle_trace and table.two_turn is not None:_public_trace=status_callbacks.unknown(_public_trace,
                eligible & ~before.can_act & table.two_turn.charge[_active(work.charge_move,work,side)])
            work=charging.clear(work,side,eligible=eligible & ~before.can_act)
        # Gen 3 batch W06 (WIRE-RULINGS M03.R2, R4; X7.2 item 11; X25): Bide's onBeforeMove at priority 0, after every
        # earlier BeforeMove handler (recharge 11, sleep/freeze 10, Truant 9, flinch 8, confusion 3, attraction 2,
        # paralysis 1: m.before_move and _recharge_turn above), for WHATEVER move the holder is about to run
        # (locked_moves.bide_before_move, contract C3). An earlier handler that stopped the holder (a confusion self-hit
        # included: bide_self_hit's transient sum is never written) runs MoveAborted, which removes Bide (M03.R2, kept apart
        # from X25). Nonfinal: -activate; a Bide move then ends in its beforeMoveCallback BEFORE PP and moveUsed with no
        # MoveAborted (sim/battle-actions.ts:328-334); any other move runs on. Final: -end, then a failure or the release
        # through tryMoveHit (data/mods/gen3/moves.ts:64-98); BeforeMove returns false either way: no PP, no moveUsed, no
        # AfterMove / AfterMoveSecondarySelf (no King's Rock, no Shell Bell), MoveAborted removes Bide.
        _w06_bide_stop=jnp.zeros_like(live);_w06_release=jnp.zeros_like(live);_w06_bide_aborted=jnp.zeros_like(live)
        if table.locked_moves is not None:
            _w06_lock=active_lock(work,side)
            _w06_bide_move=_w06_lock.locked_move[:,locks.SLOT_BIDE]   # the bide id, read before the slot is removed
            _w06_bide_holder=_move_action_ran & locks.present(_w06_lock)[:,locks.SLOT_BIDE]
            _w06_lock,_w06_bide=locks.bide_before_move(table.locked_moves,_w06_lock,eligible=_move_action_ran,
                can_act=eligible & before.can_act,executing_bide=table.locked_moves.kind[move]==locks.KIND_BIDE,
                foe_active=work.active[rows,foe])
            work=_lock_put(work,side,_w06_lock)
            # Both duration-1 exits (-fail and the release, opposing or self-target) print -end|X|Bide: the public bag
            # drops bide (engine_device_public_hooks.bide_turn). The stored amount is never read there.
            if _device_public is not None:device_public.bide_turn(_device_public,work,side,_w06_bide,_move_action_ran)
            _w06_bide_stop=_w06_bide.stops_move | _w06_bide.fail | _w06_bide.release
            # Gen 3 batch W14 x W06: Bide's duration-1 BeforeMove returns false on fail or release, running MoveAborted
            # (clearing Charge); a nonfinal Bide stop ends in beforeMoveCallback without MoveAborted (WIRE-RULINGS:228).
            _w06_bide_aborted=_w06_bide.fail | _w06_bide.release
            # An opposing-source release runs the ordinary hit pipeline below against the CURRENT foe active (an inactive
            # source retargets, M03.R4), as the Bide move (fixed damage 2 x totalDamage, no crit, no PP, no moveUsed).
            _w06_release=_w06_bide.release & ~_w06_bide.self_target
            # X25 self-source release: tryMoveHit(holder, holder, bide). The holder's own Invulnerability (none at this
            # base), Normal-type immunity (a Ghost holder is immune), accuracy 100 against its OWN accuracy and evasion
            # stages with its own Hustle / Compound Eyes / Sand Veil, ONE roll on draws[s][6], then 2 x totalDamage of fixed
            # damage to the holder: its own Substitute does not block (target === source), no Wonder Guard (target ===
            # source), no gotAttacked, no Counter record (an ally source). Focus Band on this damage is refused by
            # ported/m03.json until W21. The holder can faint; a faint cancels the remaining actions.
            _w06_self=_w06_bide.release & _w06_bide.self_target
            _w06_self_typ=table.type[_w06_bide_move]
            _w06_self_types=_active(work.types,work,side)
            _w06_self_immune=(table.type_num[_w06_self_typ,_w06_self_types[:,0]]
                * table.type_num[_w06_self_typ,_w06_self_types[:,1]])==0
            _w06_self_ability=_active(work.ability,work,side)
            _w06_self_hustle=jnp.zeros_like(live);_w06_self_eyes=jnp.zeros_like(live);_w06_self_veil=jnp.zeros_like(live)
            if table.combat is not None:
                _w06_self_hustle=table.combat.hustle[_w06_self_ability] & table.combat.physical_type[_w06_self_typ]
                _w06_self_eyes=table.combat.compound_eyes[_w06_self_ability]
            if table.weather is not None:
                _w06_self_veil=table.weather.sand_veil[_w06_self_ability] & (climate.effective(table.weather,work.weather,
                    work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])==climate.SAND)
            _w06_self_boosts=_active(work.boosts,work,side)
            if table.held_extra is None:
                _w06_self_hit=m.accuracy_hit(jnp.full_like(move,100),_w06_self_boosts[:,5],_w06_self_boosts[:,6],chance[:,6],
                    hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)
            else:
                _w06_self_hit=held_rules.accuracy_hit(table.held_extra,_active(work.item,work,side),jnp.full_like(move,100),
                    _w06_self_boosts[:,5],_w06_self_boosts[:,6],chance[:,6],
                    hustle=_w06_self_hustle,compound_eyes=_w06_self_eyes,sand_veil=_w06_self_veil)
            if table.two_turn is not None:
                # Gen 3 batch W07 x W06: holder's own Invulnerability event on self-source Bide release.
                _w06_self_hit=_w06_self_hit & ~two_turn_rules.semi_invulnerable(table.two_turn,_active(work.charge_move,work,side))
            _w06_self_hp=_active(work.hp,work,side)
            _w06_self_cap=_w06_self_hp
            if table.held_extra is not None:
                # Gen 3 batch W21 x W06: Focus Band on self-source Bide release (Move damage on the holder, hit 1).
                _w06_self_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),_w06_self_hp,
                    _w06_bide.damage,held_rules.focus_band_roll(1,held_extra_draws[rows,side]),
                    enduring=enduring[rows,side],eligible=_w06_self & _w06_self_hit & ~_w06_self_immune).activated
                _w06_self_cap=jnp.where(_w06_self_band,held_rules.capacity(_w06_self_hp,focus_band=True),_w06_self_cap)
            _w06_self_dealt=jnp.where(_w06_self & _w06_self_hit & ~_w06_self_immune,
                jnp.minimum(_w06_self_cap,_w06_bide.damage),0)
            work=work._replace(hp=_set_active(work.hp,work,side,_w06_self_hp-_w06_self_dealt))
            moves_cancelled |= _w06_self & (_w06_self_hp-_w06_self_dealt==0)
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,_w06_self_dealt>0,source_class=device_public.HP_ACTION)
                device_public.observe(_device_public,work,_w06_self)
            # No lifecycle receipt owns -activate / -end / -fail |move: Bide| or the release: fail closed (UNKNOWN).
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_bide_holder)
        acts = eligible & before.can_act & ~moves_cancelled
        acts &= ~_w06_bide_stop   # Gen 3 batch W06: Bide's BeforeMove false / beforeMoveCallback: no PP, no moveUsed
        # Gen 3 batch W14: BeforeMove returned false (sleep, freeze, flinch, a confusion self-hit, paralysis, attraction,
        # Truant, or Bide's duration-1 fail/release): MoveAborted names the chosen move (sim/battle-actions.ts:312-321).
        # The no-PP return below and a nonfinal Bide beforeMoveCallback stop run neither MoveAborted nor AfterMove.
        _w14_aborted=_w14_aborted | (eligible & ~before.can_act) | _w06_bide_aborted
        if table.solar_beam is not None or table.two_turn is not None:
            # Gen 3 batch W07 x W06: Bide duration-1 BeforeMove false runs MoveAborted, clearing any held twoturnmove.
            work=charging.clear(work,side,eligible=_w06_bide_aborted)
        active = work.active[rows, side]
        old_pp = work.pp[rows, side, active, chosen_slot]
        # Gen 3 batch W06 (M03.R3; locked_moves contract C2): runMove deducts no PP while getLockedMove() is set at the PP
        # point (after BeforeMove, sim/battle-actions.ts:336-347), whatever move executes (an Encore-overridden Metronome
        # included), and a locked move at 0 PP still runs. The first Thrash / Rollout / Uproar / Bide turn pays (the
        # volatile is added later). charge_locked keeps its own existing exemption.
        _w06_exempt=jnp.zeros_like(live)
        if table.locked_moves is not None:
            _w06_exempt=locks.pp_exempt(active_lock(work,side))
        acts &= charge_locked | _w06_exempt | struggle[rows,side] | (old_pp>0)
        used_pp = 1
        if table.pressure is not None:
            used_pp = pp_cost.cost(table.pressure,move,_active(work.types,work,side),
                _active(work.ability,work,foe),_active(work.hp,work,foe))
        work = work._replace(pp=work.pp.at[rows, side, active, chosen_slot].set(
            jnp.where(acts & ~charge_locked & ~_w06_exempt & ~struggle[rows, side], jnp.maximum(0, old_pp - used_pp), old_pp)))
        # moveUsed (sim/battle-actions.ts:348; the state.py last_move contract, Gen 3 batch W10): the OUTER move after the
        # Encore OverrideAction and the BeforeMove / PP gates (`acts`), before any Sleep Talk selection below and before
        # accuracy, Protect or immunity, so none of those can undo it. Struggle records its own id.
        work=work._replace(last_move=_set_active(work.last_move,work,side,
            jnp.where(acts,caller_move,_active(work.last_move,work,side))))
        # Gen 3 batch W26 (M13.R5, P7a; VERDICT-WRITE-AHEAD-EXTENSION section 3): lastMoveUsed is separate use-time history.
        # The outer move's useMove (data/mods/gen3/scripts.ts:145) records it here, after BeforeMove and the PP gate; a
        # called move overwrites it below at its own useMove ("ending on the deepest use reached"). Never read from or
        # written to last_move.
        work=work._replace(last_used_move=_set_active(work.last_used_move,work,side,
                jnp.where(acts,caller_move,_active(work.last_used_move,work,side))),
            last_used_type=_set_active(work.last_used_type,work,side,
                jnp.where(acts,table.type[caller_move].astype(jnp.int8),_active(work.last_used_type,work,side))))
        # A lock can transport an unknown move through slot zero. Encore needs a real slot for the outer move.
        history_slot=jnp.where(work.moves[rows,side,active,chosen_slot]==caller_move,chosen_slot,-1)
        work=history.record_move(work,side,history_slot,eligible=acts,struggle=struggle[rows,side])
        placeholders += acts.astype(jnp.int32)
        caller_acts=acts
        if table.effects is not None:
            # Fidelity WH (C-lite): frz's onModifyMove (data/conditions.ts:106-111, inherited by Gen 3) runs in useMove's
            # ModifyMove (data/mods/gen3/scripts.ts:145-153), before the move line, the accuracy roll, Protect and type
            # immunity: a frozen user of a defrost move thaws even when the move then misses or fails
            # (-curestatus|X|frz|[from] move: Sacred Fire). Published by the observe just below.
            _thawed=caller_acts & table.effects.defrost[move] & (_active(work.status,work,side)==m.FRZ)
            work=work._replace(status=_set_active(work.status,work,side,jnp.where(_thawed,m.NONE,_active(work.status,work,side))),
                status_counter=_set_active(work.status_counter,work,side,jnp.where(_thawed,0,_active(work.status_counter,work,side))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_thawed)
        if _device_public is not None:_device_move_before=work
        if _device_public is not None:
            device_public.observe(_device_public,work,eligible)
            device_public.move(_device_public,work,side,caller_move,caller_acts,locked_continuation=charge_locked | _w06_exempt,
                pp_use=~charge_locked & ~_w06_exempt & ~struggle[rows,side],original=not False,pressure_table=table.pressure)
        # Gen 3 batch W14 (M09c.R2, X3): the move AfterMove names is the one ACTUALLY executed, battle.activeMove
        # (sim/battle-actions.ts:367): the called move after a Sleep Talk call that executes, otherwise the outer move. The
        # Sleep Talk branch below assigns `move = called` even when the call cannot execute; that selection never counts.
        _w14_executed=caller_move
        if table.sleep_talk is not None:
            called,usable=talking.choose(table.sleep_talk,_active(work.moves,work,side),
                _active(work.pp,work,side),sleep_talk_draws[rows,side])
            executes=((_active(work.status,work,side)==m.SLP) & usable
                & (_active(work.encore_counter,work,side)==0)
                & (_active(work.choice_move,work,side)==0))
            move=jnp.where(sleep_usable,called,move)
            acts &= ~sleep_usable | executes
            _w14_executed=jnp.where(sleep_usable & executes,called,caller_move)
            placeholders += (acts & sleep_usable).astype(jnp.int32)
            # Gen 3 Pressure + called moves (24c80eef, upstream #12220 / 9b5c760fc;
            # data/mods/gen3/scripts.ts:198-210): when Sleep Talk calls a move targeting
            # a living Pressure foe, deduct +1 extra PP from the caller (Sleep Talk)
            # before TryMove/Try/accuracy/Protect/Substitute/immunity. The other four
            # callers pay in the W25 block below (their immediate caller's own slot).
            if table.pressure is not None:
                called_extra=pp_cost.cost(table.pressure,move,_active(work.types,work,side),
                    _active(work.ability,work,foe),_active(work.hp,work,foe))-1
                caller_pp=work.pp[rows,side,active,chosen_slot]
                work=work._replace(pp=work.pp.at[rows,side,active,chosen_slot].set(
                    jnp.where(acts & sleep_usable & ~charge_locked & ~_w06_exempt & ~struggle[rows,side],
                        jnp.maximum(0,caller_pp-called_extra),caller_pp)))
        # BUG G: Gen 3 useMoveInner prints the called move's |move|...|[from] Sleep Talk line right after ModifyMove
        # (data/mods/gen3/scripts.ts:120-165), before its own TryMove/Try gates: Counter's onTry, Damp's TryMove and the like
        # fail it only after the line, so the reveal is decided here, ahead of those gates (B2 reveals it, 0 PP charged).
        _called_line=acts & (move!=caller_move)
        _line_caller=caller_move          # the immediate caller of the called line printed below
        _w25_random=jnp.zeros_like(acts)  # that line's caller is one of the four: B2's RANDOM_CALLER reveals no set move
        _w25_reached=acts
        if table.callers is not None:
            # Gen 3 batch W25 (WIRE-RULINGS M12.R2-R4, R7): Metronome, Assist, Mirror Move and Nature Power call from the
            # caller's own onHit, inside this one move action. Everything above (BeforeMove, PP, last_move, history) was the
            # SELECTED caller's and stays so (X13: caller_move); everything below runs the executed `move`, with its own
            # ModifyMove, Snatch PrepareHit, Try, accuracy, Protect, immunity and targeting. A caller that cannot hand off
            # stops the action here.
            # Encore can replace the queued lock with a caller. Only the lock itself skips dispatch (M03.R3).
            _w25_locked=_w06_choice.held[rows,side] & (_w06_choice.move[rows,side]==caller_move)
            _w25=caller_wire.dispatch(table,work,side,move,acts=acts & ~_w25_locked,
                metronome_draw=metronome_draws[rows,side],caller_pick_draw=caller_pick_draws[rows,side],
                accuracy_roll=chance[:,6])
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                acts & ~_w25_locked & (table.callers.table.kind[move]>0))
            if table.pressure is not None:
                work=work._replace(pp=caller_wire.charge_pressure(table.pressure,work,side,_w25,
                    eligible=acts & ~struggle[rows,side]))
            if _device_public is not None:
                # Every reached move prints its line, outermost first. The last one is printed after the Try gates below.
                for _level in range(caller_rules.MAX_CALL_DEPTH):
                    _outer=caller_move if _level==0 else _w25.chain[:,_level-1]
                    device_public.move(_device_public,work,side,_w25.chain[:,_level],
                        _w25_reached & (_w25.depth>_level) & (_w25.chain[:,_level]!=caller_move),pp_use=False,
                        count_turn=False,caller_move=_outer,reveals=_level==0,original=_level==0,
                        pressure_table=table.pressure)
            placeholders += jnp.where(_w25_reached,_w25.depth,0)
            _w25_random=_w25.depth>0
            _line_caller=jnp.where(_w25_random,_w25.immediate,caller_move)
            acts=jnp.where(_w25_locked,acts,_w25.acts)
            move=_w25.move
            _w14_executed=jnp.where(_w25_reached,move,_w14_executed)
            _called_line=_w25_reached & (move!=caller_move)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03): Rollout / Ice Ball onModifyMove in useMoveInner's ModifyMove (data/mods/gen3/scripts.ts:
            # 163; data/moves.ts:15396-15400, :9270-9274), after BeforeMove and PP, before TryMove and accuracy, for the
            # EXECUTED move (a Sleep Talk or W25 caller included): with no volatile of its own id, a user that is not asleep
            # and has a target adds it (duration 1, hitCount 0), so a miss still leaves it to end at this turn's residual.
            work=_lock_put(work,side,locks.modify_move(table.locked_moves,move,active_lock(work,side),acts=acts,
                asleep=_active(work.status,work,side)==m.SLP,has_target=_active(work.hp,work,foe)>0))
        # Gen 3 batch W16 (M09d.R1, X3): the EXECUTED move reaches runMove's AfterMove (sim/battle-actions.ts:365-369; the
        # called move is this.battle.activeMove, data/mods/gen3/scripts.ts:161). `acts` here is past BeforeMove, the PP
        # check and the Sleep Talk / W25 caller dispatch: a Spit Up called by a successful caller is executed (its layers go
        # even after a miss, Protect, a Ghost immunity or its own Try failure), while a failed caller is not (acts is False).
        _w16_executed=acts
        # Gen 3 batch W26 (P7a): the lanes whose (possibly called) move reaches its own useMove, captured here, after Sleep
        # Talk / W25 caller selection and before the later Try-stage failures (Focus Punch, Counter, Damp, a Solar Beam
        # charge), which all follow useMove's lastMoveUsed write. `_w25_reached` keeps a failing caller's own useMove.
        _w26_used=_w25_reached
        explodes=jnp.zeros_like(acts)
        if table.reflect_steal is not None:
            # Gen 3 batch W27 (WIRE-RULINGS M15.R1, R3; X1.1; X7 5.1; X13). SNATCH PREPAREHIT: X7 POSITION 5.1.
            # Snatch's onAnyPrepareHit (data/mods/gen4/moves.ts:1238-1256) runs when the executed move (`move`, a Sleep
            # Talk call included) reaches runEvent('PrepareHit') (data/mods/gen3/scripts.ts:292-293): after useMoveInner's
            # PP and Pressure (above) and TryMove (Damp's onAnyTryMove), and BEFORE the original move's Try gates
            # (X7 5.2 below). When the opposing active holds SNATCH (bit 23) and the move has flags.snatch, the holder
            # removes its volatile, pays 1 extra PP on its Snatch slot if the ORIGINAL user has Pressure, and runs `move`
            # as a fresh useMove on itself (no PP, no BeforeMove, no action count); the original move does nothing further.
            _w27_steal=interception.steal(table.reflect_steal,move,_active(work.volatile,work,foe),
                reaches_prepare_hit=acts,holder_alive=_active(work.hp,work,foe)>0)
            _w27_stolen=_w27_steal.stolen
            work=work._replace(volatile=_set_active(work.volatile,work,foe,_w27_steal.holder_volatile))
            if table.pressure is not None:
                work=work._replace(pp=_set_active(work.pp,work,foe,interception.steal_pressure_pp(table.reflect_steal,
                    _active(work.moves,work,foe),_active(work.pp,work,foe),stolen=_w27_stolen,
                    user_pressure=table.pressure.pressure[_active(work.ability,work,side)])))
            side=jnp.where(_w27_stolen,foe,side)
            foe=1-side
            # No owning public receipt exists for the steal, the stolen move line or the snatcher's PP: UNKNOWN there.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w27_stolen)
        if table.focus_punch is not None:
            acts &= ~focusing.failed(work,side,move,table.focus_punch)
        if table.damage_moves is not None:
            # Counter/Mirror Coat onTry (gen3 moves.ts): no volatile or no qualifying hit -> silent
            # failure after PP, before accuracy. beforeTurnCallback adds the volatile only for the
            # move queued at the start of the turn, so a Sleep Talk or same-turn Encore call fails.
            _counter_kind=table.damage_moves.counter_kind[move]
            acts &= ~((_counter_kind>0) & ((_taken_kind[rows,side]!=_counter_kind) | (moves[rows,side]!=move)))
        # ---- X7 POSITION 5.2, THE ORIGINAL MOVE'S TRY GATES (WIRE-RULINGS M09d.R2, M15.R1, X1.1) ----
        # Gen 3 batch W27 marker: every move-specific onTry gate sits HERE, after the Snatch PrepareHit above, with `side`
        # already the EFFECTIVE user. W16's Spit Up / Swallow / Stockpile gates (M09d.R1-R2) read `_w16_user = side` below
        # (a stolen Swallow checks the snatcher's layers; a stolen Stockpile the snatcher's cap). Focus Punch's lost focus
        # and Counter / Mirror Coat (just above) are already here; Rest's and Endeavor's onTry stay in their effect /
        # accuracy code, which also runs after this point.
        if table.gated_moves is not None:
            # Gen 3 batch W12 (X7 position 5.2): the onTry gates of the EXECUTED move (after Sleep Talk's dispatch, X3), after
            # PP and before the accuracy roll, Protect and immunity (data/mods/gen3/scripts.ts:302-304: a false Try ends the
            # move silently). Snore fails unless its user is asleep now (data/moves.ts:17166-17168; after its own sleep
            # check). Fake Out fails when activeMoveActions > 1 (data/moves.ts:5102-5107), the count after this runMove's
            # increment above; a Fake Out called by Sleep Talk reads the caller's count (one runMove).
            _w12_try_fails=acts & gated.try_fails(table.gated_moves,move,user_status=_active(work.status,work,side),
                move_actions=work.active_move_actions[rows,side])
            acts &= ~_w12_try_fails
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w12_try_fails)
        effective_weather=work.weather
        if table.weather is not None:
            effective_weather=climate.effective(table.weather,work.weather,
                work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])
        if table.solar_beam is not None:
            work,starts=charging.try_move(work,side,move,table.solar_beam,effective_weather,eligible=acts)
            acts &= ~starts
        if table.two_turn is not None:
            # Gen 3 batch W07 (M04.R2): each member's onTryMove at the Solar Beam site, after PP and the Sleep Talk / Counter /
            # Damp gates (data/moves.ts:5912-5922 Fly, :3600-3610 Dig, :3765-3779 Dive, :1718-1728 Bounce, :16639-16650 Skull
            # Bash, :14795-14805 Razor Wind, :16665-16675 Sky Attack). removeVolatile(move.id) succeeds on the release turn
            # (both shared leaves clear, the move proceeds, no PP: charge_locked above); otherwise -prepare, twoturnmove
            # (charge_move = move, charge_counter = CHARGE_DURATION 2) and the move ends (no accuracy, no hit, no secondary).
            # Solar Beam is not a two_turn row, so the two sites are disjoint. Skull Bash's this.boost({def: 1})
            # (:16644) runs on the charge turn before twoturnmove, capped at +6. The move-specific release is this
            # try_move; the two-turn LOCK is the request / PP lock of the same leaves (state.usable_moves).
            _w07_try=two_turn_rules.try_move(table.two_turn,_active(work.charge_move,work,side),
                _active(work.charge_counter,work,side),move,eligible=acts)
            _w07_boosts=_active(work.boosts,work,side)
            _w07_skull=two_turn_rules.skull_bash_boost(table.two_turn,move,_w07_boosts[:,two_turn_rules.DEF_INDEX],
                starts=_w07_try.starts)
            work=work._replace(charge_move=_set_active(work.charge_move,work,side,_w07_try.charge_move),
                charge_counter=_set_active(work.charge_counter,work,side,_w07_try.charge_counter),
                boosts=_set_active(work.boosts,work,side,_w07_boosts.at[:,two_turn_rules.DEF_INDEX].set(_w07_skull.stage)))
            if _device_public is not None:device_public.observe(_device_public,work,_w07_skull.attempted)
            # -prepare (and Skull Bash's -boost) and the locked release have no owned public event: fail closed.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w07_try.starts | _w07_try.release)
            acts &= ~_w07_try.starts
        if table.self_destruct is not None:
            blocked=exploding.blocked(table.self_destruct,move,
                work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])
            if _device_public is not None:
                for _device_side in range(2):
                    device_public.reveal_ability(_device_public,work,_device_side,
                        acts & blocked & table.self_destruct.damp[_active(work.ability,work,_device_side)] & (_active(work.hp,work,_device_side)>0))
            acts &= ~blocked
            explodes=acts & table.self_destruct.move[move]
        # Gen 3 batch W27: the declaration bookkeeping below is the ORIGINAL actor's (_w27_actor, identical to `side` on
        # every lane that was not stolen above): its called-move line, Sleep Talk capture, public declaration and Protect
        # count belong to its own runMove, not to the snatcher.
        if _device_public is not None:
            device_public.move(_device_public,work,_w27_actor,move,_called_line,pp_use=False,count_turn=False,caller_move=_line_caller,
                reveals=~_w25_random,pressure_table=table.pressure)
        if _lifecycle_trace:
            from . import engine_self_move_callbacks as self_move_callbacks
            _self_move_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None
            _sleep_failure=self_move_callbacks.awake_failure(_public_trace,work,_w27_actor,caller_move,_self_move_context,eligible=caller_acts,acts=acts)
        if _lifecycle_trace:
            _public_trace,_sleep_talk_capture=sleep_talk_callbacks.finish(_public_trace,_sleep_talk_pending,work,before,move,
                usable if table.sleep_talk is not None else jnp.zeros_like(acts),sleep_talk_draws[rows,_w27_actor],acts=acts,caller_acts=caller_acts,
                pressure=table.pressure)
            _sleep_talk_supported=sleep_talk_callbacks.captured_matches(_public_trace,_sleep_talk_capture)
        if _public_trace is not None:
            # A genuine ordinary declaration is known here, after the actual
            # suppression/preparation gates and before any main-hit callback.
            _public_trace = public_callbacks.move(_public_trace,_w27_actor,work.active[rows,_w27_actor],
                work.active[rows,1-_w27_actor],caller_move,eligible=caller_acts & ~(_sleep_talk_supported if _lifecycle_trace else jnp.zeros_like(acts)),
                unsupported=charge_locked | ((sleep_usable | ~acts) & ~(_sleep_failure if _lifecycle_trace else jnp.zeros_like(acts))))
        # Gen 3 batch W06 (M03.R4; X7 scope): an opposing-source Bide release enters tryMoveHit from inside BeforeMove, so
        # it skipped PP, moveUsed, the move line, the caller's ModifyMove and TryMove / Try gates above (caller_acts stays
        # False: no AfterMove, White Herb or Choice lock follows). From here it runs the ordinary hit pipeline as the Bide
        # move against the current foe active: accuracy 100 with the ordinary stages and items on draws[s][6], Protect,
        # Wonder Guard, the Normal-type immunity, Substitute, then 2 x totalDamage of fixed damage (no crit, no roll).
        if table.locked_moves is not None:
            move=jnp.where(_w06_release,_w06_bide_move,move)
            acts=acts | _w06_release
        if _lifecycle_trace:
            from . import engine_protect_callbacks as protect_callbacks
            _protect_pending=None;_protect_block_capture=None;_protect_block_mask=jnp.zeros_like(acts)
            if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.protect is not None:
                _protect_count=jnp.where(state.pending_residual,saved_stall[rows,_w27_actor],_active(old_stall,work,_w27_actor))
                _public_trace,_protect_pending=protect_callbacks.begin(_public_trace,work,_w27_actor,move,_protect_count,chance[:,8],
                    jnp.full_like(acts,order==0),~state.pending_residual,~switches[rows,1-_w27_actor],
                    _direct_hit_context,table.effects,eligible=acts)
            _public_trace,_sleep_pending=self_move_callbacks.begin(_public_trace,work,_w27_actor,caller_move,_self_move_context,code=self_move_callbacks.SLEEP_FAIL,eligible=_sleep_failure)
            _public_trace,_sleep_capture=self_move_callbacks.finish(_public_trace,_sleep_pending,work)
            _public_trace=kernel_risks.selected_on_tape(_public_trace,jnp.where(_sleep_failure,caller_move,move),
                eligible=caller_acts,active=live,captured_focus=_focus_capture,state=work,side=_w27_actor,caller_move=caller_move)
        # Gen 3 batch W21 (WIRE-RULINGS I4.R2, X18): King's Rock is appended at ModifyMove from the user's item then, once per
        # move: an item lost or gained later in the move changes nothing. Shell Bell reads the item after the move instead.
        _w21_rock_item=_active(work.item,work,side)
        _w21_row=held_extra_draws[rows,side]
        attack_stats = _active(work.stats, work, side)
        defense_stats = _active(work.stats, work, foe)
        attack_boosts = _active(work.boosts, work, side)
        defense_boosts = _active(work.boosts, work, foe)
        physical = table.physical[move]
        power,typ = table.power[move],table.type[move]
        if table.solar_beam is not None:
            power=charging.base_power(table.solar_beam,move,power,effective_weather)
        if table.variable_moves is not None:
            power,typ,physical = variable.resolve(table.variable_moves,move,power,typ,physical,
                _active(work.hidden_power_type,work,side),_active(work.hidden_power_power,work,side),
                _active(work.happiness,work,side),_active(work.hp,work,side),_active(work.max_hp,work,side))
            # Fidelity WH (C-lite): Facade's onBasePower (variable_moves.facade_power): 140 under par/brn/psn/tox. A burned
            # user still halves its physical damage without Guts (gen3_damage). The lifecycle observers read the move's
            # static power, so that path refuses a doubled Facade.
            _facade_power=power
            power=variable.facade_power(table.variable_moves,move,power,_active(work.status,work,side))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_facade_power))
        if table.formula_moves is not None:
            # Gen 3 batch W03: Eruption / Water Spout basePowerCallback, basePower * the user's CURRENT hp / maxhp at
            # execution (data/moves.ts:4898-4902, :20672-20676), floored with a minimum of 1 by clampIntRange
            # (sim/battle-actions.ts:1676-1679) BEFORE the BasePower event (:1708; combat.base_power below). Ordinary crit and
            # damage rolls follow. The lifecycle observers read the static power: a scaled power is UNKNOWN there (as Facade).
            _static_power=power
            power=formula_rules.power(table.formula_moves,move,power,_active(work.hp,work,side),_active(work.max_hp,work,side))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_static_power))
        if table.stockpile is not None:
            # Gen 3 batch W16 (M09d): Spit Up's basePowerCallback, layers * 100 (data/moves.ts:17673-17676), read from the
            # EXECUTING user's layers before the BasePower event (traits.base_power below, W14's single rounding chain,
            # untouched here). At zero layers the power stays 0 and the Try gate below fails the move. The lifecycle
            # observers read the static power (0): an acting Spit Up is UNKNOWN there (fail closed, as Facade).
            power=stockpiling.spit_up_power(table.stockpile,move,power,_active(work.stockpile_layers,work,side))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & table.stockpile.spit_up[move])
        _w15=None
        _w15_no_hit=jnp.zeros_like(acts)
        if table.random_power is not None:
            # Gen 3 batch W15 (M11c.R1, X10, X4): Magnitude's onModifyMove i = random(100) (data/moves.ts:10907-10931) and
            # Present's rand = random(10) (:13933-13945) run in useMoveInner's ModifyMove (data/mods/gen3/scripts.ts:163; X7
            # 4.1), before the move line (:188), TryMove (:212) and the accuracy roll: a miss, Protect or an immunity still
            # takes the draw. It is the EXECUTING user's own column of the one W03b stream (random_power_draws, already the
            # saved copy on a resumed turn); `move` is the executed move (a Sleep Talk call included). Called qualified (X4)
            # before every power-dependent step (the BasePower chain traits.base_power(table.combat, ...) and gen3_damage
            # below), as random_power.py:154-158 says.
            # The lifecycle observers read the static power: an acting Magnitude / Present is UNKNOWN there (fail closed).
            _w15=random_power.resolve_power(table.random_power,move,power,random_power_draws[rows,side])
            power=_w15.power
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                acts & (table.random_power.magnitude[move] | table.random_power.present[move]))
        if table.gated_moves is not None:
            # Gen 3 batch W12, before every type- or power-dependent factor below (items, STAB, effectiveness and immunity,
            # weather damage, Flash Fire, combat.base_power's BasePower chain, Wonder Guard):
            # - Weather Ball's Gen 3 onModifyMove (data/mods/gen3/moves.ts:664-686, useMoveInner's ModifyMove at
            #   data/mods/gen3/scripts.ts:163-170): Fire / Water / Rock / Ice with the Gen 3 type category, x2 in any
            #   EFFECTIVE weather (`effective_weather`: none under a living Cloud Nine / Air Lock). From here on `typ` and
            #   `physical` are the move's effective type and category: every later reader in this action (the BasePower
            #   chain included) reads them. The frz thaw stays catalog-typed (absorption.fire_thaws, gen3 conditions.ts:47).
            # - Smelling Salts / Revenge basePowerCallback (data/moves.ts:17021-17027, :15062-15071; getDamage
            #   sim/battle-actions.ts:1675-1677, before BasePower :1708): x2 on a paralysed target; x2 when the target's move
            #   took HP from this user earlier this turn (the step-local last-hit record `_w12_damaged`).
            _gated_power=power
            power,typ,physical=gated.weather_ball(table.gated_moves,move,power,typ,physical,effective_weather)
            power=gated.power(table.gated_moves,move,power,target_status=_active(work.status,work,foe),
                damaged_by_target=_w12_damaged[rows,side])
            if _lifecycle_trace:
                _public_trace=status_callbacks.unknown(_public_trace,acts & ((power!=_gated_power)
                    | table.gated_moves.weather_ball[move] | table.gated_moves.dream_eater[move]
                    | table.gated_moves.smelling_salts[move] | table.gated_moves.fake_out[move]))
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R3): Rollout / Ice Ball basePowerCallback, basePower * 2^hitCount (contactType volatile's
            # hitCount, x2 more after Defense Curl), read BEFORE the BasePower chain below; the volatile is not advanced
            # here (the damage step below advances it only on a landed hit). The observers read static power: UNKNOWN.
            _w06_static_power=power
            power,_=locks.rollout_base_power(table.locked_moves,move,active_lock(work,side),power=power,
                asleep=_active(work.status,work,side)==m.SLP,defense_curl=locks.defense_curl_active(_active(work.volatile,work,side)),
                eligible=jnp.ones_like(acts))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (power!=_w06_static_power))
        # Gen 3 batch W17 (M11d). Low Kick's power reads the target's weight (a Transform's donor weight included) and Fury
        # Cutter's reads the user's multiplier before this use (data/moves.ts:10453-10471, :6315-6322). Beat Up's
        # onModifyMove (data/mods/gen3/moves.ts:31-56) freezes the hitters here, once, in current party order, and makes the
        # move Special and '???': no STAB, type effectiveness, Wonder Guard, absorption or type item applies.
        _w17=table.special_damage
        _beat_up=jnp.zeros_like(acts);_beat_up_count=jnp.zeros_like(move)
        if _w17 is not None:
            if table.multihit is None or table.damage_moves is None:
                raise ValueError('W17: MoveTable.special_damage requires multihit and damage_moves (Beat Up hit loop)')
            power=special_damage.resolve_power(_w17,move,power,
                target_weight=special_damage.target_weight_hg(_w17,_active(work.species,work,foe),
                    work.transformed[rows,foe],work.transform_species[rows,foe]),
                fury_cutter_multiplier=_active(work.fury_cutter_mult,work,side))
            _beat_up=_w17.beat_up[move]
            _party=party_order.members(work,side)
            _hitters=special_damage.beat_up_hitters(jnp.where(_party.present,_party.index,-1),
                work.hp[rows,side],work.status[rows,side])
            _beat_up_count=jnp.where(_beat_up,_hitters.count,0)
            _beat_up_attack,_beat_up_defense=special_damage.beat_up_stats(_w17,work.species[rows,side],_hitters,
                _active(work.species,work,foe))
            typ=jnp.where(_beat_up,0,typ)
            physical=physical & ~_beat_up
            # No owning public-tape event covers these moves' resolved power, hits or crash: UNKNOWN there (fail closed).
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (_beat_up
                | _w17.low_kick[move] | _w17.fury_cutter[move] | _w17.crash[move]))
        # Struggle's ??? (gen4 struggle onModifyMove) is resolved before the stat events: no type item matches it.
        is_struggle = move == table.struggle
        typ = jnp.where(is_struggle, 0, typ)
        # Gen 3 batch W26 (M13.R5, P7a) x W27 (M15.R4): the deepest use reached. `move` is the called move for a caller
        # and `typ` its type after every ModifyMove (Hidden Power via variable.resolve, Weather Ball via gated.weather_ball,
        # Beat Up '???' via W17, Struggle '???' above — Conversion 2 reads Struggle as Normal via copy_moves.conversion2).
        # On a Snatch-stolen lane both the original user (_w27_actor) and the snatcher (`side`) ran useMoveInner (scripts.ts:145).
        work=work._replace(last_used_move=_set_active(work.last_used_move,work,_w27_actor,
                jnp.where(_w26_used,move,_active(work.last_used_move,work,_w27_actor))),
            last_used_type=_set_active(work.last_used_type,work,_w27_actor,
                jnp.where(_w26_used,typ.astype(jnp.int8),_active(work.last_used_type,work,_w27_actor))))
        work=work._replace(last_used_move=_set_active(work.last_used_move,work,side,
                jnp.where(_w27_stolen,move,_active(work.last_used_move,work,side))),
            last_used_type=_set_active(work.last_used_type,work,side,
                jnp.where(_w27_stolen,typ.astype(jnp.int8),_active(work.last_used_type,work,side))))
        attack_num,attack_den = (1,1)
        if table.items is not None:
            # Damage modifiers: Silk Scarf's Atk factor reads the resolved type (items.attack_modifier).
            attack_num,attack_den = held.attack_modifier(table.items,
                _active(work.item,work,side),_active(work.species,work,side),physical,move_type=typ)
        defense_num,defense_den = (1,1)
        if table.items is not None:
            # Gen 3 batch W22 (I6): the target's CURRENT item (X18) with the target side's own pokemon.transformed
            # (items.defense_modifier: Metal Powder needs an untransformed Ditto).
            defense_num,defense_den = held.defense_modifier(table.items,
                _active(work.item,work,foe),_active(work.species,work,foe),physical,
                transformed=work.transformed[rows,foe])
        if table.combat is not None:
            hustle = table.combat.hustle[_active(work.ability,work,side)]
            # Damage modifiers: the ability and item chain in Q12; Gen 3's Plus/Minus read the foe active (combat.attack_modifier).
            attack_num,attack_den = traits.attack_modifier(table.combat,_active(work.ability,work,side),
                _active(work.status,work,side),physical,item_num=attack_num,item_den=attack_den,
                foe_ability=_active(work.ability,work,foe),foe_hp=_active(work.hp,work,foe))
            # Damage modifiers: the target's Marvel Scale (combat.defense_modifier), chained after its item's Def/SpD factor.
            defense_num,defense_den = traits.defense_modifier(table.combat,_active(work.ability,work,foe),
                _active(work.status,work,foe),physical,item_num=defense_num,item_den=defense_den)
        own_types = _active(work.types, work, side)

        def _type_gate(target):
            """The target's natural type immunity (Foresight-resolved via W11 markers), Levitate, Dream Eater (W12) and
            Wonder Guard for the resolved move type `typ`: one function, used for the original move here and (Gen 3 batch
            W27) for Magic Coat's bounced copy against its new target. Reads the CURRENT `work` at the call.
            Returns (target types, effectiveness num, den, immune, wonder, w11_negated)."""
            target_types = _active(work.types, work, target)
            gate_num = table.type_num[typ, target_types[:, 0]] * table.type_num[typ, target_types[:, 1]]
            gate_den = table.type_den[typ, target_types[:, 0]] * table.type_den[typ, target_types[:, 1]]
            gate_w11_negated, gate_kick_num, gate_kick_immune = jnp.zeros_like(acts), gate_num, jnp.zeros_like(acts)
            if table.markers is not None:
                # Gen 3 batch W11 (WIRE-RULINGS M09a.R4, X2): foresight's onNegateImmunity (data/moves.ts:6117-6119, read by
                # sim/pokemon.ts:2272-2275) removes a Ghost holder's immunity to Normal and Fighting; the Ghost pairing then
                # counts as neutral (markers.effectiveness: the same products as above everywhere else). This is the ONE
                # resolved effectiveness: `immune`, Wonder Guard, Counter, the damage and every observer below read it.
                _w11_num, _w11_den = marker_rules.effectiveness(table.markers, table.type_num, table.type_den, typ, target_types,
                    _active(work.volatile, work, target))
                gate_w11_negated = (gate_num == 0) & (_w11_num != 0)
                gate_num, gate_den = _w11_num, _w11_den
            if _w17 is not None:
                # Gen 3 batch W17 (M11d.R5): High Jump Kick and Jump Kick read target.runImmunity('Fighting') after Foresight's
                # NegateImmunity (sim/pokemon.ts:2272-2275). With table.markers present, num is already Foresight-resolved; when
                # markers is None (hand-built fixture), resolved_fighting_immunity applies the same rule for the two kicks.
                gate_kick_immune = special_damage.resolved_fighting_immunity(gate_num == 0,
                    (_active(work.volatile, work, target) & jnp.uint32(_W05_FORESIGHT)) != 0)
                gate_kick_num = (jnp.maximum(1, table.type_num[typ, target_types[:, 0]]) * jnp.maximum(1, table.type_num[typ, target_types[:, 1]]))
                gate_num = jnp.where(_w17.crash[move] & (gate_num == 0) & ~gate_kick_immune, gate_kick_num, gate_num)
            gate_immune = gate_num == 0
            if table.entry is not None:
                gate_immune |= (typ == table.entry.ground_type) & table.entry.levitate[_active(work.ability, work, target)]
            # Fidelity tier D: Wonder Guard (combat.wonder_guard_blocks) returns null from TryHit for a typed, non-Status hit
            # that is not super-effective. Every effect gated on an immune hit (damage, fixed damage and Counter, the
            # secondaries, contact, Knock Off, drain, recoil, self effects, the second hit) then does nothing, as for a type
            # immunity; Protect's TryHit runs first and a missed move never reaches it (the reveal below).
            if table.gated_moves is not None:
                # Gen 3 batch W12 (M11b.R1): Dream Eater's onTryImmunity (data/mods/gen4/moves.ts:375-380) is false unless the
                # target sleeps with no Substitute; a false TryImmunity is a natural immunity (data/mods/gen3/scripts.ts:333-340:
                # naturalImmunity, which still rolls accuracy :386 and lets TryHit (Protect, Wonder Guard) act first, then prints
                # -immune :398-404). Folded into `immune` exactly like a type immunity, so damage, drain, Counter's record,
                # secondaries and contact skip it and the existing miss / Protect / Wonder Guard order is unchanged.
                gate_immune |= gated.dream_eater_immune(table.gated_moves, move, _active(work.status, work, target),
                    _active(work.substitute_hp, work, target))
            gate_wonder = jnp.zeros_like(gate_immune)
            if table.combat is not None:
                gate_wonder = traits.wonder_guard_blocks(table.combat, _active(work.ability, work, target), move, typ, gate_num, gate_den)
                gate_immune |= gate_wonder
            return target_types, gate_num, gate_den, gate_immune, gate_wonder, gate_w11_negated, gate_kick_num, gate_kick_immune

        foe_types, num, den, immune, _wonder, _w11_negated, _kick_num, _kick_immune = _type_gate(foe)
        if table.combat is not None and _lifecycle_trace:
            _public_trace=status_callbacks.unknown(_public_trace,acts & _wonder & ~(num==0))
        weather_num,weather_den = (1,1)
        accuracy,always_hit = table.accuracy[move],table.always_hit[move]
        if table.weather is not None:
            active_abilities = work.ability[rows[:,None],sides,work.active]
            active_hp = work.hp[rows[:,None],sides,work.active]
            effective_weather = climate.effective(table.weather,work.weather,active_abilities,active_hp)
            weather_num,weather_den = climate.damage_modifier(table.weather,effective_weather,typ)
            accuracy,always_hit = climate.thunder_accuracy(table.weather,effective_weather,move,accuracy,always_hit)
        phase1_num,phase1_den = (1,1)
        if table.absorption is not None:
            phase1_num,phase1_den = absorb.damage_phase1(table.absorption,typ,_active(work.volatile,work,side))
        _w07_final_num,_w07_final_den=(1,1)
        if table.two_turn is not None:
            # Gen 3 batch W07 (M04.R4): Bounce's onSourceBasePower chainModify(2) for Gust / Twister (data/moves.ts:1737-1741),
            # a BasePower change applied before the step's other BasePower handlers (two_turn.base_power's contract); and
            # the Fly / Dig / Dive onSourceModifyDamage x2 (data/moves.ts:5931-5935, :3622-3626, :3791-3794) as the one X9
            # final-stage pair mechanics.gen3_damage(final_num=, final_den=) (two_turn.damage_modifier). W11's Minimize
            # factor MULTIPLIES into _w07_final_num / _w07_final_den here (its join point); no second final scaling.
            # W15's Magnitude power is already resolved above, so Dig's x2 applies to the drawn power's damage. The step's
            # later hits (Bonemerang's second hit, W05's hits 2+) read the same power and the same pair.
            _w07_target_charge=_active(work.charge_move,work,foe)
            _w07_power=power
            power=two_turn_rules.base_power(table.two_turn,_w07_target_charge,move,power)
            _w07_final_num,_w07_final_den=two_turn_rules.damage_modifier(table.two_turn,_w07_target_charge,move)
            # The lifecycle observers read the static power and no final factor: fail closed on a changed hit.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                acts & ((power!=_w07_power) | (_w07_final_num!=_w07_final_den)))
        if table.markers is not None:
            # X9 combines both ModifyDamage factors before the one final rounding and damage roll.
            _minimize_num,_minimize_den,_w11_modified=minimize_final_pair(table.markers,move,_active(work.volatile,work,foe))
            _w07_final_num=_w07_final_num*_minimize_num
            _w07_final_den=_w07_final_den*_minimize_den
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w11_modified)
        # Gen 3 batch W05: the base power before the BasePower chain, which each later hit of a multi-hit move re-enters
        # (multihit.hit_power, then combat.base_power with the user's HP at that hit).
        _w05_power0=power
        _w14_marker_q=None
        if table.power_markers is not None:
            # Gen 3 batch W14 (M09c.R3): Charge (the attacker's onBasePower, priority 9, x2 on an Electric move) and Mud
            # Sport / Water Sport (onAnyBasePower, priority 3, x0.5 on Electric / Fire, from EVERY living active: the
            # attacker and the foe when its HP > 0) are handlers of the same BasePower event as the pinch abilities and
            # Thick Fat below. runEvent chains them in Q12 and applies ONE modify (sim/battle.ts:946-950, 2354-2376;
            # sim/battle-actions.ts:1708), so their factor is passed into combat.base_power's chain, never applied by
            # power_markers.apply_base_power on top of it. `typ` is the resolved type (Hidden Power's own; Struggle's 0
            # matches nothing). The lifecycle observers read the static power: a lane where any of the three can apply
            # is UNKNOWN there (fail closed). Each later hit of a multi-hit move takes the same factor (the W05 loop): the
            # bits, the type and both living actives cannot change while the loop runs.
            _w14_marker_q=power_markers.base_power_q(table.power_markers,typ,
                attacker_volatile=_active(work.volatile,work,side),foe_volatile=_active(work.volatile,work,foe),
                foe_hp=_active(work.hp,work,foe))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts
                & (((_active(work.volatile,work,side)|_active(work.volatile,work,foe))
                    & jnp.uint32(power_markers.CHARGE|power_markers.MUD_SPORT|power_markers.WATER_SPORT))!=0))
        if table.combat is not None:
            # Fidelity tier D: the attacker's pinch ability joins Thick Fat's BasePower chain (combat.base_power).
            # Gen 3 batch W14: and the M09c factor heads the same chain (marker_q), rounded once.
            power = traits.base_power(table.combat,_active(work.ability,work,foe),typ,power,
                attacker_ability=_active(work.ability,work,side),hp=_active(work.hp,work,side),max_hp=_active(work.max_hp,work,side),
                marker_q=_w14_marker_q)
            if _lifecycle_trace:
                _public_trace=status_callbacks.unknown(_public_trace,acts & traits.pinch_boost(table.combat,
                    _active(work.ability,work,side),typ,_active(work.hp,work,side),_active(work.max_hp,work,side)))
        elif _w14_marker_q is not None:
            # No other BasePower handler exists without the combat table: the stand-alone single modify.
            power=power_markers.apply_base_power(power,_w14_marker_q)
        critical = chance[:,4] == 0
        if table.critical is not None:
            # Gen 3 batch W18 (conditions 2, 3): the full ModifyCritRatio of the attacker's current item, current
            # (transformed) species and Focus Energy; hit 1 reads draws[s][4] at ratios 1, 2, 3, 5 and crit_third[s][0]
            # at ratio 4. The roll is consumed even when armor then vetoes it.
            critical = crits.is_critical(table.critical,move,_active(work.ability,work,foe),chance[:,4],
                third=crit_third_draws[rows,side,0],**_crit_holder(work,side))
        if table.ohko is not None:
            # Gen 3 batch W02: an OHKO move's getDamage returns the target's HP before the crit roll
            # (sim/battle-actions.ts:1664), so it never crits (ohko.critical; the flag feeds the public damage reveals).
            critical=ohko_rules.critical(table.ohko,move,critical)
        if table.formula_moves is not None:
            # Gen 3 batch W03: Endeavor and Super Fang return from getDamage's damageCallback (sim/battle-actions.ts:1665)
            # before the crit roll (:1682-1701), so neither crits. The predicate names these two rows EXPLICITLY: the
            # module's fixed_damage / critical / damage also cover Psywave, which this batch neither admits nor dispatches.
            _w03_fixed=table.formula_moves.endeavor[move] | table.formula_moves.half_hp[move]
            critical=critical & ~_w03_fixed
            # Gen 3 batch W03b: Psywave's damageCallback also returns before the crit roll, so it never crits.
            _w03b_psywave=table.formula_moves.psywave[move]
            critical=critical & ~_w03b_psywave
        if _w15 is not None:
            # Gen 3 batch W15 (M11c.R3): Present's heal branch (basePower 0) returns from getDamage before the crit roll
            # (sim/battle-actions.ts:1678 vs :1682-1701): no critical hit (random_power.critical).
            critical=random_power.critical(_w15.heal,critical)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R4): Bide's release moveData carries `damage`, so getDamage returns it before the crit
            # roll (sim/battle-actions.ts:1664-1670): no critical hit.
            critical=critical & ~_w06_release
        # Gen 3 batch W17: a Beat Up without a hitter returns from getDamage before the crit roll.
        critical=critical & ~(_beat_up & (_beat_up_count==0))
        _w04_screen=False
        if table.side_conditions is not None:
            # Gen 3 batch W04: Reflect (Physical) / Light Screen (Special) on the defender's side halve the hit in Gen 3's
            # ModifyDamagePhase1 (data/mods/gen4/moves.ts:1131-1139, :750-758), skipped on a crit inside gen3_damage.
            # Brick Break's rows are cleared (side_rules.damage_screen): its onTryHit removes them before it deals damage.
            _w04_screen=side_rules.damage_screen(table.side_conditions,side_rules.from_state(work),move,foe,physical)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w04_screen)
        damage = m.gen3_damage(level=_active(work.level, work, side), power=power,
            attack=jnp.where(physical, attack_stats[:, 1], attack_stats[:, 3]),
            defense=jnp.where(physical, defense_stats[:, 2], defense_stats[:, 4]),
            attack_stage=jnp.where(physical, attack_boosts[:, 0], attack_boosts[:, 2]),
            defense_stage=jnp.where(physical, defense_boosts[:, 1], defense_boosts[:, 3]),
            physical=physical, critical=critical,halve_defense=explodes & physical,hustle=hustle,
            attack_num=attack_num,attack_den=attack_den,
            defense_num=defense_num,defense_den=defense_den,
            weather_num=weather_num,weather_den=weather_den,
            phase1_num=phase1_num,phase1_den=phase1_den,
            stab=jnp.any(own_types == typ[:, None], axis=1) & (typ != 0),
            typeless=typ == 0,
            burned=_active(work.status, work, side) == m.BRN,
            guts=guts,
            final_num=_w07_final_num,final_den=_w07_final_den,
            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + chance[:, 5], screen=_w04_screen)
        if table.future_attack is not None:
            # Gen 3 batch W08 (M07): Future Sight / Doom Desire's onTry (data/mods/gen4/moves.ts:558-587,
            # data/mods/gen3/moves.ts:220-249) runs in tryMoveHit's Try event (data/mods/gen3/scripts.ts:302), BEFORE
            # Invulnerability, type immunity, the accuracy roll and TryHit (Protect, Wonder Guard), and returns null: no
            # hit this turn. It fails if the TARGET's slot already holds futuremove (gen4/moves.ts:559
            # `target.side.addSlotCondition(target, 'futuremove')`), leaving that condition untouched; else it stores the
            # getDamage(source, target, {basePower 80/120, Special/Physical, willCrit false, type '???'}) computed NOW
            # with the user's ordinary damage-roll column (85 + draws[s][5]) and no crit. The setter writes the foe
            # (target) side's slot leaves; the source is the user's party index.
            _w08_table=table.future_attack
            _w08_physical=_w08_table.physical[move]
            _w08_future=acts & _w08_table.future[move]
            _w08_typeless=jnp.zeros_like(typ)
            _w08_attack_num,_w08_attack_den=(1,1)
            _w08_defense_num,_w08_defense_den=(1,1)
            if table.items is not None:
                # The stored category and move type 0 ('???'): no type item applies, the stat items do.
                _w08_attack_num,_w08_attack_den=held.attack_modifier(table.items,
                    _active(work.item,work,side),_active(work.species,work,side),_w08_physical,move_type=_w08_typeless)
                _w08_defense_num,_w08_defense_den=held.defense_modifier(table.items,
                    _active(work.item,work,foe),_active(work.species,work,foe),_w08_physical,
                    transformed=work.transformed[rows,foe])
            if table.combat is not None:
                _w08_attack_num,_w08_attack_den=traits.attack_modifier(table.combat,_active(work.ability,work,side),
                    _active(work.status,work,side),_w08_physical,item_num=_w08_attack_num,item_den=_w08_attack_den,
                    foe_ability=_active(work.ability,work,foe),foe_hp=_active(work.hp,work,foe))
                _w08_defense_num,_w08_defense_den=traits.defense_modifier(table.combat,_active(work.ability,work,foe),
                    _active(work.status,work,foe),_w08_physical,item_num=_w08_defense_num,item_den=_w08_defense_den)
            _w08_screen=False
            if table.side_conditions is not None:
                # ModifyDamagePhase1 (data/mods/gen3/scripts.ts:64): Reflect / Light Screen by the STORED category.
                _w08_screen=side_rules.damage_screen(table.side_conditions,side_rules.from_state(work),move,foe,_w08_physical)
            _w08_damage=delayed.use_damage(_w08_table,move,level=_active(work.level,work,side),
                attacker_stats=attack_stats,defender_stats=defense_stats,
                attacker_boosts=attack_boosts,defender_boosts=defense_boosts,
                burned=_active(work.status,work,side)==m.BRN,guts=guts,hustle=hustle,
                attack_num=_w08_attack_num,attack_den=_w08_attack_den,
                defense_num=_w08_defense_num,defense_den=_w08_defense_den,
                screen=_w08_screen,roll=85+chance[:,5])
            _w08_slot=delayed.start(_w08_table,move,_w08_damage,work.active[rows,side],
                counter=work.future_counter[rows,foe],stored_move=work.future_move[rows,foe],
                stored_damage=work.future_damage[rows,foe],stored_source=work.future_source[rows,foe],acts=acts)
            work=work._replace(future_counter=work.future_counter.at[rows,foe].set(_w08_slot.counter),
                future_move=work.future_move.at[rows,foe].set(_w08_slot.move),
                future_damage=work.future_damage.at[rows,foe].set(_w08_slot.damage),
                future_source=work.future_source.at[rows,foe].set(_w08_slot.source))
            # Started or failed, the move deals no hit this turn: neither reaches accuracy, Protect or the damage write.
            acts=acts & ~_w08_future
            # No lifecycle receipt owns -start|SOURCE|Future Sight or the silent -fail: fail closed.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w08_future)
        if _w17 is not None:
            # Gen 3 batch W17. Beat Up hit 1: the first hitter's species base Atk against the target's species base Def; the
            # stat events replace the whole stat, so stages, items and abilities do not apply. No hitter: no damage.
            damage=jnp.where(_beat_up,jnp.where(_beat_up_count>0,special_damage.beat_up_hit_damage(
                level=_active(work.level,work,side),attack=_beat_up_attack[:,0],defense=_beat_up_defense,
                critical=critical,roll=85+chance[:,5],phase1_num=phase1_num,phase1_den=phase1_den,screen=_w04_screen),0),damage)
            # The kicks' onMoveFail calls getDamage(source, target, move) itself (data/mods/gen3/moves.ts:357-382). A failed
            # kick rolled no hit damage, so it reads the same crit and damage draws; TryHit blocks (Wonder Guard) and the
            # accuracy result do not enter it.
            _crash_full=m.gen3_damage(level=_active(work.level,work,side),power=power,
                attack=attack_stats[:,1],defense=defense_stats[:,2],
                attack_stage=attack_boosts[:,0],defense_stage=defense_boosts[:,1],
                physical=True,critical=critical,hustle=hustle,
                attack_num=attack_num,attack_den=attack_den,defense_num=defense_num,defense_den=defense_den,
                weather_num=weather_num,weather_den=weather_den,phase1_num=phase1_num,phase1_den=phase1_den,
                stab=jnp.any(own_types==typ[:,None],axis=1) & (typ!=0),typeless=typ==0,
                burned=_active(work.status,work,side)==m.BRN,guts=guts,
                effectiveness_num=_kick_num,effectiveness_den=den,roll=85+chance[:,5],screen=_w04_screen)
        if table.damage_moves is not None:
            damage=special_hits.resolve_fixed(table.damage_moves,move,_active(work.level,work,side),
                damage,immune=immune)
        if table.damage_moves is not None:
            # damageCallback: twice the recorded damage, no crit or roll; type immunity still applies
            # (Ghost to Counter, Dark to Mirror Coat).
            damage=jnp.where(table.damage_moves.counter_kind[move]>0,
                jnp.where(immune,0,special_hits.counter_damage(_taken_amount[rows,side])),damage)
        if table.ohko is not None:
            # Gen 3 batch W02: Fissure, Guillotine, Horn Drill, Sheer Cold deal the target's current HP (Gen 3 getDamage,
            # sim/battle-actions.ts:1664), 0 on a type immunity, Levitate or Wonder Guard (`immune`, :1660-1662); no crit or
            # damage roll is read. The Substitute and Endure caps below apply unchanged (data/mods/gen4/moves.ts:1309-1340).
            damage=ohko_rules.damage(table.ohko,move,_active(work.hp,work,foe),damage,immune=immune)
        if table.formula_moves is not None:
            # Gen 3 batch W03: Endeavor deals target.hp - user.hp (data/moves.ts:4794-4796), Super Fang
            # max(1, floor(target.hp / 2)) (:18472-18474), from the target Pokemon's CURRENT HP even behind a Substitute (the
            # gen4 condition calls getDamage, data/mods/gen4/moves.ts:1313, then caps at its HP, :1319-1320: the capacity
            # below). damageCallback returns after the immunity check (sim/battle-actions.ts:1660-1665): 0 on a type immunity
            # or Wonder Guard (`immune`), no crit, no damage roll. Psywave is not dispatched here.
            damage=jnp.where(_w03_fixed,jnp.where(immune,0,jnp.where(table.formula_moves.endeavor[move],
                formula_rules.endeavor_damage(_active(work.hp,work,side),_active(work.hp,work,foe)),
                formula_rules.super_fang_damage(_active(work.hp,work,foe)))),damage)
            # Gen 3 batch W03b: Psywave deals floor(random(50,151) * level / 100), at least 1 (data/moves.ts:14301-14303),
            # with the EXECUTING user's level and its own random_power draw (X10: r = 50 + v % 101), 0 on a type immunity or
            # Wonder Guard (`immune`, sim/battle-actions.ts:1660-1665); no crit (above) and no ordinary damage roll is read.
            # Against a Substitute the truncate rule below replaces this value (X23).
            _w03b_psywave_hit=formula_rules.psywave_exact(_active(work.level,work,side),random_power_draws[rows,side])
            damage=jnp.where(_w03b_psywave,jnp.where(immune,0,_w03b_psywave_hit.hp_damage),damage)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w03b_psywave)
        if _w15 is not None:
            # Gen 3 batch W15 (M11c.R3): Present's heal branch deals no damage (getDamage returns undefined at
            # sim/battle-actions.ts:1678; random_power.damage), so no HP, Substitute, Counter / Mirror Coat or drain write
            # below sees a positive amount. gen3_damage already gives 0 at power 0; this keeps any override from writing one.
            damage=random_power.damage(_w15.heal,damage)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R4): the release deals 2 x totalDamage as fixed damage (no roll, no modifiers), 0 on the
            # Normal-type immunity (a Ghost) or Wonder Guard (`immune`). Substitute and Endure caps below apply unchanged.
            damage=jnp.where(_w06_release,jnp.where(immune,0,_w06_bide.damage),damage)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_release)
        # Bonemerang's second hit (design R.2): every hit of Gen 3's multihit loop is its own moveHit, so it
        # runs its own getDamage: a critical roll and a damage roll, here from the appended effect stream
        # (effect[s][0], 85+effect[s][1]). Same attacker, target and modifiers as the first hit.
        _effect=effect_draws[rows,side]
        critical2=_effect[:,0]==0
        if table.critical is not None:
            # Gen 3 batch W18: hit 2 reads effect[s][0] at ratios 1, 2, 3, 5 and crit_third[s][1] at ratio 4.
            critical2=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_effect[:,0],
                third=crit_third_draws[rows,side,1],**_crit_holder(work,side))
        damage2=m.gen3_damage(level=_active(work.level, work, side), power=power,
            attack=jnp.where(physical, attack_stats[:, 1], attack_stats[:, 3]),
            defense=jnp.where(physical, defense_stats[:, 2], defense_stats[:, 4]),
            attack_stage=jnp.where(physical, attack_boosts[:, 0], attack_boosts[:, 2]),
            defense_stage=jnp.where(physical, defense_boosts[:, 1], defense_boosts[:, 3]),
            physical=physical, critical=critical2,halve_defense=explodes & physical,hustle=hustle,
            attack_num=attack_num,attack_den=attack_den,
            defense_num=defense_num,defense_den=defense_den,
            weather_num=weather_num,weather_den=weather_den,
            phase1_num=phase1_num,phase1_den=phase1_den,
            stab=jnp.any(own_types == typ[:, None], axis=1) & (typ != 0),
            typeless=typ == 0,
            burned=_active(work.status, work, side) == m.BRN,
            guts=guts,
            final_num=_w07_final_num,final_den=_w07_final_den,
            effectiveness_num=num, effectiveness_den=den, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)
        # The same second hit after a Color Change on hit 1 (gen4 colorchange onDamagingHit, per hit): the target
        # is then the move's type alone, so hit 2's effectiveness is the move's type against [type, none].
        _num_cc=table.type_num[typ,typ]*table.type_num[typ,jnp.zeros_like(typ)]
        _den_cc=table.type_den[typ,typ]*table.type_den[typ,jnp.zeros_like(typ)]
        damage2_cc=m.gen3_damage(level=_active(work.level, work, side), power=power,
            attack=jnp.where(physical, attack_stats[:, 1], attack_stats[:, 3]),
            defense=jnp.where(physical, defense_stats[:, 2], defense_stats[:, 4]),
            attack_stage=jnp.where(physical, attack_boosts[:, 0], attack_boosts[:, 2]),
            defense_stage=jnp.where(physical, defense_boosts[:, 1], defense_boosts[:, 3]),
            physical=physical, critical=critical2,halve_defense=explodes & physical,hustle=hustle,
            attack_num=attack_num,attack_den=attack_den,
            defense_num=defense_num,defense_den=defense_den,
            weather_num=weather_num,weather_den=weather_den,
            phase1_num=phase1_num,phase1_den=phase1_den,
            stab=jnp.any(own_types == typ[:, None], axis=1) & (typ != 0),
            typeless=typ == 0,
            burned=_active(work.status, work, side) == m.BRN,
            guts=guts,
            final_num=_w07_final_num,final_den=_w07_final_den,
            effectiveness_num=_num_cc, effectiveness_den=_den_cc, immune=immune, roll=85 + _effect[:, 1], screen=_w04_screen)
        def _accuracy_modifiers(user, target):
            """(Hustle, Compound Eyes, Sand Veil) flags of the accuracy pipeline (X11) for one (user, target) pair, from the
            CURRENT `work` at the call. Gen3's Hustle accuracy handler checks TYPE, including Status moves; Hidden Power's
            actor-owned type has already been resolved above."""
            return ((table.combat.hustle[_active(work.ability,work,user)] & table.combat.physical_type[typ]
                    if table.combat is not None else jnp.zeros_like(acts)),
                (table.combat.compound_eyes[_active(work.ability,work,user)]
                    if table.combat is not None else jnp.zeros_like(acts)),
                (table.weather.sand_veil[_active(work.ability,work,target)]
                    & (effective_weather == climate.SAND) if table.weather is not None else jnp.zeros_like(acts)))

        _base_always_hit = always_hit

        def _accuracy_hit(user, target, accuracy_stage, evasion_stage, roll):
            """The ordinary accuracy pipeline (X11) for one (user, target) pair: the user's accuracy stage against the
            target's evasion stage (W11 Foresight-resolved), the pair's Lock-On sure-hit (W11), the user's Hustle and
            Compound Eyes, the target's Sand Veil in sand (_accuracy_modifiers) and Bright Powder / Lax Incense (W21
            held_extra.accuracy_hit), then roll < accuracy unless the move always hits. One function: used for the original
            move here and (Gen 3 batch W27, G9) for Magic Coat's fresh hasBounced copy with reversed source / target, its
            current modifiers and its own coordinate."""
            hustle_flag, compound_flag, sand_flag = _accuracy_modifiers(user, target)
            eff_always = _base_always_hit
            eff_evasion = evasion_stage
            if table.markers is not None:
                eff_always = eff_always | marker_rules.sure_hit_pair(work.volatile,work.lock_on_target,user,
                    work.active[rows,user],work.active[rows,target],targeted=jnp.ones_like(acts))
                eff_evasion = marker_rules.evasion_stage(_active(work.volatile,work,target),evasion_stage)
            if table.held_extra is None:
                return m.accuracy_hit(accuracy, accuracy_stage, eff_evasion,
                    roll,always_hit=eff_always,hustle=hustle_flag,
                    compound_eyes=compound_flag,sand_veil=sand_flag)
            # Gen 3 batch W21 (X19): the target's current Bright Powder / Lax Incense; no item is mechanics.accuracy_hit.
            return held_rules.accuracy_hit(table.held_extra,_active(work.item,work,target),accuracy,accuracy_stage,
                eff_evasion,roll,always_hit=eff_always,hustle=hustle_flag,
                compound_eyes=compound_flag,sand_veil=sand_flag)

        # The ORIGINAL pair's modifiers, also read by the W05 hit loop's Triple Kick re-rolls below (a multi-hit member is a
        # damaging move, never snatchable or reflectable, so its lanes are never redirected by W27).
        hustle_accuracy, compound_eyes, sand_veil = _accuracy_modifiers(side, foe)
        _w11_sure,_self_always_hit=jnp.zeros_like(acts),always_hit   # always_hit BEFORE the foe-pair lock: Bide's self check
        _w11_evasion,_self_evasion=defense_boosts[:, 6],attack_boosts[:, 6]
        if table.markers is not None:
            # Gen 3 batch W11 (WIRE-RULINGS M09a.R1, X6, X7.6-7, X11). Sure-hit BY PAIR: the acting user's own lockon,
            # read from the whole-state leaves at (side, its party index), covers this hit only when its locked target is
            # the party index the hit lands on (data/moves.ts:10421-10426); never a side flag. `targeted` is True: the
            # one self-targeted move with a Gen 3 accuracy roll, using Bide, reads `_self_always_hit` below instead.
            # - The Accuracy event (X7 position 7, after ModifyBoost and ModifyAccuracy): onSourceAccuracy returns true,
            #   so the roll draws[s][6] is not read (OR-ed into always_hit below; the planners declare it, X20).
            # - The Invulnerability bypass (X7 position 6): onSourceInvulnerability returns 0. JOIN POINT for W07: the
            #   same `_w11_sure` is two_turn.invulnerable_miss(sure_hit=...), threaded by W07's semi-invulnerable lanes
            #   (X6); this batch adds no invulnerability check and no semi_invulnerable value of its own.
            # - Later accuracy checks (X11): W05's Triple Kick loop below (data/mods/gen3/scripts.ts:436-462) reads this
            #   same pair value, never a recomputed side flag. JOIN POINT for W08 (a delayed impact's source pair,
            #   markers.sure_hit_pair with the stored future_source).
            _w11_sure=marker_rules.sure_hit_pair(work.volatile,work.lock_on_target,side,work.active[rows,side],
                work.active[rows,foe],targeted=jnp.ones_like(acts))
            # ModifyBoost (data/mods/gen3/scripts.ts:358-366): the hit target's own foresight reads its positive stage as 0.
            _self_evasion=marker_rules.evasion_stage(_active(work.volatile,work,side),attack_boosts[:, 6])
            _w11_evasion=marker_rules.evasion_stage(_active(work.volatile,work,foe),defense_boosts[:, 6])
            always_hit=always_hit | _w11_sure
            if _lifecycle_trace:
                # No owning lifecycle receipt exists for a locked-on or foresight-adjusted accuracy yet (fail closed).
                _public_trace=status_callbacks.unknown(_public_trace,acts & (_w11_sure | (_w11_evasion!=defense_boosts[:, 6])
                    | _w11_negated))
        hit = _accuracy_hit(side, foe, attack_boosts[:, 5], defense_boosts[:, 6], chance[:,6])
        # Gen 3 batch W07 (X7.6, M04.R5, X6): the Invulnerability event (data/mods/gen3/scripts.ts:322-327) for every move
        # that reaches tryMoveHit's per-target path, read from the target's REAL charging state (charge_move; no new bit).
        # _w07_semi is the RAW isSemiInvulnerable() (two_turn.semi_invulnerable; sim/pokemon.ts:2185-2188), the operand of
        # the OHKO block's skip (:369). _w07_invulnerable is the POST-Lock-On result (two_turn.invulnerable_miss): only
        # `false` misses, and Lock-On / Mind Reader's onSourceInvulnerability returns 0 (data/moves.ts:10420-10423). Lock-On
        # is W11's: sure_hit stays the module default False here, and W11 passes markers.sure_hit_pair as the SAME
        # `sure_hit=` keyword to both two_turn.invulnerable_miss and ohko.accuracy below (its join point). The target
        # column is the effective one: non-Ghost Curse is `self` (two_turn.effective_targeted, the user's CURRENT types).
        _w07_semi=jnp.zeros_like(acts)
        _w07_invulnerable=jnp.zeros_like(acts)
        if table.two_turn is not None:
            _w07_foe_charge=_active(work.charge_move,work,foe)
            _w07_semi=two_turn_rules.semi_invulnerable(table.two_turn,_w07_foe_charge)
            _w07_targeted=(two_turn_rules.effective_targeted(table.move_targets.foe,table.move_targets.retarget,move,
                jnp.any(own_types==table.move_targets.ghost_type,axis=1)) | _w06_release)
            _w07_invulnerable=two_turn_rules.invulnerable_miss(table.two_turn,_w07_foe_charge,move,targeted=_w07_targeted,
                sure_hit=_w11_sure)
            # -miss with no accuracy roll has no owned public event here: fail closed on every such lane.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w07_invulnerable)
        _w07_ordinary_hit=hit
        if table.ohko is not None:
            # Gen 3 batch W02: an OHKO move's accuracy is 30 + (user level - target level), with no stage, Hustle, Compound
            # Eyes or Sand Veil term; a lower-level user fails (-immune|[ohko]) before the roll (data/mods/gen3/scripts.ts:
            # 368-377). The roll is the same draws[s][6] coordinate, random(100) < accuracy (:386; chance_hooks.cjs maps
            # every tryMoveHit randomChance(n,100) to it). Other moves keep the ordinary result.
            hit=ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),_active(work.level,work,foe),
                chance[:,6],ordinary_hit=hit).hit
            if table.markers is not None:
                # Gen 3 batch W11 (X6, M09a.R1): the OHKO rows again through the ONE OHKO accuracy function with the
                # pair's sure-hit (ohko.accuracy(sure_hit=...)): the Accuracy event's true replaces the roll, while a
                # lower-level user still fails the level check before it (data/mods/gen3/scripts.ts:368-377, :384).
                hit=ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),_active(work.level,work,foe),
                    chance[:,6],ordinary_hit=hit,sure_hit=_w11_sure).hit
            if table.two_turn is not None:
                # Gen 3 batch W07 x W11 (X6): the RAW semi-invulnerable lanes skip the level gate and the 30 + level
                # accuracy (data/mods/gen3/scripts.ts:369), reading the pair's sure_hit=_w11_sure (so a lower-level
                # locked-on OHKO hits a Fly / Dig / Dive / Bounce target, while a non-locked-on one still misses via
                # `_w07_invulnerable` below).
                hit=jnp.where(_w07_semi,ohko_rules.accuracy(table.ohko,move,_active(work.level,work,side),
                    _active(work.level,work,foe),chance[:,6],ordinary_hit=_w07_ordinary_hit,sure_hit=_w11_sure,
                    semi_invulnerable=_w07_semi).hit,hit)
        # Gen 3 batch W07: the Invulnerability miss removes the hit before Protect, immunity, TryHit and every on-hit
        # effect (two_turn.invulnerable_miss's caller contract). PP, last_move and the move line already happened. A W05
        # multi-hit lane is one tryMoveHit, so this one miss stops its whole loop (_w05_ran below reads `hit`).
        hit &= ~_w07_invulnerable
        if table.formula_moves is not None:
            # Gen 3 batch W03: Endeavor's gen4 onTry prints -fail and returns null when the user's HP is at least the
            # target's (data/mods/gen4/moves.ts:423-428). Try runs at data/mods/gen3/scripts.ts:302, before Invulnerability
            # (:322), the immunity (:333), the accuracy roll (:386) and TryHit / Protect (:391): a failed lane reads no
            # accuracy draw and is never a miss, an immunity or a Protect block. Folded into `hit` before every accuracy
            # capture, so the outcome does not depend on draws[s][6] there. Neither -fail nor a basePower-0 damageCallback hit
            # has a public-tape owner: every acting Endeavor / Super Fang is UNKNOWN there (fail closed).
            _endeavor_try=formula_rules.endeavor_try(table.formula_moves,move,_active(work.hp,work,side),
                _active(work.hp,work,foe),acts=acts)
            hit &= ~_endeavor_try.failed
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w03_fixed)
        # Gen 3 batch W16 (M09d.R2, X1, X7 position 5.2): Stockpile's, Spit Up's and Swallow's onTry (stockpile.try_fails:
        # Stockpile at 3 layers, Spit Up and Swallow at 0). Try runs at data/mods/gen3/scripts.ts:302-304, before
        # Invulnerability, the immunity, the accuracy roll and TryHit / Protect: a failed lane reads no accuracy draw and is
        # never a miss, an immunity or a Protect block (folded into `hit` before every accuracy capture, as Endeavor's).
        # W27 (M15 Snatch) INSERTS ITS PrepareHit IMMEDIATELY BEFORE THIS BLOCK and rebinds `_w16_user` to the snatcher,
        # so a stolen Stockpile / Swallow checks and writes the snatcher's layers (X1; WIRE-RULINGS M09d.R2 and the X7
        # setter rule). Until then the effective user is the executing side. `_w16_runs` gates the self-targeted
        # Stockpile / Swallow effects below; it does not depend on `hit` (accuracy true, target self, never protectable).
        # The Spit Up AfterMove removal reads `_w16_executed` (above), never this gate: a Try failure still reaches AfterMove.
        _w16_user=side
        _w16_runs=jnp.zeros_like(acts)
        if table.stockpile is not None:
            _w16_failed=acts & stockpiling.try_fails(table.stockpile,move,_active(work.stockpile_layers,work,_w16_user))
            hit &= ~_w16_failed
            _w16_runs=acts & ~_w16_failed
            # Neither -fail nor the layer start/end lines have a public-tape owner: every acting row is UNKNOWN there.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (table.stockpile.stockpile[move]
                | table.stockpile.spit_up[move] | table.stockpile.swallow[move]))
        _w06_bide_use=jnp.zeros_like(acts);_w06_bide_hit=jnp.zeros_like(acts)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R4): using Bide (not a release) is a self-targeted move with Gen 3 accuracy 100
            # (data/mods/gen3/moves.ts:59): tryMoveHit(user, user) rolls draws[s][6] against the user's OWN accuracy and
            # evasion stages with its own Hustle / Compound Eyes / Sand Veil (data/mods/gen3/scripts.ts:342-389). It never
            # targets the foe: no foe accuracy, Protect, TryHit, Substitute or damage, so `hit` is cleared and the start
            # (locks.bide_start) reads `_w06_bide_hit` instead. Fail closed on the public tape.
            _w06_bide_use=acts & ~_w06_release & (table.locked_moves.kind[move]==locks.KIND_BIDE)
            _w06_bide_veil=(table.weather.sand_veil[_active(work.ability,work,side)] & (effective_weather==climate.SAND)
                if table.weather is not None else jnp.zeros_like(acts))
            if table.held_extra is None:
                _w06_bide_hit=m.accuracy_hit(accuracy,attack_boosts[:,5],_self_evasion,chance[:,6],always_hit=_self_always_hit,
                    hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=_w06_bide_veil)
            else:
                _w06_bide_hit=held_rules.accuracy_hit(table.held_extra,_active(work.item,work,side),accuracy,attack_boosts[:,5],
                    _self_evasion,chance[:,6],always_hit=_self_always_hit,hustle=hustle_accuracy,compound_eyes=compound_eyes,
                    sand_veil=_w06_bide_veil)
            hit&=~_w06_bide_use
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_bide_use)
        if _direct_hit_context is not None and _direct_hit_registered:
            _direct_accuracy_hit=hit
        if _thunder_wave_context is not None:
            _thunder_wave_accuracy_hit=hit
        if _sleep_powder_context is not None:
            _sleep_powder_accuracy_hit=hit
        if _toxic_context is not None:
            _toxic_accuracy_hit=hit  # Literal accuracy result BEFORE Protect/absorption.
        # TryMove (including Damp) succeeds before self-KO, which occurs even
        # if the subsequent target hit misses, is protected, immune or a sub.
        # Damage inputs were resolved while the user's ability was still active.
        if _lifecycle_trace:
            from . import engine_self_destruct_callbacks as self_destruct_callbacks
            _public_trace,_self_destruct_pending=self_destruct_callbacks.begin(_public_trace,work,side,move,caller_move,
                _direct_hit_context if _direct_hit_registered else None,requested=explodes)
        work=work._replace(hp=_set_active(work.hp,work,side,
            jnp.where(explodes,0,_active(work.hp,work,side))))
        if _device_public is not None:
            # Self-Destruct emits faint, not a damage condition for its user.
            device_public.observe(_device_public,work,explodes,record_damage=False)
        if _lifecycle_trace:
            _public_trace,_self_destruct_pending=self_destruct_callbacks.self_write(_public_trace,_self_destruct_pending,work)
            _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.SELF_DESTRUCT,
                explodes,active=live)
        bypass_sub = jnp.zeros_like(acts)
        if _lifecycle_trace:
            _risk_protected=jnp.zeros_like(acts)
            _risk_absorbed=jnp.zeros_like(acts)
        if table.effects is not None:
            if _lifecycle_trace:
                _risk_protected=protected[rows,foe] & table.effects.protectable[move]
                if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.protect is not None:
                    _public_trace,_protect_block_pending=protect_callbacks.begin_block(_public_trace,work,side,move,hit,
                        protected[rows,foe],table.effects.protectable[move],_direct_hit_context,eligible=acts)
            if _device_public is not None:
                device_public.port_protect(_device_public,side,acts,hit,protected[rows,foe],table.effects.protectable[move])
            if table.locked_moves is not None:
                # Gen 3 batch W06 (M03.R2): Protect / Detect blocking a lockedmove holder resets its duration to 2
                # (data/mods/gen4/moves.ts:1045-1056), whatever move it is using.
                work=_lock_put(work,side,locks.protect_blocked(table.locked_moves,active_lock(work,side),
                    blocked=acts & hit & protected[rows,foe] & table.effects.protectable[move]))
            hit &= ~(protected[rows,foe] & table.effects.protectable[move])
            if _lifecycle_trace and _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.protect is not None:
                _public_trace,_protect_block_capture=protect_callbacks.finish_block(_public_trace,_protect_block_pending,hit)
                _protect_block_mask=protect_callbacks.captured_block_matches(_public_trace,_protect_block_capture)
            bypass_sub = table.effects.bypass_sub[move]
        if table.reflect_steal is not None:
            # Gen 3 batch W27 (WIRE-RULINGS M15.R2, R4, R6 / G9; X7 8.2). MAGIC COAT TRYHIT: X7 POSITION 8.2.
            # Magic Coat's onTryHit (data/mods/gen4/moves.ts:814-823, onTryHitPriority 2, data/moves.ts:10717) runs only
            # after the ORIGINAL move passed its own accuracy roll (draws[actor][6] above, its original coordinate) and
            # Protect (priority 3, just above, both folded into `hit`), and BEFORE the ability TryHits (Soundproof, Wonder
            # Guard's line, Sturdy, Volt / Water Absorb below), the natural-immunity report and the Substitute. So a Thunder
            # Wave into a Ground holder, a sound move into a Soundproof holder and a move into a holder's Substitute are all
            # bounced. Eligibility is the reflectable flag alone (reflect_steal.bounce): the reflectable allAdjacentFoes
            # moves are NOT filtered to single target (M15.R2). A stolen move is never also bounced (no move is both).
            # A fainted holder is not a target: useMoveInner returns before tryMoveHit (data/mods/gen3/scripts.ts:190-194).
            _w27_bounce=interception.bounce(table.reflect_steal,move,_active(work.volatile,work,foe),
                reaches_try_hit=acts & hit & ~_w27_stolen & (_active(work.hp,work,foe)>0))
            _w27_bounced=_w27_bounce.bounced
            work=work._replace(volatile=_set_active(work.volatile,work,foe,_w27_bounce.holder_volatile))
            # Once the volatile is consumed, the original returns null and the holder uses a FRESH copy with hasBounced
            # against the original user (gen4 :819-821): a useMove, not a runMove (no PP, no BeforeMove, no action count,
            # M15.R4, M11b.R2). From here to the end of that useMove (just before AfterMove below) `side` is the holder and
            # `foe` the original user. The copy runs its COMPLETE accuracy pipeline (_accuracy_hit, the same function as the
            # original's) with reversed source / target and the CURRENT stages, abilities, items and weather, and reads
            # bounce_accuracy[holder] (G9) as its roll: that draw only decides an outcome when the copy reaches a numeric roll
            # (mechanics.accuracy_hit returns True for an always-hit move without reading it; Mean Look, Spider Web, Block
            # and Yawn are reflectable accuracy-true moves). No reuse of the holder's draws[holder][6] (Proposal H rejected).
            # The copy cannot bounce again (hasBounced, gen4 :815): it is never run through this block a second time.
            _w27_holder=foe
            side=jnp.where(_w27_bounced,_w27_holder,side)
            foe=1-side
            # Gen 3 batch W26 x W27: the bounced copy's useMoveInner records lastMoveUsed on the holder (scripts.ts:145).
            work=work._replace(last_used_move=_set_active(work.last_used_move,work,side,
                    jnp.where(_w27_bounced,move,_active(work.last_used_move,work,side))),
                last_used_type=_set_active(work.last_used_type,work,side,
                    jnp.where(_w27_bounced,typ.astype(jnp.int8),_active(work.last_used_type,work,side))))
            _w27_bounce_hit=_accuracy_hit(side,foe,_active(work.boosts,work,side)[:,5],_active(work.boosts,work,foe)[:,6],
                bounce_accuracy_draws[rows,_w27_holder])
            if table.effects is not None:
                # The copy's own Protect TryHit against its new target (the original user, who acted this turn: never set).
                _w27_bounce_hit&=~(protected[rows,foe] & table.effects.protectable[move])
            hit=jnp.where(_w27_bounced,_w27_bounce_hit,hit)
            # The copy's natural immunity, Foresight, Levitate and Wonder Guard against its new target (the same _type_gate).
            _w27_gate=_type_gate(foe)
            foe_types=jnp.where(_w27_bounced[:,None],_w27_gate[0],foe_types)
            num=jnp.where(_w27_bounced,_w27_gate[1],num)
            den=jnp.where(_w27_bounced,_w27_gate[2],den)
            immune=jnp.where(_w27_bounced,_w27_gate[3],immune)
            _wonder=jnp.where(_w27_bounced,_w27_gate[4],_wonder)
            _w11_negated=jnp.where(_w27_bounced,_w27_gate[5],_w11_negated)
            # Every reflectable move is a Status move (W27_INTERCEPT_DOMAIN): no damage on either orientation.
            damage=jnp.where(_w27_bounced,0,damage)
            # Any OTHER random effect of the copy reads the ORIGINAL actor's own columns (`chance` = draws[actor]): its
            # primary sleep 2+draws[actor][7] and its confusion 2+draws[actor][7]. Noncollision (M15.R6): on a bounced lane
            # the original move's own effects never run, and draws[actor][7] has no other consumer in that actor's action,
            # so the copy is its only reader this step; the holder's own action this turn was Magic Coat, which reads none.
            # No owning public receipt exists for the bounce or the copy's lines: UNKNOWN there (fail closed).
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w27_bounced)
        if _device_public is not None:
            # Fidelity tier D: Wonder Guard's TryHit line, -immune|TARGET|[from] ability: Wonder Guard, prints only for a hit
            # that passed accuracy and Protect (gen3 tryMoveHit); B2 reveals the holder's ability from it. A natural
            # immunity on a Wonder Guard holder prints the same tagged line, as WG's TryHit runs before its -immune.
            device_public.reveal_ability(_device_public,work,foe,acts & hit & _wonder)
        if table.effects is not None and table.effects.sound_tryhit is not None:
            # Gen 3 batch W01: Soundproof's onTryHit returns null for a flags.sound move (data/mods/gen7/abilities.ts:98-106,
            # the Gen 3 view). Gen 3's tryMoveHit runs TryHit only after a passed accuracy roll (data/mods/gen3/scripts.ts:
            # 386-397), so, like Wonder Guard, the block gates `hit` after accuracy and Protect: no damage, status, stage,
            # confusion or other on-hit effect follows. Heal Bell, Perish Song and Roar keep their own Soundproof code
            # (effects.SOUND_OWN_PATH). The -immune [from] ability: Soundproof line reveals the ability; the public tape has
            # no owner for this block, so it is UNKNOWN there (fail closed).
            _sound_blocked=acts & hit & table.effects.sound_tryhit[move] & table.effects.soundproof[_active(work.ability,work,foe)]
            hit &= ~_sound_blocked
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_sound_blocked)
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,_sound_blocked & (_active(work.hp,work,foe)>0))
        if table.ohko is not None:
            # Gen 3 batch W02: Sturdy's onTryHit returns null for an OHKO move (data/abilities.ts:4684-4689; Gen 3 keeps only
            # this handler, data/mods/gen4/abilities.ts:493-497). TryHit runs after a passed accuracy roll and Protect
            # (data/mods/gen3/scripts.ts:386-397), so the roll is still read and Sturdy then removes the hit. The public
            # tape has no owner for an OHKO move (power 0, so no direct-hit request): UNKNOWN there (fail closed).
            _sturdy_blocked=acts & hit & ohko_rules.sturdy_blocks(table.ohko,move,_active(work.ability,work,foe))
            hit &= ~_sturdy_blocked
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & table.ohko.ohko[move])
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,_sturdy_blocked & (_active(work.hp,work,foe)>0))
        # Gen3 emits a generic -immune for ordinary Ground/Levitate immunity.
        # B2 does not mark an ability revealed without an attribution line;
        # source possibilities can still imply Levitate without that flag.
        if _direct_hit_context is not None and _direct_hit_registered:
            from . import engine_no_damage_callbacks as no_damage_callbacks
            from . import engine_substitute_damage_callbacks as substitute_damage_callbacks
            _sub_damage_requested=substitute_damage_callbacks.route(_direct_hit_context,move,
                acts=acts,power=power,hit=hit,immune=immune,protected=_risk_protected,
                enduring=enduring[rows,foe],bypass=bypass_sub,absorbed=_risk_absorbed,
                sub_hp=_active(work.substitute_hp,work,foe),actor_happiness=_active(work.happiness,work,side),caller_move=caller_move,actor_level=_active(work.level,work,side),actor_hp_type=_active(work.hidden_power_type,work,side),actor_hp_power=_active(work.hidden_power_power,work,side),resolved_type=typ)
            _public_trace,_sub_damage_ticket=execution_accounting.open_attempt(_public_trace,
                execution_accounting.Site.SUBSTITUTE_DAMAGE,foe,active=_sub_damage_requested)
            _sub_damage_pending=substitute_damage_callbacks.Pending(_direct_hit_context,_sub_damage_ticket,
                side,work.active[rows,side],work.active[rows,foe],move,_sub_damage_requested,_active(work.happiness,work,side),caller_move,_active(work.level,work,side),_active(work.hidden_power_type,work,side),_active(work.hidden_power_power,work,side),typ)
            _direct_requested=acts & ((power>0)|direct_hit_controls.fixed_level_move_device(_direct_hit_context.data,move)) & ~_sub_damage_requested & ~_protect_block_mask
            if _lifecycle_trace and _self_destruct_pending is not None:_direct_requested &= ~_self_destruct_pending.requested
            _public_trace,_direct_ticket=execution_accounting.open_attempt(_public_trace,
                execution_accounting.Site.DIRECT_HIT,foe,active=_direct_requested)
            _direct_ko_actor_before=_active(work.hp,work,side)
            _direct_ko_party_before=work.hp[rows,foe]
            _no_damage_before=no_damage_callbacks.Before(_direct_accuracy_hit,typ,_active(work.ability,work,foe),
                _active(work.status,work,foe),_active(work.hp,work,foe),_active(work.max_hp,work,foe),
                _active(work.volatile,work,foe),_active(work.substitute_hp,work,foe),_active(work.hp,work,side),explodes,
                _active(work.hidden_power_type,work,side),_active(work.hidden_power_power,work,side),
                _active(work.types,work,foe),_active(work.item,work,foe))
            _no_damage_pending=no_damage_callbacks.prepare(_public_trace,_direct_ticket,side,work.active[rows,side],
                work.active[rows,foe],move,_no_damage_before,_direct_hit_context,requested=_direct_requested,caller_move=caller_move)
        if table.absorption is not None:
            # TryHit follows accuracy/Protect but precedes Substitute. Field
            # weather and self effects do not run a Pokemon-targeted TryHit.
            targets_mon = power > 0
            if table.effects is not None:
                targets_mon |= table.effects.status[move] != m.NONE
            absorbed = absorb.try_hit(table.absorption,_active(work.ability,work,foe),move,typ,
                _active(work.status,work,foe),foe_types,_active(work.hp,work,foe),
                _active(work.max_hp,work,foe),_active(work.substitute_hp,work,foe),
                _active(work.volatile,work,foe),eligible=acts & hit & targets_mon)
            if _lifecycle_trace:
                _risk_absorbed=absorbed.blocked
            _law_absorb=_device_public is not None and device_public.law_enabled(_device_public)
            _absorb_hp_before=_active(work.hp,work,foe) if _law_absorb else None
            work = work._replace(hp=_set_active(work.hp,work,foe,absorbed.hp),
                volatile=_set_active(work.volatile,work,foe,absorbed.volatile))
            if _direct_hit_context is not None and _direct_hit_registered:
                _no_damage_pending=no_damage_callbacks.observed_absorption(_no_damage_pending,absorbed)
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,absorbed.blocked)
                if _law_absorb:
                    # Set-posterior law (2, 3): a Water / Volt Absorb heal is an action-phase -heal line, so it replaces
                    # the pre-item HP snapshot (B2 and the Python belief update it: belief._hp_snapshot_action). Without
                    # it a heal back to full left the damaged snapshot, and the upkeep ruled out the true Leftovers
                    # (or a pinch berry above a quarter). Absent the law, the original behaviour is kept bitwise.
                    device_public.negative_hp_line(_device_public,work,foe,absorbed.blocked & (absorbed.hp>_absorb_hp_before),
                        source_class=device_public.negative_items.HP_ACTION)
                device_public.observe(_device_public,work,acts)
            hit &= ~absorbed.blocked
        # Gen 3 batch W17: with no eligible hitter Beat Up's getDamage returns null, so its moveHit fails after accuracy and
        # TryHit (data/mods/gen3/scripts.ts:415, :477-479): no damage, Substitute damage, Hit event or later roll.
        hit &= ~(_beat_up & (_beat_up_count==0))
        if table.side_conditions is not None:
            # Gen 3 batch W04: Brick Break's onTryHit (data/mods/gen3/moves.ts:107-115) runs after the accuracy roll, every
            # TryHit (Protect, Wonder Guard, the absorbing abilities above) and the natural-immunity return, and before the
            # Substitute and damage: it removes the foe side's Reflect and Light Screen (-sideend for each one present).
            _w04_break=side_rules.brick_break(table.side_conditions,side_rules.from_state(work),move,foe,
                eligible=acts & hit & ~immune)
            work=side_rules.to_state(work,_w04_break.counters)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                _w04_break.removed_reflect | _w04_break.removed_light_screen)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R4, contract C4): Uproar's onTryHit wakes every sleeping active on both sides
            # (data/moves.ts:20229-20237). It runs after accuracy, every TryHit (Protect, Soundproof, Wonder Guard) and the
            # natural immunity, BEFORE the Substitute check and damage, so a Substitute does not stop it. cureStatus clears
            # SLP with its counters and Rest origin; Nightmare (bit 18) ends with the sleep (_nightmare_sync).
            _w06_wakes=locks.uproar_wakes(table.locked_moves,move,try_hit_passed=acts & hit & ~immune)
            _nightmare_before=work
            for _w06_side in range(2):
                _w06_cure=_w06_wakes & (_active(work.status,work,_w06_side)==m.SLP)
                work=work._replace(**{name:_set_active(getattr(work,name),work,_w06_side,
                    jnp.where(_w06_cure,jnp.zeros_like(_active(getattr(work,name),work,_w06_side)),
                        _active(getattr(work,name),work,_w06_side)))
                    for name in ('status','status_counter','sleep_skipped','rest_origin')})
                if _device_public is not None:device_public.observe(_device_public,work,_w06_cure)
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_wakes)
        hp = _active(work.hp, work, foe)
        sub_hp = _active(work.substitute_hp,work,foe)
        hits_sub = (sub_hp > 0) & ~bypass_sub
        capacity = jnp.where(hits_sub,sub_hp,jnp.where(enduring[rows,foe],jnp.maximum(0,hp-1),hp))
        if table.formula_moves is not None:
            # Gen 3 batch W03: False Swipe's onDamage (priority -20, data/moves.ts:5154-5157) turns damage >= target.hp into
            # target.hp - 1, after Endure (-10) and before Focus Band (-40; Gen 3 batch W21, below). It
            # caps actual Pokemon damage only: a Substitute hit runs no Damage event (data/mods/gen4/moves.ts:1309-1340), so
            # hits_sub lanes keep the Substitute's capacity. A capped hit has no public-tape owner: UNKNOWN (fail closed),
            # and both set-posterior readers refuse False Swipe as a move class (no public line marks a cap).
            capacity=formula_rules.false_swipe_capacity(table.formula_moves,move,capacity,hp,hits_sub)
            _false_swipe=formula_rules.false_swipe_damage(table.formula_moves,move,damage,hp,hits_sub,enduring=enduring[rows,foe])
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & hit & _false_swipe.capped)
            # Gen 3 batch W03b (X23 truncate rule, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE): against a Substitute
            # Psywave removes min(substitute HP, floor(level * r / 100)) with NO minimum of 1; a hit truncated to 0 is still a
            # successful absorbed hit that leaves the Substitute unchanged, and nothing spills over to the Pokemon.
            damage=jnp.where(_w03b_psywave & hits_sub,jnp.where(immune,0,
                _w03b_psywave_hit.numerator//formula_rules.PSYWAVE_DENOMINATOR),damage)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R3): the basePowerCallback advance (hitCount++, duration 2 while hitCount < 5) happens
            # only where getDamage runs: accuracy, Protect, TryHit and the immunity passed (a Substitute hit counts). The
            # power was read above from the volatile BEFORE this advance.
            _,_w06_rolled=locks.rollout_base_power(table.locked_moves,move,active_lock(work,side),power=table.power[move],
                asleep=_active(work.status,work,side)==m.SLP,defense_curl=jnp.zeros_like(acts),eligible=acts & hit & ~immune)
            work=_lock_put(work,side,_w06_rolled)
        _w21_band=jnp.zeros_like(acts)
        if table.held_extra is not None:
            # Gen 3 batch W21 (WIRE-RULINGS I4.R2/R5, X19): Focus Band's -40 Damage handler on hit 1, after Endure (-10) and
            # False Swipe (-20): it sees the capped relay and is not reached by a relay of 0 (a 1-HP target of either).
            _w21_relay,_w21_reached=damage,jnp.ones_like(acts)
            if table.formula_moves is not None:
                _w21_relay=jnp.where(table.formula_moves.false_swipe[move],_false_swipe.damage,damage)
                _w21_reached=~table.formula_moves.false_swipe[move] | _false_swipe.focus_band_reached
            _w21_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,foe),hp,_w21_relay,
                held_rules.focus_band_roll(1,_w21_row),enduring=enduring[rows,foe],substitute_hit=hits_sub,
                eligible=acts & hit & ~immune & _w21_reached).activated
            capacity=jnp.where(_w21_band,held_rules.capacity(hp,focus_band=True),capacity)
            # An activation has no public-tape owner: UNKNOWN (fail closed), like a False Swipe cap.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_band)
        dealt =jnp.where(acts & hit,jnp.minimum(capacity,damage),0)
        foe_hp = hp - jnp.where(hits_sub,0,dealt)
        work = work._replace(hp=_set_active(work.hp,work,foe,foe_hp),
            substitute_hp=_set_active(work.substitute_hp,work,foe,
                sub_hp - jnp.where(hits_sub,dealt,0)))
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R4): Bide's onDamage (priority -101) on the foe holder adds this Move hit's relay and
            # records the attacker's party index (last source wins). A Substitute hit runs no Damage event; a relay of 0
            # (Endure / False Swipe at 1 HP) stops dispatch first. Where the holder survives the relay equals `dealt`; a
            # fainting holder loses every lock leaf in the faint union, so the pre-clamp amount is never observed.
            # This is hit 1 of a W05 multi-hit move too; its hits 2+ accumulate inside the W05 loop below.
            work=_lock_put(work,foe,locks.bide_accumulate(table.locked_moves,active_lock(work,foe),damage=dealt,
                source=work.active[rows,side],landed=acts & hit & ~hits_sub & (dealt>0)))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                acts & locks.present(active_lock(work,foe))[:,locks.SLOT_BIDE])
        # Share Glare's Foresight-resolved immunity across attackedBy, status and public ability disclosure.
        _status_type_immune=(jnp.zeros_like(acts) if table.effects is None or table.effects.immune_type is None else
            jnp.any(foe_types==table.effects.immune_type[move][:,None],axis=1) & ~_w11_negated)
        if table.callers is not None:
            # Gen 3 batch W25 (P14, M12.R5): gotAttacked, written with the EXECUTED move and the physical source once `hit`
            # is final (accuracy, Protect, every TryHit). One record per move: a multi-hit move past hit 1 records once.
            # A drag or faint below empties the target's record again (entry.depart, caller_wire.faint_clear).
            # Roar bypasses effects.sound. Its TryHit immunity precedes the drag and its bench check.
            _w25_landed=acts & hit & (hp>0)
            if table.phazing is not None:
                _w25_landed &= ~(table.phazing.move[move] &
                    dragging.soundproof_blocks(table.phazing,move,_active(work.ability,work,foe)))
            work=caller_wire.record_hit(table.callers,work,side,move,landed=_w25_landed,natural_immune=immune,
                status_immune=_status_type_immune,own_types=own_types,pressure=table.pressure,bide_release=_w06_release)
        if _device_public is not None:
            device_public.damage(_device_public,work,side,jnp.where(hits_sub,0,dealt),jnp.where(hits_sub,0,dealt),acts)
            if _sp_hit_by is not None:
                # Narrowing A: this hit's damage reveal (device_set_posterior.in_tree). Endure's activation is the
                # capped hit; the observed loss is the HP's, 0 on a Substitute (refused as set_posterior refuses it).
                device_public.set_posterior_strike(_device_public,work,side,move,caller_move,critical,hits_sub,
                    (acts & hit & ~hits_sub & enduring[rows,foe] & (damage>=hp)) | _w21_band,jnp.where(hits_sub,0,dealt),hp,foe_hp,num,den,
                    acts & hit & (dealt>0),hit_by=_sp_hit_by[rows,side])
                _sp_hit_by=_sp_hit_by.at[rows,foe].set(_sp_hit_by[rows,foe] | (acts & hit & (dealt>0)))
            if _law_hit_by is not None:
                # Set-posterior law 3: this hit's damage reveal for both observers (D7 on the attacker's set from our
                # exact loss; D8 on the defender's set from its shown percent), engine_device_law.strike.
                device_public.law_strike(_device_public,work,side,move,caller_move,critical,hits_sub,
                    (acts & hit & ~hits_sub & enduring[rows,foe] & (damage>=hp)) | _w21_band,jnp.where(hits_sub,0,dealt),hp,foe_hp,num,den,
                    acts & hit & (dealt>0),sub_before=sub_hp,sub_after=sub_hp-jnp.where(hits_sub,dealt,0),
                    # Gen 3 batch W06: a locked continuation's line carries [from] lockedmove as Solar Beam's release does
                    # (sim/battle-actions.ts:336-347), so set_posterior refuses it as `called` too.
                    hit_by=_law_hit_by[rows,side],locked=charge_locked | _w06_exempt)
                _law_hit_by=_law_hit_by.at[rows,foe].set(_law_hit_by[rows,foe] | (acts & hit & (dealt>0)))
            device_public.negative_hp_line(_device_public,work,foe,acts & ~hits_sub & (dealt>0),source_class=device_public.negative_items.HP_ACTION)
            device_public.observe(_device_public,work,acts)
        if table.damage_moves is not None:
            # Counter/Mirror Coat's onDamage record (gen3 moves.ts, priority -101, so after Endure):
            # a foe Move whose damage reaches the Pokemon; the last hit wins. Substitute hits never
            # reach onDamage. Counter counts physical moves and Hidden Power, Mirror Coat the rest.
            _taken=acts & hit & ~immune & ~hits_sub & (damage>0)
            if table.formula_moves is not None:
                # Gen 3 batch W03: a False Swipe relay of 0 (a 1-HP target) stops the Damage event (sim/battle.ts:929-937)
                # before Counter / Mirror Coat's -101 handler (data/mods/gen3/moves.ts:172-173, :416-417): no record.
                _taken &= ~(table.formula_moves.false_swipe[move] & ~_false_swipe.focus_band_reached)
            # Gen 3 batch W21: a Focus Band activated at 1 HP relays 0, which stops the event before those -101 handlers.
            _taken &= ~(_w21_band & (hp==1))
            _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_taken,dealt,_taken_amount[rows,foe]))
            _taken_kind=_taken_kind.at[rows,foe].set(jnp.where(_taken,
                jnp.where(physical | table.damage_moves.hidden_power[move],1,2),_taken_kind[rows,foe]))
        if _w15 is not None:
            # Gen 3 batch W15 (M11c.R2, R3): Present's heal branch (move.heal = [1, 4], data/moves.ts:13936). It reaches
            # runMoveEffects only on a landed hit: accuracy passed, no Protect, no natural immunity (a Ghost target, -immune
            # after the roll) and no Wonder Guard (`hit` and `immune` above). Against a Substitute the Gen 3 view's
            # onTryPrimaryHit ignores move.infiltrates, getDamage returns undefined and it prints -fail|USER and returns null
            # (data/mods/gen4/moves.ts:1309-1318): no heal and no Substitute damage, kept apart from the helper's `failed`,
            # which is only the full-HP failure (-fail|TARGET|heal, sim/battle-actions.ts:1261-1266). Otherwise
            # floor(baseMaxhp / 4) (:1268-1269), capped at the missing HP (sim/pokemon.ts heal; sim/battle.ts:2294-2335):
            # -heal|TARGET|hp/max. The heal is no damage and no DamagingHit (no -damage, no Counter record above, no contact
            # ability, Color Change or Revenge record below: each needs dealt > 0), but it IS a Hit: the target's Hit event
            # runs after a successful heal (sim/battle-actions.ts:1342), so a Focus Punch holder still loses focus; the
            # full-HP failure `continue`s before that event (:1266), so _w15_no_hit removes it from focus_punch.hit below.
            _w15_landed=acts & hit & ~immune
            _w15_heal=random_power.present_heal(_w15.heal,_active(work.hp,work,foe),_active(work.max_hp,work,foe),
                landed=_w15_landed,substitute=_active(work.substitute_hp,work,foe)>0)
            work=work._replace(hp=_set_active(work.hp,work,foe,_active(work.hp,work,foe)+_w15_heal.amount))
            _w15_no_hit=_w15_heal.failed
            if _device_public is not None:
                # The -heal line is an action-phase HP line, as Giga Drain's below (device_public.hp_line, HP_ACTION).
                device_public.hp_line(_device_public,work,foe,_w15_heal.amount>0,source_class=device_public.HP_ACTION)
                device_public.observe(_device_public,work,acts)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w15.heal)
        if table.power_markers is not None:
            # Rage (runMoveEffects, sim/battle-actions.ts:1341-1343, then the self step): this hit's Hit event on a holding
            # target, then Rage's own volatile on its user. A Status move, a Substitute hit and Present's full-HP failure run
            # no Hit event; Present's heal does. The user gets Rage whenever the hit was not `false`: a Substitute hit and a KO
            # included, a miss, Protect or an immunity not. The lifecycle tape has no owner for either line: UNKNOWN.
            _rage_landed=acts & hit & ~immune
            _rage_attack=~(table.combat.status_move[move] if table.combat is not None else ((table.power[move]<=0) & ~_w06_release))
            work,_rage_raised=_rage_hit(work,table,foe,_rage_landed & _rage_attack & ~_w15_no_hit & ~hits_sub,
                _device_public=_device_public)
            _rage=power_markers.set_rage(table.power_markers,_active(work.volatile,work,side),move,
                landed=_rage_landed & (_active(work.hp,work,side)>0))
            work=work._replace(volatile=_set_active(work.volatile,work,side,_rage.volatile))
            if _device_public is not None:device_public.rage_start(_device_public,work,side,_rage.started)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                _rage_raised | _rage.started | (acts & table.power_markers.rage[move]))
        if table.damage_moves is not None:
            # Giga Drain (drain [1,2]) heals the user from the damage dealt, also through a
            # Substitute; at full HP the heal is silent. Liquid Ooze (gen4 abilities.ts, the target's
            # onSourceTryHeal) instead damages the drainer by the same amount, even at full HP, and
            # an Ooze KO faints the drainer first (instafaint).
            _drain_den=table.damage_moves.drain_den[move]
            _ooze_exempt=jnp.zeros_like(acts)
            if table.gated_moves is not None:
                # Gen 3 batch W12 (M11b.R1): Dream Eater drains [1, 2] (data/moves.ts:4265) through this same path, and the
                # gen4 Liquid Ooze reverses a drain only when `this.activeMove?.id !== 'dreameater'`
                # (data/mods/gen4/abilities.ts:274-283): Dream Eater heals normally; every other drain keeps the reversal.
                _drain_den=gated.drain_den(table.gated_moves,move,_drain_den)
                _ooze_exempt=gated.liquid_ooze_exempt(table.gated_moves,move)
            _drained=acts & hit & ~immune & (dealt>0) & (_drain_den>0)
            _ooze=_drained & table.damage_moves.liquid_ooze[_active(work.ability,work,foe)] & ~_ooze_exempt
            _drain=special_hits.drain_amount(dealt,hits_sub)
            _drain_old=_active(work.hp,work,side)
            _drain_new=jnp.where(_ooze,jnp.maximum(0,_drain_old-_drain),
                jnp.minimum(_active(work.max_hp,work,side),_drain_old+_drain))
            work=work._replace(hp=_set_active(work.hp,work,side,jnp.where(_drained,_drain_new,_drain_old)))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_drained)
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,_ooze)
                device_public.hp_line(_device_public,work,side,_drained & (_drain_new!=_drain_old),
                    source_class=device_public.HP_ACTION)
        if _direct_hit_context is not None and _direct_hit_registered:
            _sub_damage_write=substitute_damage_callbacks.Write(power,hit,immune,_risk_protected,
                enduring[rows,foe],bypass_sub,_risk_absorbed,critical,num,den,sub_hp,
                _active(work.substitute_hp,work,foe),dealt,damage,hp,foe_hp)
            _public_trace=substitute_damage_callbacks.record(_public_trace,_sub_damage_pending,_sub_damage_write)
        if _direct_hit_context is not None:
            _direct_write=direct_hit_controls.HitWrite(power,critical,hit,immune,num,den,hits_sub,
                _risk_protected,enduring[rows,foe],hp,foe_hp,_active(work.max_hp,work,foe))
            if _lifecycle_trace:
                _public_trace=self_destruct_callbacks.target_write(_public_trace,_self_destruct_pending,_direct_write,secondary=acts & hit & ~immune)
            if _direct_hit_registered:
                _public_trace=direct_hit_controls.record_registered_direct_hit_controls_device(
                    _public_trace,side,work.active[rows,side],work.active[rows,foe],move,
                    _direct_write,_direct_hit_context,eligible=_direct_requested & (_direct_write.new_hp!=0) & ~no_damage_callbacks.scheduled(_no_damage_pending,_direct_write))
                _public_trace,_direct_ko_pending=direct_ko_callbacks.prepare_controls_device(
                    _public_trace,_direct_ticket,side,work.active[rows,side],work.active[rows,foe],move,
                    _direct_write,_direct_hit_context,_direct_ko_actor_before,_direct_ko_party_before,
                    eligible=_direct_requested,actor_happiness=_active(work.happiness,work,side),
                    recoil_before=(recoil_callbacks.KOBefore(_recoil_context,caller_move,_active(work.ability,work,side),
                        _active(work.max_hp,work,side),_active(work.status,work,side),jnp.full_like(move,-1))if _recoil_context is not None else None))
            else:
                _public_trace=direct_hit_controls.record_direct_hit_controls_device(
                    _public_trace,side,work.active[rows,side],work.active[rows,foe],move,
                    _direct_write,_direct_hit_context.data,
                    eligible=acts & ((power>0)|direct_hit_controls.fixed_level_move_device(_direct_hit_context.data,move)))
        if _public_trace is not None:
            _public_trace = public_callbacks.condition(_public_trace,foe,work.active[rows,foe],
                foe_hp,_active(work.max_hp,work,foe),_active(work.status,work,foe),
                eligible=acts & hit & ~hits_sub & (dealt>0))
        if _direct_hit_context is not None and _direct_hit_registered:
            _public_trace=execution_accounting.capture_direct_hit_write(_public_trace,_direct_ticket,
                side,work.active[rows,side],work.active[rows,foe],move,_direct_write,
                requested=_direct_requested & (_direct_write.new_hp!=0) & ~no_damage_callbacks.scheduled(_no_damage_pending,_direct_write),data=_direct_hit_context.data)
        # Gen 3 batch W05 (WIRE-RULINGS M01.R2): the lanes whose move runs the W05 hit loop below: a multihit member
        # (multihit.hits != 0) or a per-hit contact row (Double Kick, multihit.PER_HIT_CONTACT_ROWS). Every other move,
        # Bonemerang included, keeps the single-hit / second-hit path unchanged. The hit loop needs damage_moves.hits.
        _w05_move=jnp.zeros_like(acts)
        if table.multihit is not None and table.damage_moves is not None:
            # Gen 3 batch W17: Beat Up runs the same loop; its count is its frozen hitters, never the count draw.
            _w05_move=(table.multihit.hits[move]!=0) | table.multihit.contact_per_hit[move] | _beat_up
        # Gen 3 batch W21 (I4.R4): the real HP the target lost to this move, over all its hits, for Shell Bell.
        _w21_total=jnp.where(acts & hit & ~immune & ~hits_sub,dealt,0)

        def _w21_kings_rock(work,h,ran,sub_h):
            """Gen 3 batch W21 (I4.R2, X22): King's Rock's own 10% flinch secondary of hit `h` (1-based, static), pushed
            last, so after the move's own secondaries. Its roll is this hit's column of the acting side's held_extra row,
            never the move's secondary roll. Flinch is private: no line is written. Returns (work, flinched)."""
            if table.held_extra is None or table.secondary is None:return work,jnp.zeros_like(acts)
            _ability=_active(work.ability,work,foe);_bits=_active(work.volatile,work,foe)
            _flinched=held_rules.kings_rock_event(table.held_extra,_w21_rock_item,move,held_rules.kings_rock_roll(h,_w21_row),
                serene_grace=table.secondary.grace[_active(work.ability,work,side)],eligible=ran,
                target_alive=_active(work.hp,work,foe)>0,shield_dust=table.secondary.dust[_ability],substitute_hit=sub_h,
                inner_focus=table.secondary.inner_focus[_ability],focus_punch=(_bits & FOCUS_PUNCH)!=0,
                bide_release=_w06_release).flinched
            return work._replace(volatile=_set_active(work.volatile,work,foe,
                jnp.where(_flinched,_bits | jnp.uint32(FLINCH),_bits))),_flinched

        if _w17 is not None:
            # Gen 3 batch W17 (M11d.R3): Fury Cutter's volatile. getDamage ran (a Substitute hit included): it starts at 1.
            # onHit ran (not on a Substitute hit; a KO still runs it): it doubles, up to 16, and lasts 2 again.
            _fury_ran=acts & hit & ~immune
            _fury=special_damage.fury_cutter_use(_w17,move,_active(work.fury_cutter_mult,work,side),
                _active(work.fury_cutter_turns,work,side),damage_calculated=_fury_ran,on_hit=_fury_ran & ~hits_sub)
            work=work._replace(fury_cutter_mult=_set_active(work.fury_cutter_mult,work,side,_fury.multiplier),
                fury_cutter_turns=_set_active(work.fury_cutter_turns,work,side,_fury.turns))
            # High Jump Kick / Jump Kick (M11d.R5, R6): a kick that reached tryMoveHit and did not land (a miss, Protect or
            # Wonder Guard) damages its user, unless the target is immune to Fighting. The cap is half the TARGET's max HP.
            _crash_hp=_active(work.hp,work,side)
            _w17_crash=special_damage.crash_event(_crash_hp,
                special_damage.crash_damage(_crash_full,_active(work.max_hp,work,foe)),
                applies=special_damage.crash_applies(_w17,move,reached_try_move_hit=acts & (hp>0),landed=hit & ~immune,
                    resolved_fighting_immune=_kick_immune))
            # Gen 3 batch W06 + W17 + W21 (WIRE-RULINGS M03.R7, R9; I4.R1/R5; X25): Focus Band's crash roll (column 14,
            # holder's own row) runs at priority -40 on the Move-effect crash Damage event, before Bide's -101 handler.
            _w21_crash_band=jnp.zeros_like(_w17_crash.applies)
            if table.held_extra is not None:
                _w21_crash_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),_crash_hp,
                    _w17_crash.amount,held_rules.focus_band_crash_roll(held_extra_draws[rows,side]),
                    enduring=enduring[rows,side],eligible=_w17_crash.applies).activated
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_crash_band)
            work=_lock_kick_crash(work,side,table,_w17_crash,focus_band=_w21_crash_band,user_hp=_crash_hp)
            _crash_new=jnp.where(_w17_crash.applies,
                jnp.maximum(_w21_crash_band.astype(_crash_hp.dtype),_crash_hp-_w17_crash.amount),_crash_hp)
            work=work._replace(hp=_set_active(work.hp,work,side,_crash_new))
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,_w17_crash.applies & ~(_w21_crash_band & (_crash_hp==1)),
                    source_class=device_public.HP_ACTION)
        if table.damage_moves is not None:
            # Bonemerang (data/moves.ts multihit:2; design R.2). Gen 3's tryMoveHit (data/mods/gen3/scripts.ts)
            # rolls accuracy once, then hits while `i < hits && target.hp && pokemon.hp`: a first-hit KO ends the
            # move. Each hit is a full moveHit: the Substitute check (gen4 substitute onTryPrimaryHit), its own
            # crit and damage roll (above), Endure. When the first hit breaks the Substitute the second hits the
            # Pokemon (gen4's substitutebroken volatile has no handler). Counter/Mirror Coat's onDamage records
            # every hit that reaches the Pokemon, so the last one wins; Endure's 0 at 1 HP stops the Damage event
            # before it (runEvent breaks on a falsy relay), keeping the earlier record. B2 sees one -damage line per
            # hit and a -hitcount (no tracker reads it). Downstream (Focus Punch, the end-of-move Color Change for a
            # hit 2 that is the first to reach the Pokemon, the faint cancellation) reads the final hit, which reaches
            # the Pokemon exactly when either hit did.
            # Gen 3 batch W05: the multi-hit members and Double Kick run the W05 hit loop below; this keeps Bonemerang.
            _second=(acts & hit & ~immune & (table.damage_moves.hits[move]>1) & ~_w05_move
                & (_active(work.hp,work,foe)>0) & (_active(work.hp,work,side)>0))
            # Gen 3 batch W21: hit 1's King's Rock on a move that goes on to a second hit; a move that stops after hit 1
            # takes it at the post-move secondaries below, which then read hit 1's column.
            work,_w21_flinch=_w21_kings_rock(work,1,_second,hits_sub)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_flinch)
            # DamagingHit runs after each hit (sim/battle-actions.ts spreadMoveHit): Color Change retypes a target
            # that hit 1 damaged and left standing, before hit 2's getDamage reads the type (Kecleon after Rock Slide:
            # Ground hit 1 is 2x, hit 2 against the new Ground type 1x). A later end-of-move call then finds it done.
            if table.secondary is not None:
                _types1=_active(work.types,work,foe)
                work=secondaries.apply_color_change(work,side,typ,table.secondary,
                    eligible=_second & ~hits_sub & (dealt>0),_device_public=_device_public)
                damage2=jnp.where(jnp.any(_active(work.types,work,foe)!=_types1,axis=1),damage2_cc,damage2)
            _hp1=_active(work.hp,work,foe);_sub1=_active(work.substitute_hp,work,foe)
            _sub2=(_sub1>0) & ~bypass_sub
            _capacity2=jnp.where(_sub2,_sub1,jnp.where(enduring[rows,foe],jnp.maximum(0,_hp1-1),_hp1))
            if table.held_extra is not None:
                # Gen 3 batch W21: Focus Band on hit 2, its own column and the CURRENT item and HP.
                _w21_band2=held_rules.focus_band_event(table.held_extra,_active(work.item,work,foe),_hp1,damage2,
                    held_rules.focus_band_roll(2,_w21_row),enduring=enduring[rows,foe],substitute_hit=_sub2,
                    eligible=_second).activated
                _capacity2=jnp.where(_w21_band2,held_rules.capacity(_hp1,focus_band=True),_capacity2)
            _dealt2=jnp.where(_second,jnp.minimum(_capacity2,damage2),0)
            _foe_hp2=_hp1-jnp.where(_sub2,0,_dealt2)
            work=work._replace(hp=_set_active(work.hp,work,foe,_foe_hp2),
                substitute_hp=_set_active(work.substitute_hp,work,foe,_sub1-jnp.where(_sub2,_dealt2,0)))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_second)
            if _device_public is not None:
                device_public.damage(_device_public,work,side,jnp.where(_sub2,0,_dealt2),jnp.where(_sub2,0,_dealt2),_second)
                device_public.negative_hp_line(_device_public,work,foe,_second & ~_sub2 & (_dealt2>0),source_class=device_public.negative_items.HP_ACTION)
                device_public.observe(_device_public,work,_second)
            _taken2=_second & ~_sub2 & (_dealt2>0)
            if table.locked_moves is not None:
                # Gen 3 batch W06 (M03.R4): Bonemerang's second hit is its own Damage event on a Bide holder.
                work=_lock_put(work,foe,locks.bide_accumulate(table.locked_moves,active_lock(work,foe),damage=_dealt2,
                    source=work.active[rows,side],landed=_taken2))
            _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_taken2,_dealt2,_taken_amount[rows,foe]))
            _taken_kind=_taken_kind.at[rows,foe].set(jnp.where(_taken2,
                jnp.where(physical | table.damage_moves.hidden_power[move],1,2),_taken_kind[rows,foe]))
            dealt=jnp.where(_second,_dealt2,dealt)
            hits_sub=jnp.where(_second,_sub2,hits_sub)
            foe_hp=jnp.where(_second,_foe_hp2,foe_hp)
            if table.power_markers is not None:   # Rage: Bonemerang's second hit is its own Hit event
                work,_=_rage_hit(work,table,foe,_second & ~_sub2,_device_public=_device_public)
            _w21_total=_w21_total+jnp.where(_second & ~_sub2,_dealt2,0)
            work,_w21_flinch=_w21_kings_rock(work,2,_second,_sub2)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_flinch)
        # Gen 3 batch W05 (amendment): Twineedle's 20% psn row now lives in secondary.EFFECTS (equal to
        # multihit.SECONDARY_ROWS, data/moves.ts:20153-20156); the per-hit Twineedle secondary below reads table.secondary,
        # and the post-move secondaries.apply excludes W05 lanes.
        _w05_total_damage=jnp.zeros_like(dealt)
        _w05_hit_count=jnp.zeros_like(dealt)
        if table.multihit is not None and table.damage_moves is not None:
            # Gen 3 batch W05 (WIRE-RULINGS M01.R2-R4, X7.10, X22; the multihit module's per-hit loop contract): Gen 3's
            # tryMoveHit loop (data/mods/gen3/scripts.ts:412-476). Accuracy, Protect, TryHit and the immunity ran once
            # above; hit 1's crit/damage (draws[s][4], draws[s][5]), Substitute / Endure capacity, Counter record and
            # damage reveal ran above as for any move. Per hit, in order: [hits 2+] the loop guard (target HP, user HP,
            # user sleep unless the source is sleep-usable, the previous hit ran; scripts.ts:431-432) BEFORE Triple Kick's
            # re-rolled accuracy (:436-462, multihit cols 9/10); crit and damage (hit 2 effect[s][0/1], hit h>=3 multihit
            # cols 2h-5/2h-4) with this hit's BasePower chain, modifiers, statuses and types; Substitute / Endure capacity
            # / Focus Band (W21, held_extra col 5+h); then for every hit: Twineedle's secondary after ModifySecondaries
            # (sim/battle-actions.ts:1396-1411; hit 1 secondary[s], hit 2 multihit col 11), DamagingHit (contact
            # abilities: hit 1 phazing[s] / effect[s][2], hit h multihit cols 10+h / 14+h; Color Change), and the Update
            # (scripts.ts:472; the existing Lum and infatuation Update handlers, _w05_update). A Substitute hit does not stop the loop
            # (moveHit returns undefined, sim/battle-actions.ts:1430-1436). Counter / Mirror Coat keep the LAST hit that
            # reached the Pokemon (:470, :486); `_w05_total_damage` sums the real damage (totalDamage, :471; Shell Bell
            # reads it, W21); dealt / hits_sub / foe_hp end as the last hit's, as Bonemerang's do. Recoil, the
            # post-move Update and the rest of the move run once after the loop. Every W05 lane is UNKNOWN on the
            # lifecycle tape (no per-hit owner; fail closed).
            if table.held_extra is None:
                raise ValueError('W05: MoveTable.multihit requires MoveTable.held_extra (Triple Kick later accuracy)')
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & _w05_move)
            _w05_rows=multihit_draws[rows,side]
            _w05_effect=effect_draws[rows,side]
            _w05_ran=acts & hit & ~immune & _w05_move
            _w05_count=multihit_rules.hit_count(table.multihit,move,_w05_rows[:,multihit_rules.COUNT_COLUMN],
                default=table.damage_moves.hits[move])
            _w05_count=jnp.where(_beat_up,_beat_up_count,_w05_count)
            _w05_total_damage=jnp.where(_w05_ran & ~hits_sub,dealt,0)
            _w05_hit_count=_w05_ran.astype(dealt.dtype)

            def _w05_after_hit(work,h,ran,dealt_h,sub_h):
                """Steps 5-8 of hit `h` (1-based, static): secondary, DamagingHit (contact, Color Change), Update.

                Gen 3 batch W05 on W13 (design ruling Q5): each status-writing call here has its own Nightmare snapshot
                and sync, K's W13 convention (a status change at that site ends Nightmare on that slot), so a per-hit
                status write is synchronised at its own hit: (a) the Twineedle secondary (secondaries.apply: its status,
                Synchronize reflection and status-berry cures) and (b) the contact event (secondaries.apply_contact:
                Static, Poison Point, Flame Body, Effect Spore's sleep, their reflections and berry cures). Color Change
                writes no status. The Update (_w05_update -> _lum_update) already synchronises Lum's cure itself."""
                if table.secondary is not None:
                    if h<=2:
                        # The per-hit event selector: `_ev.drawn` is the chance witness (the simulator draws this hit's
                        # random(100)); `_ev.reaches_target` (drawn, no Substitute took the hit) gates the application.
                        _ev=multihit_rules.secondary_event(table.multihit,move,h,ran,sub_h,secondary_draws[rows,side],
                            _w05_rows,shield_dust=table.secondary.dust[_active(work.ability,work,foe)])
                        _nightmare_before=work   # Gen 3 batch W05 (Q5 site a): Twineedle's per-hit poison and its cures
                        work=secondaries.apply(work,side,move,_ev.roll,table.secondary,eligible=_ev.reaches_target,
                            effective_weather=effective_weather,substitute_hit=sub_h,item_table=table.items,
                            _device_public=_device_public)
                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
                    # Gen 3 batch W21: King's Rock after the move's own secondary (Twineedle is not on its list; Beat Up
                    # hit 6 reads column 5). The lane is already UNKNOWN on the lifecycle tape.
                    work,_=_w21_kings_rock(work,h,ran,sub_h)
                    if h<=multihit_rules.MAX_HITS:   # W17: hit 6 is Beat Up's only; it is no contact move and has no column
                        _ce=multihit_rules.contact_event(table.multihit,move,h,ran,dealt_h,sub_h,phazing_draws[rows,side],
                            _w05_effect,_w05_rows)
                        _nightmare_before=work   # Gen 3 batch W05 (Q5 site b): a per-hit contact status, an Effect Spore sleep included
                        work=secondaries.apply_contact(work,side,move,_ce.roll,table.secondary,eligible=_ce.eligible,
                            item_table=table.items,_device_public=_device_public,sleep_roll=_ce.sleep_roll,
                            infatuation_table=table.infatuation)
                        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
                    work=secondaries.apply_color_change(work,side,typ,table.secondary,
                        eligible=ran & ~sub_h & (dealt_h>0),_device_public=_device_public)
                return _w05_update(work,table,ran,_device_public=_device_public)

            work=_w05_after_hit(work,1,_w05_ran,dealt,hits_sub)
            _w05_running=_w05_ran
            # Gen 3 batch W17: a table with Beat Up runs a sixth iteration, on Beat Up lanes only (every W05 count is <= 5).
            _w05_last=multihit_rules.MAX_HITS if _w17 is None else multihit_rules.MAX_ROLL_HIT
            for _w05_h in range(2,_w05_last+1):
                _w05_run=multihit_rules.next_hit(_w05_h,_w05_count,_w05_running,target_hp=_active(work.hp,work,foe),
                    user_hp=_active(work.hp,work,side),user_asleep=_active(work.status,work,side)==m.SLP,
                    sleep_usable=sleep_usable,last=_w05_last)
                if _w05_h>multihit_rules.MAX_HITS:_w05_run&=_beat_up
                if _w05_h<=3:
                    # Gen 3 batch W11 (X11): Lock-On / Mind Reader's sure hit is the SAME (holder, locked target) pair value
                    # hit 1 read (_w11_sure; neither active can change inside the loop), so a covered later hit reads no
                    # draw. Foresight is read from the target's volatile bit at this hit.
                    _w05_run&=multihit_rules.later_hit_accuracy(table.multihit,move,_w05_h,accuracy,
                        _active(work.boosts,work,side)[:,5],_active(work.boosts,work,foe)[:,6],_w05_rows,
                        held_table=table.held_extra,target_item=_active(work.item,work,foe),
                        foresight=(_active(work.volatile,work,foe) & jnp.uint32(_W05_FORESIGHT))!=0,
                        sure_hit=_w11_sure,hustle=hustle_accuracy,compound_eyes=compound_eyes,sand_veil=sand_veil)
                _w05_as=_active(work.stats,work,side);_w05_ds=_active(work.stats,work,foe)
                _w05_ab=_active(work.boosts,work,side);_w05_db=_active(work.boosts,work,foe)
                _w05_power=multihit_rules.hit_power(table.multihit,move,_w05_h,_w05_power0)
                _w05_an,_w05_ad=(1,1);_w05_dn,_w05_dd=(1,1)
                if table.items is not None:
                    _w05_an,_w05_ad=held.attack_modifier(table.items,_active(work.item,work,side),
                        _active(work.species,work,side),physical,move_type=typ)
                    # Gen 3 batch W22 x W05: every hit runs its own getDamage, so Metal Powder is read per hit from the
                    # target's CURRENT item and transformed flag.
                    _w05_dn,_w05_dd=held.defense_modifier(table.items,_active(work.item,work,foe),
                        _active(work.species,work,foe),physical,transformed=work.transformed[rows,foe])
                if table.combat is not None:
                    _w05_power=traits.base_power(table.combat,_active(work.ability,work,foe),typ,_w05_power,
                        attacker_ability=_active(work.ability,work,side),hp=_active(work.hp,work,side),
                        max_hp=_active(work.max_hp,work,side),marker_q=_w14_marker_q)
                    _w05_an,_w05_ad=traits.attack_modifier(table.combat,_active(work.ability,work,side),
                        _active(work.status,work,side),physical,item_num=_w05_an,item_den=_w05_ad,
                        foe_ability=_active(work.ability,work,foe),foe_hp=_active(work.hp,work,foe))
                    _w05_dn,_w05_dd=traits.defense_modifier(table.combat,_active(work.ability,work,foe),
                        _active(work.status,work,foe),physical,item_num=_w05_dn,item_den=_w05_dd)
                elif _w14_marker_q is not None:
                    # Gen 3 batch W14 on W05: as hit 1 without the combat table (the stand-alone single modify).
                    _w05_power=power_markers.apply_base_power(_w05_power,_w14_marker_q)
                # getDamage reads the target's CURRENT types (a Color Change on an earlier hit; sim/battle-actions.ts).
                _w05_types=_active(work.types,work,foe)
                _w05_num=table.type_num[typ,_w05_types[:,0]]*table.type_num[typ,_w05_types[:,1]]
                _w05_den=table.type_den[typ,_w05_types[:,0]]*table.type_den[typ,_w05_types[:,1]]
                if table.markers is not None:
                    # Gen 3 batch W11 (M09a.R4, X2): the same resolved effectiveness as hit 1, on this hit's types: an
                    # identified Ghost takes every Normal / Fighting hit (`immune` below reads this product).
                    _w05_num,_w05_den=marker_rules.effectiveness(table.markers,table.type_num,table.type_den,typ,
                        _w05_types,_active(work.volatile,work,foe))
                _w05_crit_roll,_w05_damage_roll=multihit_rules.hit_rolls(_w05_h,chance,_w05_effect,_w05_rows)
                _w05_crit=_w05_crit_roll==0
                if table.critical is not None:
                    # Gen 3 batch W18 x W05: hit h at the full ratio of the attacker as it stands at this hit; its own
                    # 16-way roll (multihit.hit_rolls) at ratios 1, 2, 3, 5 and crit_third[s][h-1] at ratio 4.
                    _w05_crit=crits.is_critical(table.critical,move,_active(work.ability,work,foe),_w05_crit_roll,
                        third=crit_third_draws[rows,side,_w05_h-1],**_crit_holder(work,side))
                _w05_damage=m.gen3_damage(level=_active(work.level,work,side),power=_w05_power,
                    attack=jnp.where(physical,_w05_as[:,1],_w05_as[:,3]),
                    defense=jnp.where(physical,_w05_ds[:,2],_w05_ds[:,4]),
                    attack_stage=jnp.where(physical,_w05_ab[:,0],_w05_ab[:,2]),
                    defense_stage=jnp.where(physical,_w05_db[:,1],_w05_db[:,3]),
                    physical=physical,critical=_w05_crit,halve_defense=explodes & physical,hustle=hustle,
                    attack_num=_w05_an,attack_den=_w05_ad,defense_num=_w05_dn,defense_den=_w05_dd,
                    weather_num=weather_num,weather_den=weather_den,phase1_num=phase1_num,phase1_den=phase1_den,
                    stab=jnp.any(own_types==typ[:,None],axis=1) & (typ!=0),typeless=typ==0,
                    burned=_active(work.status,work,side)==m.BRN,guts=guts,
                    final_num=_w07_final_num,final_den=_w07_final_den,
                    effectiveness_num=_w05_num,effectiveness_den=_w05_den,immune=_w05_num==0,
                    roll=85+_w05_damage_roll,screen=_w04_screen)
                if _w17 is not None:
                    # Gen 3 batch W17: hit h is the h-th frozen hitter's own getDamage, with this hit's crit and damage rolls.
                    _w05_damage=jnp.where(_beat_up,special_damage.beat_up_hit_damage(level=_active(work.level,work,side),
                        attack=_beat_up_attack[:,_w05_h-1],defense=_beat_up_defense,critical=_w05_crit,
                        roll=85+_w05_damage_roll,phase1_num=phase1_num,phase1_den=phase1_den,screen=_w04_screen),_w05_damage)
                _w05_hp=_active(work.hp,work,foe);_w05_sub=_active(work.substitute_hp,work,foe)
                _w05_hits_sub=(_w05_sub>0) & ~bypass_sub
                _w05_capacity=jnp.where(_w05_hits_sub,_w05_sub,
                    jnp.where(enduring[rows,foe],jnp.maximum(0,_w05_hp-1),_w05_hp))
                # Gen 3 batch W21 (X22): Focus Band per hit, column 5+h, with the CURRENT item and HP (X18).
                _w21_band_h=held_rules.focus_band_event(table.held_extra,_active(work.item,work,foe),_w05_hp,_w05_damage,
                    held_rules.focus_band_roll(_w05_h,_w21_row),enduring=enduring[rows,foe],substitute_hit=_w05_hits_sub,
                    eligible=_w05_run & ((_w05_num!=0) | _beat_up)).activated
                _w05_capacity=jnp.where(_w21_band_h,held_rules.capacity(_w05_hp,focus_band=True),_w05_capacity)
                _w05_dealt=jnp.where(_w05_run,jnp.minimum(_w05_capacity,_w05_damage),0)
                _w05_foe_hp=_w05_hp-jnp.where(_w05_hits_sub,0,_w05_dealt)
                work=work._replace(hp=_set_active(work.hp,work,foe,_w05_foe_hp),
                    substitute_hp=_set_active(work.substitute_hp,work,foe,_w05_sub-jnp.where(_w05_hits_sub,_w05_dealt,0)))
                if _device_public is not None:
                    device_public.damage(_device_public,work,side,jnp.where(_w05_hits_sub,0,_w05_dealt),
                        jnp.where(_w05_hits_sub,0,_w05_dealt),_w05_run)
                    device_public.negative_hp_line(_device_public,work,foe,_w05_run & ~_w05_hits_sub & (_w05_dealt>0),
                        source_class=device_public.negative_items.HP_ACTION)
                    device_public.observe(_device_public,work,_w05_run)
                _w05_taken=_w05_run & ~_w05_hits_sub & (_w05_dealt>0)
                if table.locked_moves is not None:
                    # Gen 3 batch W06 on W05 (M03.R4 x M01.R3): each hit 2+ is its own Damage event on a Bide holder, so
                    # it adds its own relay (hit 1 was added at the shared damage site). A hit the Substitute took adds
                    # nothing; the hits after it breaks do.
                    work=_lock_put(work,foe,locks.bide_accumulate(table.locked_moves,active_lock(work,foe),
                        damage=_w05_dealt,source=work.active[rows,side],landed=_w05_taken))
                _taken_amount=_taken_amount.at[rows,foe].set(jnp.where(_w05_taken,_w05_dealt,_taken_amount[rows,foe]))
                _taken_kind=_taken_kind.at[rows,foe].set(jnp.where(_w05_taken,
                    jnp.where(physical | table.damage_moves.hidden_power[move],1,2),_taken_kind[rows,foe]))
                dealt=jnp.where(_w05_run,_w05_dealt,dealt)
                hits_sub=jnp.where(_w05_run,_w05_hits_sub,hits_sub)
                foe_hp=jnp.where(_w05_run,_w05_foe_hp,foe_hp)
                _w05_total_damage=_w05_total_damage+jnp.where(_w05_run & ~_w05_hits_sub,_w05_dealt,0)
                _w05_hit_count=_w05_hit_count+_w05_run.astype(dealt.dtype)
                if table.power_markers is not None:   # Rage: hits 2+ (hit 1's Hit event ran above), before DamagingHit
                    work,_=_rage_hit(work,table,foe,_w05_run & ~_w05_hits_sub,_device_public=_device_public)
                work=_w05_after_hit(work,_w05_h,_w05_run,_w05_dealt,_w05_hits_sub)
                _w05_running=_w05_run
            _w21_total=jnp.where(_w05_move,_w05_total_damage,_w21_total)
        # Gen 3 batch W12: Revenge's record (gated.damaged_by_move / record_damage) from the LAST executed hit's `dealt` /
        # `hits_sub` (rewritten above by Bonemerang's second hit and by each W05 loop hit that ran): attackedBy's damage is
        # what the last hit returned (data/mods/gen3/scripts.ts:470, :478), 0 for a Substitute hit or Endure's 0 at 1 HP.
        # Never the W05 total (_w05_total_damage) and never Counter's record (_taken_*), which keeps an earlier hit.
        _w12_damaged=gated.record_damage(_w12_damaged,foe,gated.damaged_by_move(acts & hit & ~immune,hits_sub,dealt))
        if table.gated_moves is not None:
            # Gen 3 batch W12: Smelling Salts' onHit (data/moves.ts:17034-17036) cures a paralysed target the hit reached (a
            # Substitute hit nulls the target first, sim/battle-actions.ts:1123-1125, :1255) and that still has HP
            # (cureStatus, sim/pokemon.ts:1697-1705): after the damage, before the secondaries. -curestatus|T|par|[msg].
            # Paralysis only, so no sleep starts or ends here and W13's Nightmare has nothing to synchronise.
            _w12_status,_w12_counter,_w12_cured=gated.smelling_salts_cure(table.gated_moves,move,
                _active(work.status,work,foe),_active(work.status_counter,work,foe),
                landed=acts & hit & ~immune,hits_sub=hits_sub,target_hp=_active(work.hp,work,foe))
            work=work._replace(status=_set_active(work.status,work,foe,_w12_status),
                status_counter=_set_active(work.status_counter,work,foe,_w12_counter))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w12_cured)
            if _device_public is not None:device_public.observe(_device_public,work,_w12_cured)
        if table.focus_punch is not None:
            work=focusing.hit(work,side,move,table.focus_punch,eligible=acts & hit & ~immune & ~hits_sub & ~_w15_no_hit)
        # Gen 3 floors recoil from actual damage, including capped sub damage.
        recoil=jnp.where(is_struggle & (dealt>0),jnp.maximum(1,dealt//4),0)
        if table.damage_moves is not None:
            recoil=special_hits.recoil_damage(table.damage_moves,move,_active(work.ability,work,side),dealt)
        if _recoil_context is not None:
            _direct_ko_pending=recoil_callbacks.with_ko_amount(_direct_ko_pending,recoil)
            _recoil_captured=kernel_risks.CapturedDirectHit(_direct_hit_context,_direct_ticket,side,
                work.active[rows,side],work.active[rows,foe],move,_direct_write)
        if _lifecycle_trace:
            _literal_outcome=kernel_risks.Outcome(power,critical,hit,immune,num,den,_risk_absorbed,
                hits_sub,_risk_protected,enduring[rows,foe],recoil,explodes)
            if _direct_hit_context is not None and _direct_hit_registered:
                _public_trace=no_damage_callbacks.finish(_public_trace,_no_damage_pending,_direct_write,_literal_outcome,
                    _active(work.hp,work,side),_active(work.volatile,work,foe),_active(work.substitute_hp,work,foe),
                    _active(work.hidden_power_type,work,side),_active(work.hidden_power_power,work,side),
                    target_types=_active(work.types,work,foe),item=_active(work.item,work,foe),ability=_active(work.ability,work,foe))
            if _recoil_context is not None:
                # Open Site14 only after the actual no-damage Site10 pair. On
                # positive/KO paths finish above emits nothing: same boundary.
                _recoil_no_damage=no_damage_callbacks.Captured(_no_damage_pending,_direct_write,_active(work.hp,work,side),
                    _active(work.volatile,work,foe),_active(work.substitute_hp,work,foe),
                    _active(work.hidden_power_type,work,side),_active(work.hidden_power_power,work,side),
                    _active(work.types,work,foe),_active(work.item,work,foe),_active(work.ability,work,foe))
                _public_trace,_recoil_pending=recoil_callbacks.prepare_device(_public_trace,_recoil_captured,recoil,
                    _active(work.ability,work,side),_active(work.hp,work,side),_active(work.max_hp,work,side),
                    _active(work.status,work,side),_recoil_context,eligible=acts,target_ko=_direct_ko_pending,caller_move=caller_move,
                    no_damage=_recoil_no_damage,no_damage_outcome=_literal_outcome,
                    substitute_damage=substitute_damage_callbacks.Captured(_sub_damage_pending,_sub_damage_write))
            from . import engine_outcome_diagnostics as outcome_diagnostics
            _public_trace=outcome_diagnostics.record_on_tape(_public_trace,_literal_outcome,move,side,
                work.active[rows,side],work.active[rows,foe],eligible=acts,active=live)
            _public_trace=kernel_risks.outcome_on_tape(_public_trace,_literal_outcome,
                eligible=acts,active=live,captured_direct=(kernel_risks.CapturedDirectHit(
                    _direct_hit_context,_direct_ticket,side,work.active[rows,side],work.active[rows,foe],move,_direct_write)
                    if _direct_hit_context is not None and _direct_hit_registered else None),
                captured_substitute_damage=(substitute_damage_callbacks.Captured(_sub_damage_pending,_sub_damage_write)
                    if _direct_hit_context is not None and _direct_hit_registered else None),
                pending_recoil=_recoil_pending if _recoil_context is not None else None,
                pending_ko=_direct_ko_pending if _direct_hit_context is not None and _direct_hit_registered else None,
                captured_protect_block=_protect_block_capture,
                captured_no_damage=(no_damage_callbacks.Captured(_no_damage_pending,_direct_write,_active(work.hp,work,side),
                    _active(work.volatile,work,foe),_active(work.substitute_hp,work,foe),
                    _active(work.hidden_power_type,work,side),_active(work.hidden_power_power,work,side),
                    _active(work.types,work,foe),_active(work.item,work,foe),_active(work.ability,work,foe))
                    if _direct_hit_context is not None and _direct_hit_registered else None))
        if table.effects is not None:
            effects = table.effects
            # Protect/Endure fail if there is no queued move left (including
            # when the foe switched before move execution). A failed use or a
            # non-stalling turn lets the previous stall counter expire.
            # Gen 3 batch W27: the stall bookkeeping is the ORIGINAL actor's (_w27_actor; identical to `side` on every lane
            # that was not redirected). Protect / Endure are never snatchable or reflectable, so on a redirected lane `stall`
            # is False and only the actor's non-stalling reset below applies, to the actor, not to the snatcher / holder.
            stall = (acts & (effects.protect[move] | effects.endure[move])
                & (order == 0) & ~state.pending_residual & ~switches[rows,1-_w27_actor])
            count = jnp.where(state.pending_residual,saved_stall[rows,_w27_actor],_active(old_stall,work,_w27_actor))
            stall &= stall_success(count,chance[:,8])
            protected = protected.at[rows,_w27_actor].set(stall & effects.protect[move])
            enduring = enduring.at[rows,_w27_actor].set(stall & effects.endure[move])
            work = work._replace(protect_counter=_set_active(work.protect_counter,work,_w27_actor,
                jnp.where(stall,jnp.minimum(8,jnp.maximum(2,count*2)),
                          _active(work.protect_counter,work,_w27_actor))))
            if _device_public is not None:
                device_public.feature(_device_public,_w27_actor,work.active[rows,_w27_actor],'stall_counter',jnp.ones_like(move),stall,add=True)
                device_public.feature(_device_public,_w27_actor,work.active[rows,_w27_actor],'stall_counter',jnp.zeros_like(move),acts & ~stall)
            if _lifecycle_trace:
                _public_trace=protect_callbacks.finish(_public_trace,_protect_pending,work,stall,protected[rows,_w27_actor],acts&hit&~immune)
            # Self effects use the active actor, never the opposing target.
            hp = _active(work.hp, work, side)
            max_hp = _active(work.max_hp, work, side)
            if _device_public is not None:_device_self_effect_hp=hp
            sub_hp = _active(work.substitute_hp,work,side)
            creates_sub = (acts & effects.substitute[move] & (sub_hp == 0)
                & (max_hp > 1) & (hp * 4 > max_hp))
            if _lifecycle_trace:
                _public_trace,_rest_pending=self_move_callbacks.begin(_public_trace,work,side,move,_self_move_context,code=self_move_callbacks.REST_FAIL,eligible=acts&caller_acts,secondary=acts&hit&~immune,caller_move=caller_move)
                from . import engine_self_heal_callbacks as self_heal_callbacks
                _public_trace,_self_heal_pending=self_heal_callbacks.begin(_public_trace,work,side,move,
                    _direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,table,eligible=acts&caller_acts&(caller_move==move))
            if _substitute_context is not None:
                _substitute_old_hp=hp
                _substitute_requested=acts & effects.substitute[move]
                if _substitute_registered:
                    _public_trace,_substitute_ticket=execution_accounting.open_attempt(_public_trace,
                        execution_accounting.Site.SUBSTITUTE_SELF,side,active=_substitute_requested)
            cost = max_hp // 4
            hp -= jnp.where(creates_sub,cost,0)
            work = work._replace(substitute_hp=_set_active(work.substitute_hp,work,side,
                jnp.where(creates_sub,cost,sub_hp)))
            # Fidelity M2: the Substitute condition's onStart (data/moves.ts:18343-18346; Gen 3 inherits it) ends the
            # user's partial trap: -end|X|Wrap|[partiallytrapped]|[silent].
            _sub_freed=creates_sub & (_active(work.partial_trap_counter,work,side)>0)
            work=work._replace(partial_trap_counter=_set_active(work.partial_trap_counter,work,side,
                jnp.where(_sub_freed,0,_active(work.partial_trap_counter,work,side))),
                partial_trap_source=_set_active(work.partial_trap_source,work,side,
                    jnp.where(_sub_freed,-1,_active(work.partial_trap_source,work,side))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_sub_freed)
            restored = jnp.minimum(max_hp,hp + max_hp // 2)
            hp = jnp.where(acts & effects.heal_half[move],restored,hp)
            heal_weather=work.weather
            if table.weather is not None:
                heal_weather=climate.effective(table.weather,work.weather,
                    work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])
            restored=jnp.minimum(max_hp,hp+weather_healing(max_hp,heal_weather))
            hp=jnp.where(acts & effects.weather_heal[move] & (hp>0),restored,hp)
            rest = (acts & effects.rest[move] & (hp < max_hp)
                    & (_active(work.status,work,side) != m.SLP))
            # Rest's onTry (data/moves.ts Rest) fails an Insomnia/Vital Spirit user after
            # its asleep and full-HP checks, with -fail [from] ability (revealed below).
            _rest_immune=jnp.zeros_like(rest)
            if table.secondary is not None:
                _rest_immune=rest & table.secondary.ability_immunity[_active(work.ability,work,side),m.SLP]
            rest &= ~_rest_immune
            if table.locked_moves is not None:
                # Gen 3 batch W06 (M03.R4, contract C5): Rest's onHit setStatus('slp') fails while any active holds Uproar
                # (onAnySetStatus, data/moves.ts:20260-20269); onHit returns before the heal, so neither HP nor status moves.
                _w06_rest_blocked=rest & locks.sleep_blocked(locks.holds_uproar(active_lock(work)))
                rest &= ~_w06_rest_blocked
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_rest_blocked)
            if _lifecycle_trace:
                _rest_write_ready=self_move_callbacks.rest_write_supported(_public_trace,_rest_pending,rest)
                _public_trace=status_callbacks.unknown(_public_trace,rest&~_rest_write_ready)
            hp = jnp.where(rest,max_hp,hp)
            _nightmare_before=work   # Gen 3 batch W13: Rest's new sleep (setStatus slp) ends Nightmare
            work = work._replace(hp=_set_active(work.hp,work,side,hp),
                status=_set_active(work.status,work,side,
                    jnp.where(rest,m.SLP,_active(work.status,work,side))),
                status_counter=_set_active(work.status_counter,work,side,
                    jnp.where(rest,3,_active(work.status_counter,work,side))),
                sleep_skipped=_set_active(work.sleep_skipped,work,side,
                    jnp.where(rest,0,_active(work.sleep_skipped,work,side))),
                rest_origin=_set_active(work.rest_origin,work,side,
                    jnp.where(rest,True,_active(work.rest_origin,work,side))))
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
            # Refresh (data/moves.ts:14924-14927) fails on no status, slp or frz; otherwise
            # cureStatus() clears par/brn/psn/tox with its toxic stage. Published by observe below.
            _refresh_status=_active(work.status,work,side)
            _refreshed=(acts & effects.refresh[move] & (_active(work.hp,work,side)>0)
                & ((_refresh_status==m.PAR)|(_refresh_status==m.BRN)|(_refresh_status==m.PSN)|(_refresh_status==m.TOX)))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_refreshed)
            work=work._replace(**{name:_set_active(getattr(work,name),work,side,jnp.where(_refreshed,
                jnp.zeros_like(_active(getattr(work,name),work,side)),_active(getattr(work,name),work,side)))
                for name in ("status","status_counter","sleep_skipped","rest_origin")})
            if _device_public is not None:
                # Successful self-heals and Substitute publish a condition
                # before residual items. Replace the pre-item HP snapshot at
                # that write, rather than retaining an earlier damaged HP.
                device_public.negative_hp_line(_device_public,work,side,
                    acts & (hp!=_device_self_effect_hp) & (effects.heal_half[move]
                        | effects.weather_heal[move] | effects.rest[move] | creates_sub),
                    source_class=device_public.HP_ACTION)
                device_public.observe(_device_public,work,acts,rest_side=side,rest_mask=rest)
                device_public.feature(_device_public,side,work.active[rows,side],'rest_sleep',jnp.ones_like(move),rest)
            if _device_public is not None:device_public.reveal_ability(_device_public,work,side,_rest_immune)
            if _lifecycle_trace:
                _public_trace,_rest_capture=self_move_callbacks.finish(_public_trace,_rest_pending,work)
                _public_trace,_self_heal_capture=self_heal_callbacks.finish(_public_trace,_self_heal_pending,work,heal_weather,acts&hit&~immune)
                _public_trace=kernel_risks.self_heal_on_tape(_public_trace,
                    acts & (effects.heal_half[move] | effects.weather_heal[move] | effects.rest[move]),active=live,captured=_self_heal_capture,captured_self_move=_rest_capture)
            if _substitute_context is not None:
                _substitute_write=substitute_callbacks.Write(_substitute_old_hp,_active(work.hp,work,side),
                    max_hp,_active(work.status,work,side),sub_hp,_active(work.substitute_hp,work,side))
                _public_trace=substitute_callbacks.record_device(_public_trace,side,work.active[rows,side],
                    move,_substitute_write,_substitute_context,eligible=_substitute_requested,caller_move=caller_move)
                if _substitute_registered:
                    _public_trace=execution_accounting.capture_substitute_write(_public_trace,_substitute_ticket,
                        side,work.active[rows,side],move,_substitute_write,requested=_substitute_requested)
            if _lifecycle_trace:
                _public_trace=kernel_risks.substitute_on_tape(_public_trace,acts & effects.substitute[move],active=live,
                    captured=(kernel_risks.CapturedSubstitute(_substitute_context,_substitute_ticket,
                        side,work.active[rows,side],move,_substitute_write)
                        if _substitute_context is not None and _substitute_registered else None))
            # Pain Split assigns HP rather than dealing ordinary damage or
            # healing through callbacks. Read the CURRENT opposing active
            # after switches/earlier moves; floor the shared average once,
            # then clamp independently to each mon's own maximum HP. Ghost
            # typing does not block it, but Protect and target Substitute do.
            target_hp=_active(work.hp,work,foe)
            split=(acts & hit & effects.pain_split[move] & (hp>0) & (target_hp>0)
                & (_active(work.substitute_hp,work,foe)==0))
            if _lifecycle_trace:
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.PAIN_SPLIT,
                    acts & hit & effects.pain_split[move],active=live)
            average=jnp.maximum(1,(hp+target_hp)//2)
            hp=jnp.where(split,jnp.minimum(max_hp,average),hp)
            target_hp=jnp.where(split,jnp.minimum(_active(work.max_hp,work,foe),average),target_hp)
            work=work._replace(hp=_set_active(work.hp,work,side,hp))
            work=work._replace(hp=_set_active(work.hp,work,foe,target_hp))
            if _device_public is not None:
                # Original Pain Split uses -sethp, excluded by damage totals.
                device_public.hp_line(_device_public,work,side,split,
                    source_class=device_public.HP_ACTION,record_damage=False)
                device_public.hp_line(_device_public,work,foe,split,
                    source_class=device_public.HP_ACTION,record_damage=False)
            boosts = _active(work.boosts,work,side)
            # Gen3 Belly Drum reads live HP after earlier moves, fails at
            # half HP or +6 Attack, and pays a floored direct HP cost. The
            # +12 boost reaches +6 even from -6; other stages are untouched.
            drum=(acts & effects.belly_drum[move] & (max_hp>1)
                & (hp*2>max_hp) & (boosts[:,0]<6))
            if _lifecycle_trace:
                from . import engine_belly_drum_callbacks as belly_callbacks
                _belly_pending=None
                if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.belly_drum is not None:
                    _public_trace,_belly_pending=belly_callbacks.begin(_public_trace,work,side,move,hp,boosts,
                        _direct_hit_context,effects,eligible=caller_acts & (caller_move==move))
            hp=hp-jnp.where(drum,max_hp//2,0)
            boosts=boosts.at[:,0].set(jnp.where(drum,6,boosts[:,0]))
            work=work._replace(hp=_set_active(work.hp,work,side,hp))
            if _device_public is not None and device_public.law_enabled(_device_public):
                # Set-posterior law (2, 3): Belly Drum's direct HP cost is an action-phase -damage line, so it replaces the
                # pre-item HP snapshot as B2 and the Python belief do (without it the turn's upkeep had no snapshot and the
                # absent-Leftovers / pinch-berry evidence was missed). Absent the law, the original behaviour is kept bitwise.
                device_public.negative_hp_line(_device_public,work,side,drum,source_class=device_public.negative_items.HP_ACTION)
            if _calm_mind_context is not None:
                _calm_mind_old_spa,_calm_mind_old_spd=boosts[:,2],boosts[:,3]
                _calm_mind_requested=caller_acts & (caller_move==_calm_mind_context.data.move_id)
                _public_trace,_calm_mind_ticket=execution_accounting.open_attempt(_public_trace,
                    execution_accounting.Site.CALM_MIND,side,active=_calm_mind_requested)
            if _swords_dance_context is not None:
                _swords_dance_old_atk=boosts[:,0]
                _swords_dance_requested=caller_acts & (caller_move==_swords_dance_context.data.move_id)
                _public_trace,_swords_dance_ticket=execution_accounting.open_attempt(_public_trace,
                    execution_accounting.Site.SWORDS_DANCE,side,active=_swords_dance_requested)
            if _lifecycle_trace:
                from . import engine_bulk_up_callbacks as bulk_up_callbacks
                _bulk_up_pending=None;_bulk_up_capture=None
                if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.bulk_up is not None:
                    _public_trace,_bulk_up_pending=bulk_up_callbacks.begin(_public_trace,work,side,move,boosts,
                        _direct_hit_context,effects,eligible=caller_acts)
            if _lifecycle_trace:
                from . import engine_self_boost_callbacks as self_boost_callbacks
                _public_trace,_self_boost_pending=self_boost_callbacks.begin(_public_trace,work,side,move,caller_move,boosts,
                    _direct_hit_context if _direct_hit_registered else None,effects,eligible=caller_acts)
            # Curse's table row is the non-Ghost form (gen4 onModifyMove, inherited by Gen 3).
            # A Ghost-type user takes the Ghost form (Gen 3 batch W13: residual_volatiles.curse_use below): keep its stages.
            _curse_ghost=(acts & effects.curse[move]
                & jnp.any(_active(work.types,work,side)==effects.ghost_type,axis=1))
            _curse_kept=boosts
            boosts = jnp.clip(boosts + jnp.where(acts[:,None],effects.self_boosts[move],0),-6,6)
            boosts = jnp.where(_curse_ghost[:,None],_curse_kept,boosts)
            if _lifecycle_trace:
                _public_trace,_self_boost_capture=self_boost_callbacks.finish(_public_trace,_self_boost_pending,boosts,acts&hit&~immune)
            if _lifecycle_trace:
                _public_trace,_bulk_up_capture=bulk_up_callbacks.finish(_public_trace,_bulk_up_pending,boosts,acts&hit&~immune)
            if _calm_mind_context is not None:
                _calm_mind_write=calm_mind_callbacks.Write(_calm_mind_old_spa,boosts[:,2],
                    _calm_mind_old_spd,boosts[:,3],acts & hit & ~immune)
                _public_trace=calm_mind_callbacks.record_device(_public_trace,_calm_mind_ticket,side,
                    work.active[rows,side],move,_calm_mind_write,_calm_mind_context,eligible=_calm_mind_requested)
            if _swords_dance_context is not None:
                _swords_dance_write=swords_dance_callbacks.Write(_swords_dance_old_atk,boosts[:,0],acts & hit & ~immune)
                _public_trace=swords_dance_callbacks.record_device(_public_trace,_swords_dance_ticket,side,
                    work.active[rows,side],move,_swords_dance_write,_swords_dance_context,eligible=_swords_dance_requested)
            if _lifecycle_trace:
                _public_trace=kernel_risks.self_boost_on_tape(_public_trace,
                    acts & jnp.any(effects.self_boosts[move]!=0,axis=1),active=live,
                    captured=(kernel_risks.CapturedCalmMind(_calm_mind_context,_calm_mind_ticket,
                        side,work.active[rows,side],move,_calm_mind_write)
                        if _calm_mind_context is not None else None),
                    captured_bulk_up=_bulk_up_capture,captured_self_boost=_self_boost_capture,
                    captured_swords=(kernel_risks.CapturedSwordsDance(_swords_dance_context,_swords_dance_ticket,
                        side,work.active[rows,side],move,_swords_dance_write)
                        if _swords_dance_context is not None else None))
            # These damaging moves lower their own SpA on a successful hit,
            # including Substitute/KO, but not miss, Protect, immunity or
            # absorption. Unlike target secondaries this is not Shield Dust
            # or Clear Body gated. White Herb handling remains a separate gap.
            drop = acts & hit & ~immune & effects.hit_spa_drop[move]
            if _lifecycle_trace:
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.HIT_SPA_DROP,
                    drop,active=live)
            boosts = boosts.at[:,2].set(jnp.where(drop,jnp.maximum(-6,boosts[:,2]-2),boosts[:,2]))
            # Superpower's self boosts: selfDrops runs after the hit (sim/battle-actions.ts:1117,
            # 1344-1350), on a Substitute hit and a KO too; same gate as the SpA drop. -6 is silent.
            boosts = jnp.clip(boosts + jnp.where((acts & hit & ~immune)[:,None],effects.hit_self_boosts[move],0),-6,6)
            work = work._replace(boosts=_set_active(work.boosts,work,side,boosts))
            # Fidelity M1: Hyper Beam's self volatileStatus mustrecharge (data/moves.ts hyperbeam) comes from the
            # same selfDrops: on a hit, a Substitute hit and a KO, never on a miss, Protect or an immunity.
            # Duration 2; -mustrecharge is published by public_move_state (0 -> 2).
            _recharge_set=acts & hit & ~immune & effects.recharge[move]
            work=work._replace(recharge_counter=_set_active(work.recharge_counter,work,side,
                jnp.where(_recharge_set,2,_active(work.recharge_counter,work,side))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_recharge_set)
            if _lifecycle_trace:
                _public_trace,_belly_capture=belly_callbacks.finish(_public_trace,_belly_pending,work,acts&hit&~immune)
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.BELLY_DRUM,
                    acts & effects.belly_drum[move],active=live,captured_belly_drum=_belly_capture)
            if _device_public is not None:_device_party_before=work
            _nightmare_before=work   # Gen 3 batch W13: Heal Bell's cureStatus of a sleeper ends Nightmare
            if _lifecycle_trace:
                from . import engine_heal_bell_callbacks as heal_bell_callbacks
                _public_trace,_heal_bell_pending=heal_bell_callbacks.begin(_public_trace,work,side,move,
                    _direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,table,
                    eligible=acts,primary=caller_acts&(caller_move==move),secondary=acts&hit&~immune)
                team_cured=(acts[:,None] & effects.heal_bell[move,None] & (work.hp[rows,side]>0)
                    & (work.status[rows,side]!=m.NONE) & ~effects.soundproof[work.ability[rows,side]])
                _public_trace=status_callbacks.unknown(_public_trace,jnp.any(team_cured,axis=1)&~heal_bell_callbacks.prospective(_heal_bell_pending))
                work,_heal_bell_mask=cure_team(work,side,effects,eligible=acts & effects.heal_bell[move],_return_write_mask=True)
                _public_trace,_heal_bell_capture=heal_bell_callbacks.finish(_public_trace,_heal_bell_pending,work,_heal_bell_mask)
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.HEAL_BELL,
                    acts & effects.heal_bell[move],active=live,captured_heal_bell=_heal_bell_capture)
            else:
                work=cure_team(work,side,effects,eligible=acts & effects.heal_bell[move])
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
            # Aromatherapy: -cureteam, every living statused member of the user's side,
            # Soundproof holders included (gen4 onHit inherited by Gen 3); never fails.
            from .effects import cure_party
            _aromatherapy=acts & effects.aromatherapy[move]
            if _lifecycle_trace:
                _public_trace=status_callbacks.unknown(_public_trace,_aromatherapy
                    & jnp.any((work.hp[rows,side]>0) & (work.status[rows,side]!=m.NONE),axis=1))
            _nightmare_before=work   # Gen 3 batch W13: and Aromatherapy's
            work=cure_party(work,side,effects,eligible=_aromatherapy)
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
            if _device_public is not None:
                device_public.party_cure(_device_public,_device_party_before,work,side,_aromatherapy)
            if _device_public is not None:
                device_public.party_cure(_device_public,_device_party_before,work,side,acts & effects.heal_bell[move],effects)
                device_public.observe(_device_public,work,acts)
            if _lifecycle_trace:
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.HAZE,
                    acts & effects.haze[move],active=live)
            for target_side in range(2):
                old = _active(work.boosts,work,target_side)
                work = work._replace(boosts=_set_active(work.boosts,work,target_side,
                    jnp.where((acts & effects.haze[move])[:,None],0,old)))
            if table.items is not None:
                # Fidelity M1 + target pin 24c80eef (#12374): Trick (data/moves.ts:19872-19917, Gen 3 = base).
                # Accuracy 100 and Protect are in `hit`; a Status move ignores type immunity (Dark is hit).
                # Sticky Hold is its onTryImmunity (-immune, no ability line); a Substitute fails it
                # (TryPrimaryHit, no bypasssub). onHit: takeItem (sim/pokemon.ts:1874-1889) checks itemKnockedOff
                # only in gen === 4 (Gen 3 allows swapping with/by a knocked-off mon; the switch-in clear handles
                # nullification on later re-entry); fails only when neither holds an item; otherwise the items
                # swap, an identical pair included (unchanged state; the device still sees the -item lines).
                # The Choice lock follows the current item: the lock site below and the end-of-turn unlock.
                # Gen 3 batch W24 (g09 section 4.2): Mail on either side refuses Trick's TakeItem (data/items.ts:3766-3769 via
                # data/moves.ts:19885-19899): -fail, no swap (item_transfer.trick_fails).
                _trick_reaches=(acts & hit & table.items.trick[move] & (_active(work.hp,work,side)>0) & (_active(work.hp,work,foe)>0)
                    & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move])
                    & ~table.items.sticky_hold[_active(work.ability,work,foe)]
                    & ((_active(work.item,work,side)>0) | (_active(work.item,work,foe)>0)))
                _trick_mail=_trick_reaches & item_transfer.trick_fails(table.items,move,_active(work.item,work,side),
                    _active(work.item,work,foe))
                _trick=_trick_reaches & ~_trick_mail
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_trick_mail)
                if _device_public is not None:device_public.w24_unprojected(_device_public,_trick_mail)
                if _device_public is not None:_device_trick_before=work
                _trick_own=_active(work.item,work,side);_trick_foe=_active(work.item,work,foe)
                work=work._replace(item=_set_active(work.item,work,side,jnp.where(_trick,_trick_foe,_trick_own)))
                work=work._replace(item=_set_active(work.item,work,foe,jnp.where(_trick,_trick_own,_trick_foe)))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_trick)
                # Fidelity WH: setItem runs the received item's Start inside Trick's onHit (sim/pokemon.ts:1868-1889;
                # data/moves.ts:19904-19915): the target's first, then the user's, so a receiver with a negative stage
                # uses a received White Herb there (data/items.ts:7674-7686), before its -item|X|White Herb|[from] move:
                # Trick line. Its state is the AfterMove trigger's (nothing between reads the holder's item or stages);
                # the device sees -enditem and -clearnegativeboost first and Trick's -item lines last, as B2 folds them
                # (a -clearnegativeboost line ends B2's Trick pairing: herb_used drops the partner credits it loses).
                _trick_swapped=work
                work,_herb=_white_herb_pair(work,table,foe,_trick,_device_public=_device_public)
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,jnp.any(_herb,axis=1))
                if _device_public is not None:
                    device_public.trick(_device_public,_device_trick_before,_trick_swapped,side,_trick,table.items.choice_band,
                        herb_used=_herb)
                # Gen 3 batch W24 (WIRE-RULINGS M10; g09 section 4.3): Recycle (data/moves.ts:14826-14846; Gen 3's flags are
                # data/mods/gen4/moves.ts:1122-1125, no snatch). Accuracy true and target self: `acts` alone gates it, as the
                # other self-target status moves above. onHit fails when the user holds an item or its position's lastItem
                # is empty; otherwise lastItem = 0 and setItem gives the user that item (item_transfer.recycle), whose Start
                # runs at once (sim/pokemon.ts:1908-1910): a restored White Herb is used on a negative stage there, writing
                # lastItem again (site 6). No other Gen 3 item's Start acts; a restored berry waits for its own trigger.
                _recycle=item_transfer.recycle(table.items,move,_active(work.item,work,side),work.last_item[rows,side],
                    eligible=acts)
                work=work._replace(item=_set_active(work.item,work,side,_recycle.item),
                    last_item=work.last_item.at[rows,side].set(_recycle.last_item))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_recycle.restored|_recycle.failed)
                if _device_public is not None:device_public.w24_unprojected(_device_public,_recycle.restored|_recycle.failed)
                work,_recycle_herb=_white_herb(work,table,side,_recycle.restored,_device_public=_device_public)
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_recycle_herb)
            if table.transform is not None:
                # Transform (data/moves.ts transform, sim/pokemon.ts transformInto; gpu_engine/transform.py): accuracy true and
                # no protect flag, so `hit` holds; bypasssub, so no Substitute gate; a Status move ignores type immunity. `move`
                # is the post-Sleep-Talk move, so a called Transform is covered. PP (Pressure included) was paid above, before
                # the saves; the Choice lock site below locks on `transform`, as Showdown does.
                _transform_used=acts & hit & table.transform.move[move]
                if _device_public is not None:_device_transform_before=work
                work,_transform_copied=shift.apply(work,side,_transform_used,table.transform)
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_transform_used)
                if _device_public is not None:
                    device_public.transform(_device_public,_device_transform_before,work,side,_transform_copied)
            if table.copy is not None:
                # Gen 3 batch W26 (WIRE-RULINGS M13.R1-R7, X13, X16, X17, X26), PROVISIONAL: Mimic, Sketch, Role Play, Skill
                # Swap, Conversion, Conversion 2, Camouflage and Psych Up through the frozen copy_moves helpers
                # (_copy_and_change). `move` is the post-Sleep-Talk move (a called member included); PP was paid above;
                # Protect is already in `hit` for the members with the protect flag. Every acting member lane is UNKNOWN
                # on the lifecycle tape and the device projection (no public owner registered for these lines yet).
                work,_w26_acting,_user_changed,_foe_changed=_copy_and_change(
                    work,table,side,move,acts,hit,conversion_type_draws[rows,side])
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w26_acting)
                if _device_public is not None:device_public.copy_and_change(_device_public,work,side,_w26_acting)
            # Charm's primary boosts (moveHit after TryHit): Protect is already in `hit`; a
            # Substitute fails it (TryPrimaryHit); status moves ignore type immunity
            # (tryMoveHit sets ignoreImmunity for Status). The drop is capped first, then
            # TryBoost: Clear Body/White Smoke delete every negative stage, Hyper Cutter
            # Attack's, printing -fail [from] ability only for a nonzero capped drop.
            _drop=effects.target_boosts[move]
            _drop_old=_active(work.boosts,work,foe)
            _drop_blocked=effects.drop_block[_active(work.ability,work,foe)] & (_drop<0)
            _drop_lands=(acts & hit & jnp.any(_drop!=0,axis=1) & (_active(work.hp,work,foe)>0)
                & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move]))
            _drop_applied=jnp.where(_drop_blocked,0,_drop)
            if table.side_conditions is not None:
                # Gen 3 batch W04: Mist's onTryBoost (data/moves.ts:12093-12108) is a side handler, so it runs after the
                # target's ability handlers above (Clear Body, Hyper Cutter: WIRE-RULINGS M05.R1) and sees the CAPPED
                # request (sim/battle.ts:2066-2068): every capped negative entry a foe's move requests is deleted; a positive
                # one (Swagger, Flatter) passes. -activate|T|move: Mist (these primary rows have no secondaries).
                _w04_mist=side_rules.mist_gate(side_rules.from_state(work),foe,_drop_applied,target_stages=_drop_old,
                    other_mon=_drop_lands,effect_kind=side_rules.EFFECT_MOVE)
                _drop_applied=jnp.where(_drop_lands[:,None],_w04_mist.boosts,_drop_applied)
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w04_mist.activated)
            work=work._replace(boosts=_set_active(work.boosts,work,foe,jnp.where(_drop_lands[:,None],
                jnp.clip(_drop_old+_drop_applied,-6,6),_drop_old)))
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,_drop_lands
                    & jnp.any(_drop_blocked & (jnp.clip(_drop_old+_drop,-6,6)!=_drop_old),axis=1))
            if table.residual_volatiles is not None:
                # Gen 3 batch W13 (WIRE-RULINGS M09b): the four members' move effects, through residual_volatiles' lane
                # functions. `move` is the post-Sleep-Talk move; `hit` already holds accuracy (true for all four in Gen 3)
                # and Protect (protectable: Nightmare and Memento, not Curse or Ingrain); Status moves ignore type immunity
                # (data/mods/gen3/scripts.ts:329-331), so `immune` is not read. None of the four has bypasssub.
                _w13=table.residual_volatiles
                # Ingrain (data/moves.ts:9614-9645): the user's ROOTED bit; an existing one fails (no onRestart).
                # -start|USER|move: Ingrain. The trap and drag-out gates are state.py's and phazing.py's ROOTED reads.
                _w13_ingrain=residual_volatiles.ingrain_use(_w13,move,volatile=_active(work.volatile,work,side),acts=acts)
                work=work._replace(volatile=_set_active(work.volatile,work,side,_w13_ingrain.volatile))
                # Nightmare (data/moves.ts:12706-12734): an asleep target without a Substitute; -start|TARGET|Nightmare.
                _w13_nightmare=residual_volatiles.nightmare_use(_w13,move,target_volatile=_active(work.volatile,work,foe),
                    target_status=_active(work.status,work,foe),target_hp=_active(work.hp,work,foe),
                    target_substitute_hp=_active(work.substitute_hp,work,foe),hit=hit,acts=acts)
                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w13_nightmare.volatile))
                # Ghost Curse (data/moves.ts:3269-3311, data/mods/gen4/moves.ts:268-288): Ghost by the user's CURRENT types
                # (Color Change, Trace and Transform write work.types). The volatile first (-start|TARGET|Curse|[of] USER),
                # then directDamage(maxhp/2) on the user (sim/battle.ts:2241-2292: no Damage event, -damage|USER|hp with no
                # [from]); the user may faint. A Substitute or an existing curse fails it with no cost. The stages were
                # kept above (_curse_ghost); the non-Ghost form is effects.CURSE_BOOSTS' self boosts, unchanged.
                _w13_curse=residual_volatiles.curse_use(_w13,move,user_types=_active(work.types,work,side),
                    user_hp=_active(work.hp,work,side),user_max_hp=_active(work.max_hp,work,side),
                    target_volatile=_active(work.volatile,work,foe),target_hp=_active(work.hp,work,foe),
                    target_substitute_hp=_active(work.substitute_hp,work,foe),hit=hit,acts=acts)
                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w13_curse.target_volatile))
                work=work._replace(hp=_set_active(work.hp,work,side,_w13_curse.user_hp))
                # Memento (data/moves.ts:11630-11648): Atk -2, SpA -2 on the target, capped first; then the target's
                # Clear Body / White Smoke / Hyper Cutter (effects.drop_block) on the capped deltas, then Mist on what is
                # left (WIRE-RULINGS M09b.R2: the ability's holder has Speed, the side none); then selfdestruct ifHit faints
                # the user whenever the move hit (sim/battle-actions.ts:1346-1348), whatever the drop did. Protect (in
                # `hit`) and a Substitute fail the move: no drop and no faint.
                _w13_old=_active(work.boosts,work,foe)
                _w13_block=effects.drop_block[_active(work.ability,work,foe)]
                _w13_memento=residual_volatiles.memento_use(_w13,move,target_boosts=_w13_old,drop_block=_w13_block,
                    target_hp=_active(work.hp,work,foe),target_substitute_hp=_active(work.substitute_hp,work,foe),
                    user_hp=_active(work.hp,work,side),hit=hit,acts=acts)
                _w13_request=jnp.where(_w13_block & (_w13.memento_boosts[move]<0),0,_w13.memento_boosts[move])
                if table.side_conditions is not None:
                    _w13_mist=side_rules.mist_gate(side_rules.from_state(work),foe,_w13_request,target_stages=_w13_old,
                        other_mon=_w13_memento.lands,effect_kind=side_rules.EFFECT_MOVE)
                    _w13_request=jnp.where(_w13_memento.lands[:,None],_w13_mist.boosts,_w13_request)
                    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w13_mist.activated)
                work=work._replace(boosts=_set_active(work.boosts,work,foe,jnp.where(_w13_memento.lands[:,None],
                    jnp.clip(_w13_old+_w13_request,-6,6),_w13_old)))
                if _device_public is not None:
                    device_public.volatile(_device_public,work,side,'ingrain',_w13_ingrain.started,_w13_ingrain.started)
                    device_public.volatile(_device_public,work,foe,'nightmare',_w13_nightmare.started,_w13_nightmare.started)
                    device_public.volatile(_device_public,work,foe,'curse',_w13_curse.started,_w13_curse.started)
                    # The cost's -damage|USER|hp (no [from]) is damage TAKEN by the user, as src/pokezero/showdown.py:3911-3934
                    # counts every -damage (a KO's 0 fnt included); it is never DEALT: the move window's actor is the
                    # damaged mon itself (:3936-3941), so no device_public.damage call either.
                    device_public.hp_line(_device_public,work,side,_w13_curse.cost>0,source_class=device_public.HP_ACTION)
                    device_public.reveal_ability(_device_public,work,foe,_w13_memento.blocked)
                    device_public.observe(_device_public,work,_w13_memento.lands)
                # The Memento user's faint, after the drop (no HP line: faint only, as Self-Destruct's).
                work=work._replace(hp=_set_active(work.hp,work,side,
                    jnp.where(_w13_memento.lands,_w13_memento.user_hp,_active(work.hp,work,side))))
                if _device_public is not None:
                    device_public.observe(_device_public,work,_w13_memento.lands,record_damage=False)
                if _lifecycle_trace:
                    # No owning lifecycle receipt exists for these lines yet: every executing member is UNKNOWN (fail closed).
                    _public_trace=status_callbacks.unknown(_public_trace,acts & (_w13.ingrain[move] | _w13.nightmare[move]
                        | _w13.memento[move] | _w13_curse.ghost))
            if table.restrictions is not None:
                # Gen 3 batch W10 (WIRE-RULINGS M08; restrictions' lane functions). `move` is the post-Sleep-Talk move;
                # `hit` already holds the accuracy roll and Protect (Taunt, Torment, Disable and Spite are protectable,
                # data/mods/gen4/moves.ts:300,1279,1403,1438; Imprison and Grudge are self-targeted with accuracy true).
                # All six have bypasssub, and Status moves ignore type immunity (data/mods/gen3/scripts.ts:329-331).
                _w10=table.restrictions
                _w10_kind=_w10.kind[move]
                _w10_target=acts & hit & (_active(work.hp,work,foe)>0)
                # Taunt: duration 2 on the target; an active Taunt fails it (no onRestart).
                _w10_taunt_start=restriction_rules.taunt_start(hit=_w10_target & (_w10_kind==restriction_rules.TAUNT),
                    counter=_active(work.taunt_counter,work,foe))
                work=work._replace(taunt_counter=_set_active(work.taunt_counter,work,foe,_w10_taunt_start.value))
                # Torment: bit 20 on the target; an active Torment fails it. It has no BeforeMove: it removes the target's
                # lastMove from the NEXT request (request_law.move_offers), never a move already chosen this turn.
                _w10_torment=restriction_rules.torment_start(_active(work.volatile,work,foe),
                    hit=_w10_target & (_w10_kind==restriction_rules.TORMENT_MOVE))
                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w10_torment.value))
                # Disable (restrictions.disable_start): no lastMove or a Struggle lastMove fails BEFORE the draw; an existing
                # Disable rejects before the roll; otherwise the user's draws[s][7] is CONSUMED, and a missing slot or a
                # first matching slot at 0 PP then fails Start. +1 when the target will not move again this turn: its move
                # action is still in the real queue only when this actor moved first in an ordinary turn, the target
                # neither switched nor was intercepted, and no faint has cancelled the queue (queue.willMove).
                _w10_foe_context=~replacement | (state.pending_residual & (saved_actor==foe))
                _w10_will=((order==0) & live & _w10_foe_context & ~moves_cancelled & ~switches[rows,foe]
                    & ~pursuit_used[rows,foe] & ~displaced[rows,foe] & (_active(work.hp,work,foe)>0))
                _w10_disable=restriction_rules.disable_start(_w10,chance[:,7],
                    hit=_w10_target & (_w10_kind==restriction_rules.DISABLE),last_move=_active(work.last_move,work,foe),
                    move_ids=_active(work.moves,work,foe),pp=_active(work.pp,work,foe),
                    counter=_active(work.disable_counter,work,foe),disable_move=_active(work.disable_move,work,foe),
                    will_move=_w10_will)
                work=work._replace(disable_counter=_set_active(work.disable_counter,work,foe,_w10_disable.counter),
                    disable_move=_set_active(work.disable_move,work,foe,_w10_disable.move),
                    disabled=_set_active(work.disabled,work,foe,jnp.where(_w10_disable.succeeded[:,None],
                        _w10_disable.disabled,_active(work.disabled,work,foe))))
                # Spite: random(2,6) is rolled FIRST (the user's draws[s][7]) whenever onHit runs, then the target's
                # lastMove's first slot loses up to 2+roll PP; the message reports the roll, not the clamped amount.
                _w10_spite=restriction_rules.spite(_w10,chance[:,7],hit=_w10_target & (_w10_kind==restriction_rules.SPITE),
                    last_move=_active(work.last_move,work,foe),move_ids=_active(work.moves,work,foe),
                    pp=_active(work.pp,work,foe))
                work=work._replace(pp=_set_active(work.pp,work,foe,_w10_spite.pp))
                # Imprison: bit 21 on the user; fails when already set or no living foe knows a move the user knows.
                _w10_imprison=restriction_rules.imprison_start(_w10,_active(work.volatile,work,side),
                    acts=acts & (_w10_kind==restriction_rules.IMPRISON_MOVE),user_moves=_active(work.moves,work,side),
                    foe_moves=_active(work.moves,work,foe),foe_alive=_active(work.hp,work,foe)>0)
                work=work._replace(volatile=_set_active(work.volatile,work,side,_w10_imprison.value))
                # Grudge: bit 22 on the user (its own BeforeMove cleared any earlier one at priority 100).
                _w10_grudge_set=restriction_rules.grudge_start(_active(work.volatile,work,side),
                    acts=acts & (_w10_kind==restriction_rules.GRUDGE_MOVE))
                work=work._replace(volatile=_set_active(work.volatile,work,side,_w10_grudge_set.value))
                if _device_public is not None:
                    device_public.volatile(_device_public,work,foe,'taunt',_w10_taunt_start.started,_w10_taunt_start.started)
                    device_public.volatile(_device_public,work,foe,'torment',_w10_torment.started,_w10_torment.started)
                    device_public.volatile(_device_public,work,foe,'disable',_w10_disable.succeeded,_w10_disable.succeeded)
                    device_public.volatile(_device_public,work,side,'imprison',_w10_imprison.started,_w10_imprison.started)
                    device_public.volatile(_device_public,work,side,'grudge',_w10_grudge_set.started,_w10_grudge_set.started)
                if _lifecycle_trace:
                    # No owning lifecycle receipt exists for these lines yet: every executing member is UNKNOWN (fail closed).
                    _public_trace=status_callbacks.unknown(_public_trace,acts & (_w10_kind!=restriction_rules.NONE))
            if table.markers is not None:
                # Gen 3 batch W11 (WIRE-RULINGS M09a): the five members' set sites, through markers' lane functions. `move`
                # is the post-Sleep-Talk move; `hit` already holds the accuracy-100 roll (Lock-On, Mind Reader, Foresight,
                # Odor Sleuth: data/mods/gen3/moves.ts:387-390, :399-402, :321-324, :462-465) and Protect (all four carry
                # the protect flag); Status moves ignore type immunity (data/mods/gen3/scripts.ts:329-331).
                _w11=table.markers
                _w11_foe_alive=_active(work.hp,work,foe)>0
                # Lock-On / Mind Reader on the USER (data/moves.ts:10401-10432, :11905-11926): no bypasssub, so a Substitute
                # fails them (data/mods/gen4/moves.ts:1309-1318); a user already holding lockon fails and keeps its lock.
                # The locked target is the foe's PARTY index (lock_on_target), counter 2 (LOCK_ON_DURATION).
                _w11_lock=marker_rules.set_lock_on(_w11,move,_active(work.volatile,work,side),
                    _active(work.lock_on_counter,work,side),_active(work.lock_on_target,work,side),work.active[rows,foe],
                    eligible=acts & hit & _w11_foe_alive
                        & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move]))
                work=work._replace(volatile=_set_active(work.volatile,work,side,_w11_lock.volatile),
                    lock_on_counter=_set_active(work.lock_on_counter,work,side,_w11_lock.counter),
                    lock_on_target=_set_active(work.lock_on_target,work,side,_w11_lock.target))
                # Foresight / Odor Sleuth on the TARGET (data/moves.ts:6098-6130, :13000-13018): bypasssub; an existing
                # foresight fails unchanged (no onRestart).
                _w11_sight=marker_rules.set_foresight(_w11,move,_active(work.volatile,work,foe),
                    eligible=acts & hit & _w11_foe_alive)
                work=work._replace(volatile=_set_active(work.volatile,work,foe,_w11_sight.volatile))
                # Minimize on the USER (data/moves.ts:11927-11954; evasion +1, data/mods/gen4/moves.ts:906-911): target self,
                # accuracy true, no protect flag; the boost (capped at +6) then the volatile (onRestart null). In Gen 3 the
                # volatile makes nothing sure-hit (onAccuracy deleted, data/mods/gen5/moves.ts:563-570).
                _w11_min=marker_rules.set_minimize(_w11,move,_active(work.volatile,work,side),
                    _active(work.boosts,work,side),eligible=acts)
                work=work._replace(volatile=_set_active(work.volatile,work,side,_w11_min.volatile),
                    boosts=_set_active(work.boosts,work,side,_w11_min.boosts))
                if _device_public is not None:
                    # Minimize's evasion stage is public (-boost); the volatile bags are B2's (src/pokezero/showdown.py
                    # TRACKED_VOLATILES) and are written only where the lifecycle receipt exists (none yet).
                    device_public.observe(_device_public,work,_w11_min.boosted)
                if _lifecycle_trace:
                    # No owning lifecycle receipt exists for these lines yet: every executing member is UNKNOWN (fail closed).
                    _public_trace=status_callbacks.unknown(_public_trace,acts & (_w11.lock_on[move] | _w11.foresight[move]
                        | _w11.minimize[move]))
            if effects.confuse is not None and table.secondary is not None:
                # Mechanics batch 1: Swagger's primary volatileStatus confusion, after its boosts (runMoveEffects).
                # The same gates as the boosts above (Protect and accuracy in `hit`, a Substitute fails it, status
                # moves ignore type immunity); addVolatile fails on an already confused target and on Own Tempo
                # (onTryAddVolatile). Duration random(2,6) = 2+draws[s][7], the attacker's column (no primary sleep,
                # Encore or Wrap on the same move).
                _confuse=(acts & hit & effects.confuse[move] & (_active(work.hp,work,foe)>0)
                    & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move])
                    & ~table.secondary.own_tempo[_active(work.ability,work,foe)]
                    & (_active(work.confusion_counter,work,foe)==0))
                if table.side_conditions is not None:
                    # Gen 3 batch W04: Safeguard's onTryAddVolatile (data/moves.ts:15610-15617) blocks a foe-caused
                    # confusion after addVolatile's existing-volatile check and Own Tempo (a Pokemon handler, run before the
                    # side's); Swagger's and Flatter's boosts above still land. -activate|T|move: Safeguard.
                    _confuse&=~side_rules.volatile_gate(side_rules.from_state(work),foe,other_mon=_confuse,
                        effect_kind=side_rules.EFFECT_MOVE).blocked
                work=work._replace(confusion_counter=_set_active(work.confusion_counter,work,foe,
                    jnp.where(_confuse,2+chance[:,7],_active(work.confusion_counter,work,foe))))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & effects.confuse[move])
                if _device_public is not None:
                    # Own Tempo's onHit prints -immune|T|confusion|[from] ability: Own Tempo for a move whose primary
                    # volatileStatus is confusion that hits it (not behind a Substitute): the ability is revealed.
                    device_public.reveal_ability(_device_public,work,foe,acts & hit & effects.confuse[move]
                        & (_active(work.hp,work,foe)>0) & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move])
                        & table.secondary.own_tempo[_active(work.ability,work,foe)])
            if table.infatuation is not None:
                # Status moves ignore type immunity; Attract has bypasssub.
                work,_attracted=infatuation.apply(work,foe,table.infatuation,
                    eligible=acts & hit & table.infatuation.attract[move])
                # Failed attempts print -immune/-fail too; no owning receipt
                # exists for those events, so success is not the refusal gate.
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                    acts & table.infatuation.attract[move])
            # Destiny Bond: volatileStatus destinybond with -singlemove (accuracy true, targets the
            # user, bypasses a Substitute; Gen 3 reuse never fails).
            _bond=acts & effects.destinybond[move]
            work=work._replace(volatile=_set_active(work.volatile,work,side,jnp.where(_bond,
                _active(work.volatile,work,side)|jnp.uint32(DESTINY_BOND),_active(work.volatile,work,side))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_bond)
            if _device_public is not None:device_public.destiny_bond(_device_public,work,side,_bond)
            if table.critical is not None and table.critical.focus_energy is not None:
                # Gen 3 batch W18 (WIRE-RULINGS W18; data/moves.ts:5977-6006): Focus Energy, target self, accuracy true
                # (no accuracy draw is read), volatileStatus focusenergy: -start|X|move: Focus Energy. No onRestart, so a
                # holder that already has the volatile fails (sim/pokemon.ts:2006-2007; -fail). Protect and a Substitute
                # do not apply to a self-target move; `acts` is the executing-move gate, as for Destiny Bond above. It
                # creates no same-turn later draw (X20): its user has no second action this turn.
                _fe_use=acts & table.critical.focus_energy[move]
                _fe_had=(_active(work.volatile,work,side)&jnp.uint32(FOCUS_ENERGY))!=0
                _fe_start=_fe_use & ~_fe_had
                work=work._replace(volatile=_set_active(work.volatile,work,side,jnp.where(_fe_start,
                    _active(work.volatile,work,side)|jnp.uint32(FOCUS_ENERGY),_active(work.volatile,work,side))))
                # No owning lifecycle receipt exists for the -start / -fail lines yet: fail closed (UNKNOWN), as Destiny Bond.
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_fe_use)
                if _device_public is not None:
                    device_public.volatile(_device_public,work,side,'focusenergy',
                        (_active(work.volatile,work,side)&jnp.uint32(FOCUS_ENERGY))!=0,_fe_use)
            # Fidelity M2: Perish Song (data/moves.ts:13241-13270 onHitField; data/mods/gen4/moves.ts:993-999 order 12).
            # Accuracy true and target 'all': no accuracy roll, and neither Protect nor a Substitute blocks it. For each
            # active: Soundproof's onTryHit returns null (-immune [from] ability: Soundproof; data/mods/gen7/abilities.ts:
            # 98-106 has no target !== source check, so a Soundproof user is blocked too); otherwise one without the volatile
            # gets duration 4 (-start|X|perish3|[silent]). Nobody getting it is a -fail (no state).
            _perish_used=acts & effects.perishsong[move]
            for _perish_side in range(2):
                _perish_alive=_perish_used & (_active(work.hp,work,_perish_side)>0)
                _perish_sound=_perish_alive & effects.soundproof[_active(work.ability,work,_perish_side)]
                _perish_gets=_perish_alive & ~_perish_sound & (_active(work.perish_counter,work,_perish_side)==0)
                work=work._replace(perish_counter=_set_active(work.perish_counter,work,_perish_side,
                    jnp.where(_perish_gets,4,_active(work.perish_counter,work,_perish_side))))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_perish_alive)
                if _device_public is not None:device_public.reveal_ability(_device_public,work,_perish_side,_perish_sound)
            # Fidelity M2: Yawn (data/moves.ts:21141-21172; data/mods/gen4/moves.ts:1527-1533 order 10, subOrder 19).
            # Accuracy true; Protect is in `hit`; a Status move ignores type immunity. Its onTryHit fails a statused target,
            # a Substitute fails it (TryPrimaryHit), addVolatile fails on an existing yawn (no onRestart), then Insomnia
            # and Vital Spirit's onTryAddVolatile print -immune [from] ability. Otherwise duration 2 (-start|T|move: Yawn).
            _yawn_try=(acts & hit & effects.yawn[move] & (_active(work.hp,work,foe)>0)
                & (_active(work.status,work,foe)==m.NONE)
                & ((_active(work.substitute_hp,work,foe)==0) | effects.bypass_sub[move])
                & (_active(work.yawn_counter,work,foe)==0))
            _yawn_immune=jnp.zeros_like(_yawn_try)
            if table.secondary is not None:
                _yawn_immune=_yawn_try & table.secondary.ability_immunity[_active(work.ability,work,foe),m.SLP]
            _yawn_lands=_yawn_try & ~_yawn_immune
            if table.side_conditions is not None:
                # Gen 3 batch W04: Safeguard's onTryAddVolatile also blocks `yawn` from a foe (data/moves.ts:15610-15617),
                # after Insomnia / Vital Spirit (Pokemon handlers run before the side's). A drowsy mon that already holds the
                # volatile still falls asleep at its residual: that sleep's effect is the Yawn condition (:15600).
                _yawn_lands&=~side_rules.volatile_gate(side_rules.from_state(work),foe,other_mon=_yawn_lands,
                    effect_kind=side_rules.EFFECT_MOVE).blocked
            work=work._replace(yawn_counter=_set_active(work.yawn_counter,work,foe,
                jnp.where(_yawn_lands,2,_active(work.yawn_counter,work,foe))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_yawn_try)
            if _device_public is not None:device_public.reveal_ability(_device_public,work,foe,_yawn_immune)
            status = effects.status[move]
            target_types = _active(work.types,work,foe)
            status_immune = jnp.any(effects.status_immunity[status[:,None],target_types],axis=1)
            if _thunder_wave_context is not None:
                _thunder_wave_type_immune=status_immune
                _thunder_wave_ability_immune=jnp.zeros_like(acts)
                if table.secondary is not None:
                    _thunder_wave_ability_immune=table.secondary.ability_immunity[_active(work.ability,work,foe),status]
            if _sleep_powder_context is not None:
                _sleep_powder_type_immune=status_immune
                _sleep_powder_ability_immune=jnp.zeros_like(acts)
                if table.secondary is not None:
                    _sleep_powder_ability_immune=table.secondary.ability_immunity[_active(work.ability,work,foe),status]
            if _toxic_context is not None:
                _toxic_type_immune=status_immune
                _toxic_ability_immune=jnp.zeros_like(acts)
                if table.secondary is not None:
                    _toxic_ability_immune=table.secondary.ability_immunity[_active(work.ability,work,foe),status]
            if table.secondary is not None:
                status_immune |= ~secondaries.status_allowed(table.secondary,status,target_types,
                    _active(work.ability,work,foe))
            if effects.immune_type is None:
                status_immune |= effects.thunderwave[move] & jnp.any(target_types == effects.ground_type,axis=1)
            else:
                # Gen 3 batch W01: the per-move type immunity of an ignoreImmunity-false status move (effects.STATUS_TYPE_IMMUNITY:
                # Thunder Wave on Ground, as before, and Glare on Ghost); -1 matches no type.
                status_immune |= _status_type_immune
            # Sleep Clause Mod (data/rulesets.ts:1386-1401): onSetStatus refuses a foe's
            # sleep while another living member of the target's side sleeps from a foe's
            # move; Rest's sleep does not count. Checked after accuracy, Protect, the
            # Substitute and an existing status; the duration roll is then never drawn.
            from .effects import sleep_clause_blocked
            _sleep_clause=(status==m.SLP) & sleep_clause_blocked(work,foe)
            apply_status = (acts & hit & (status != m.NONE) & ~status_immune
                & (_active(work.hp,work,foe) > 0) & (_active(work.status,work,foe) == m.NONE)
                & ((_active(work.substitute_hp,work,foe) == 0) | effects.bypass_sub[move]))
            if table.side_conditions is not None:
                # Gen 3 batch W04: Safeguard's onSetStatus (data/moves.ts:15598-15609), a side SetStatus handler: after
                # setStatus's same-status and type-immunity returns and the target's ability handlers (sim/pokemon.ts:
                # 1707-1771; all in status_immune above), a foe's primary status is blocked. -activate|T|move: Safeguard.
                # The side handler sorts before Sleep Clause Mod's rule handler (sim/battle.ts:419-425, subOrder), so a
                # sleep both would refuse is Safeguard's; the state is the same either way.
                _w04_guard=side_rules.status_gate(side_rules.from_state(work),foe,other_mon=apply_status,
                    effect_kind=side_rules.EFFECT_MOVE)
                apply_status &= ~_w04_guard.blocked
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w04_guard.blocked)
            apply_status &= ~_sleep_clause
            if table.locked_moves is not None:
                # Gen 3 batch W06 (M03.R4, contract C5): a primary sleep (Hypnosis, Spore, Sleep Powder, ...) fails while
                # any active holds Uproar (onAnySetStatus returns null for slp, data/moves.ts:20260-20269).
                _w06_sleep_blocked=apply_status & (status==m.SLP) & locks.sleep_blocked(locks.holds_uproar(active_lock(work)))
                apply_status &= ~_w06_sleep_blocked
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_sleep_blocked)
            if _toxic_context is not None:
                _toxic_requested=acts & (move==_toxic_context.data.move_id)
                if _lifecycle_trace:
                    _toxic_requested &= ~_protect_block_mask
                _toxic_old_status=_active(work.status,work,foe)
                _toxic_old_counter=_active(work.status_counter,work,foe)
                _toxic_live=_active(work.hp,work,foe)>0
                _toxic_sub_block=(_active(work.substitute_hp,work,foe)>0)&~effects.bypass_sub[move]
                if _toxic_registered:
                    _public_trace,_toxic_ticket=execution_accounting.open_attempt(_public_trace,
                        execution_accounting.Site.TOXIC_ATTEMPT,foe,active=_toxic_requested)
            if _thunder_wave_context is not None:
                _thunder_wave_requested=acts & (move==_thunder_wave_context.data.move_id)
                if _lifecycle_trace:
                    _thunder_wave_requested &= ~_protect_block_mask
                _thunder_wave_old_status=_active(work.status,work,foe)
                _thunder_wave_old_counter=_active(work.status_counter,work,foe)
                _thunder_wave_live=_active(work.hp,work,foe)>0
                _thunder_wave_sub_block=(_active(work.substitute_hp,work,foe)>0)&~effects.bypass_sub[move]
                _public_trace,_thunder_wave_ticket=execution_accounting.open_attempt(_public_trace,
                    execution_accounting.Site.PRIMARY_PARALYSIS,foe,active=_thunder_wave_requested)
                _thunder_wave_ground_pending=thunder_callbacks.begin_ground(_public_trace,work,_thunder_wave_ticket,
                    side,move,caller_move,chosen_slot,_thunder_wave_context,requested=_thunder_wave_requested,
                    resolved_type=typ,power=power,accuracy=_thunder_wave_accuracy_hit,hit=hit,immune=immune,
                    numerator=num,denominator=den,protected=_risk_protected,absorbed=_risk_absorbed)
            if _sleep_powder_context is not None:
                _sleep_powder_requested=acts & powder_callbacks.selected_device(_sleep_powder_context.data,move)
                if _lifecycle_trace:
                    _sleep_powder_requested &= ~_protect_block_mask
                _sleep_powder_old_status=_active(work.status,work,foe)
                _sleep_powder_old_counter=_active(work.status_counter,work,foe)
                _sleep_powder_live=_active(work.hp,work,foe)>0
                _sleep_powder_sub_block=(_active(work.substitute_hp,work,foe)>0)&~effects.bypass_sub[move]
                _public_trace,_sleep_powder_ticket=execution_accounting.open_attempt(_public_trace,
                    execution_accounting.Site.PRIMARY_SLEEP,foe,active=_sleep_powder_requested)
            if _lifecycle_trace:
                from . import engine_primary_plain_status_callbacks as plain_primary_callbacks
                _primary_plain_pending=None;_primary_plain_capture=None
                if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.primary_plain_status is not None:
                    _public_trace,_primary_plain_pending=plain_primary_callbacks.begin(_public_trace,work,side,move,
                        _direct_hit_context,table,eligible=acts&~_protect_block_mask,caller_move=caller_move)
            if _lifecycle_trace:
                _public_trace=status_callbacks.changed(_public_trace,foe,work.active[rows,foe],
                    _active(work.status,work,foe),status,status_callbacks.PRIMARY,eligible=apply_status)
            _nightmare_before=work   # Gen 3 batch W13: a primary sleep (Spore, Hypnosis, ...) is a new sleep start
            work = work._replace(status=_set_active(work.status,work,foe,
                jnp.where(apply_status,status,_active(work.status,work,foe))),
                status_counter=_set_active(work.status_counter,work,foe,
                    jnp.where(apply_status,jnp.where(status == m.SLP,2 + chance[:,7],0),
                              _active(work.status_counter,work,foe))),
                sleep_skipped=_set_active(work.sleep_skipped,work,foe,
                    jnp.where(apply_status,0,_active(work.sleep_skipped,work,foe))),
                rest_origin=_set_active(work.rest_origin,work,foe,
                    jnp.where(apply_status,False,_active(work.rest_origin,work,foe))))
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
            if _device_public is not None:
                device_public.observe(_device_public,work,acts)
                if table.secondary is not None:
                    # Gen 3 batch W01 (amended): Glare into a Ghost fails on its natural immunity in tryMoveHit (runImmunity with
                    # ignoreImmunity false, data/mods/gen3/scripts.ts:329-340; -immune|TARGET at :398-404; data/mods/gen3/moves.ts:
                    # 335-338) before moveHit reaches setStatus, so Limber's SetStatus handler never runs: no ability line. Thunder
                    # Wave's Ground immunity (the same immune_type column) keeps its existing reveal here, unchanged.
                    _glare_type_immune=_status_type_immune & ~effects.thunderwave[move]
                    device_public.reveal_ability(_device_public,work,foe,
                        acts & hit & (status!=m.NONE) & (_active(work.hp,work,foe)>0)
                        & (_active(work.status,work,foe)==m.NONE)
                        & ((_active(work.substitute_hp,work,foe)==0)|effects.bypass_sub[move])
                        & table.secondary.ability_immunity[_active(work.ability,work,foe),status] & ~_glare_type_immune)
            if _lifecycle_trace and _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.primary_plain_status is not None:
                _plain_type_immune=jnp.any(effects.status_immunity[status[:,None],target_types],axis=1)
                _plain_ability_immune=table.secondary.ability_immunity[_active(work.ability,work,foe),status]
                _plain_attempt=plain_primary_callbacks.Attempt(_direct_accuracy_hit,hit,_plain_type_immune,_plain_ability_immune,
                    (_active(work.substitute_hp,work,foe)>0)&~effects.bypass_sub[move],_active(work.hp,work,foe)>0,
                    apply_status,_risk_protected,_risk_absorbed,immune,acts&hit&~immune,
                    _primary_plain_pending.old_status,_active(work.status,work,foe),_primary_plain_pending.old_counter,
                    _active(work.status_counter,work,foe))
                _public_trace,_primary_plain_capture=plain_primary_callbacks.finish(_public_trace,_primary_plain_pending,_plain_attempt,state=work)
            if _toxic_context is not None:
                _toxic_attempt=toxic_callbacks.Attempt(_toxic_accuracy_hit,hit,_toxic_type_immune,
                    _toxic_ability_immune,_toxic_sub_block,_toxic_live,apply_status,_risk_protected,_risk_absorbed,
                    immune,acts & hit & ~immune,_toxic_old_status,_active(work.status,work,foe),
                    _toxic_old_counter,_active(work.status_counter,work,foe))
                _public_trace=toxic_callbacks.record_device(_public_trace,side,work.active[rows,side],
                    work.active[rows,foe],move,_toxic_attempt,_toxic_context,eligible=_toxic_requested,caller_move=caller_move)
                if _toxic_registered:
                    _public_trace=execution_accounting.capture_toxic_attempt(_public_trace,_toxic_ticket,
                        side,work.active[rows,side],work.active[rows,foe],move,_toxic_attempt,requested=_toxic_requested)
            if _thunder_wave_context is not None:
                _thunder_wave_attempt=thunder_callbacks.Attempt(_thunder_wave_accuracy_hit,hit,_thunder_wave_type_immune,
                    _thunder_wave_ability_immune,_thunder_wave_sub_block,_thunder_wave_live,apply_status,_risk_protected,_risk_absorbed,
                    immune,acts & hit & ~immune,_thunder_wave_old_status,_active(work.status,work,foe),
                    _thunder_wave_old_counter,_active(work.status_counter,work,foe))
                _public_trace=thunder_callbacks.record_device(_public_trace,_thunder_wave_ticket,side,work.active[rows,side],
                    work.active[rows,foe],move,_thunder_wave_attempt,_thunder_wave_context,requested=_thunder_wave_requested,
                    ground_pending=_thunder_wave_ground_pending,state=work)
                _public_trace=thunder_callbacks.exclude_cure_device(_public_trace,_thunder_wave_requested,apply_status,
                    _active(work.item,work,foe),table.items)
            if _sleep_powder_context is not None:
                _sleep_powder_attempt=powder_callbacks.Attempt(_sleep_powder_accuracy_hit,hit,_sleep_powder_type_immune,
                    _sleep_powder_ability_immune,_sleep_powder_sub_block,_sleep_powder_live,apply_status,_risk_protected,_risk_absorbed,
                    immune,acts & hit & ~immune,_sleep_powder_old_status,_active(work.status,work,foe),
                    _sleep_powder_old_counter,_active(work.status_counter,work,foe))
                _public_trace=powder_callbacks.record_device(_public_trace,_sleep_powder_ticket,side,work.active[rows,side],
                    work.active[rows,foe],move,_sleep_powder_attempt,_sleep_powder_context,requested=_sleep_powder_requested)
                _public_trace=powder_callbacks.exclude_cure_device(_public_trace,_sleep_powder_requested,apply_status,
                    _active(work.item,work,foe),table.items)
            if _lifecycle_trace:
                _public_trace=kernel_risks.primary_status_on_tape(_public_trace,acts & (status!=m.NONE),active=live,
                    captured=(kernel_risks.CapturedToxic(_toxic_context,_toxic_ticket,side,
                        work.active[rows,side],work.active[rows,foe],move,_toxic_attempt)
                        if _toxic_context is not None and _toxic_registered else None),
                    captured_thunder_wave=(kernel_risks.CapturedThunderWave(_thunder_wave_context,_thunder_wave_ticket,side,
                        work.active[rows,side],work.active[rows,foe],move,_thunder_wave_attempt)
                        if _thunder_wave_context is not None else None),
                    captured_protect_block=_protect_block_capture,captured_primary_plain=_primary_plain_capture,
                    captured_sleep_powder=(kernel_risks.CapturedSleepPowder(_sleep_powder_context,_sleep_powder_ticket,side,
                        work.active[rows,side],work.active[rows,foe],move,_sleep_powder_attempt)
                        if _sleep_powder_context is not None else None))
            if table.secondary is not None:
                _nightmare_before=work   # Gen 3 batch W13: Synchronize / the status berries inside after_status_event
                if _lifecycle_trace:
                    work,_public_trace=secondaries.after_status_event(work,side,foe,status,table.secondary,
                        applied=apply_status,item_table=table.items,_status_trace=_public_trace,_device_public=_device_public)
                else:
                    work=secondaries.after_status_event(work,side,foe,status,table.secondary,
                        applied=apply_status,item_table=table.items,_device_public=_device_public)
                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
        if table.locked_moves is not None:
            # Gen 3 batch W06 (M03.R2, R5, R4, R7): the self volatiles. Thrash / Outrage / Petal Dance lockedmove and Uproar
            # come from selfDrops on a landed hit (a Substitute hit and a KO included; not a miss, Protect or immunity),
            # each on its own slot, reading draws[s][7] (trueDuration 2 + (v & 1); Uproar 2 + v). Bide starts on its own
            # self-accuracy result (above). Defense Curl adds its bit whenever it executes (its Def +1 is the effects row).
            _w06_landed=acts & hit & ~immune
            _w06_lock=locks.after_hit(table.locked_moves,move,active_lock(work,side),landed=_w06_landed,
                true_roll=chance[:,7],uproar_roll=chance[:,7])
            _w06_lock=locks.bide_start(table.locked_moves,move,_w06_lock,landed=_w06_bide_use & _w06_bide_hit)
            work=_lock_put(work,side,_w06_lock)
            _w06_curl=acts & ~_w06_release & table.locked_moves.defense_curl[move]
            work=work._replace(volatile=_set_active(work.volatile,work,side,locks.set_defense_curl(table.locked_moves,move,
                _active(work.volatile,work,side),acts=acts & ~_w06_release)))
            # Defense Curl's own boosts {def: 1} (data/moves.ts:3428-3445; locked_moves.DEFENSE_CURL_BOOSTS). effects.py's
            # row for it is still empty at A2 (tests/test_gpu_engine_gen3_r2.py pins that) and effects.py is not this
            # batch's file, so the +1 is applied here, once, on the lanes that execute it; +6 is the ceiling (no change).
            work=work._replace(boosts=_set_active(work.boosts,work,side,jnp.clip(_active(work.boosts,work,side)
                + jnp.where(_w06_curl[:,None],jnp.asarray(locks.DEFENSE_CURL_BOOSTS,jnp.int32),0),-6,6)))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                _w06_curl | (acts & (table.locked_moves.kind[move]!=locks.KIND_NONE)))
            if _device_public is not None:device_public.observe(_device_public,work,_w06_curl)
            # M03.R8 P3: a twoturnmove (charging.try_move) or mustrecharge (_recharge_set) started in this action takes its
            # stamp from the same per-mon clock, so getLockedMove() orders it against the lock volatiles by age.
            work=_lock_stamp_starts(_w06_action_before,work,side)
        if table.sustain is not None:
            if _lifecycle_trace:
                from . import engine_leech_seed_callbacks as leech_callbacks
                _seed_pending=None;_seed_capture=None
                if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.leech_seed is not None:
                    _public_trace,_seed_pending=leech_callbacks.begin_seed(_public_trace,work,side,move,
                        _direct_hit_context,table.sustain,eligible=acts & hit & (caller_move==move),secondary=acts & hit & ~immune)
                _public_trace,_wish_pending=self_move_callbacks.begin(_public_trace,work,side,caller_move,_self_move_context,code=self_move_callbacks.WISH_START,eligible=acts&caller_acts&(caller_move==move),secondary=acts&hit&~immune)
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.SPIN_CLEAR,
                    acts & hit & ~immune & table.sustain.spin[move],active=live)
            seeded = recovery.seed_target(table.sustain,move,_active(work.types,work,foe),
                _active(work.hp,work,foe),_active(work.substitute_hp,work,foe),
                _active(work.volatile,work,foe),eligible=acts & hit)
            pending = work.wish_counter[rows,side]
            starts_wish = acts & table.sustain.wish[move] & (pending == 0)
            work = work._replace(volatile=_set_active(work.volatile,work,foe,seeded),
                wish_counter=work.wish_counter.at[rows,side].set(jnp.where(
                    starts_wish,2,pending)),
                wish_amount=work.wish_amount.at[rows,side].set(jnp.where(
                    starts_wish,_active(work.max_hp,work,side)//2,work.wish_amount[rows,side])))
            if _device_public is not None:device_public.wish(_device_public,side,starts_wish,start=True)
            if _lifecycle_trace:
                _public_trace,_wish_capture=self_move_callbacks.finish(_public_trace,_wish_pending,work)
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.WISH_START,acts & table.sustain.wish[move],active=live,captured_self_move=_wish_capture)
                _public_trace,_seed_capture=leech_callbacks.finish_seed(_public_trace,_seed_pending,work)
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.SEED_START,
                    acts & hit & table.sustain.seed[move],active=live,captured_leech=_seed_capture)
            # Gen3 clears even through an unbroken Substitute or zero actual
            # Endure damage, but not on a miss, Protect or type immunity.
            work=recovery.spin_cleanup(work,side,
                eligible=acts & hit & ~immune & table.sustain.spin[move])
        if table.stockpile is not None:
            # Gen 3 batch W16 (M09d): Stockpile and Swallow (accuracy true, target self: no accuracy roll, Protect, immunity
            # or Substitute) act on the effective user `_w16_user` past their Try (`_w16_runs`, above). Stockpile adds one
            # layer and NO stat boost (Gen 3 condition, data/mods/gen3/moves.ts:591-610). Swallow heals
            # modify(maxhp, [.25, .5, 1][layers-1]) (data/mods/gen7/moves.ts:941-951) and removes every layer whether or not
            # the heal succeeded (a full-HP user keeps its HP, -fail, and still loses them). No draw is read.
            _w16_layers=_active(work.stockpile_layers,work,_w16_user)
            _w16_layers=stockpiling.stockpile_gain(table.stockpile,move,_w16_layers,eligible=_w16_runs)
            _w16_swallow=stockpiling.swallow(table.stockpile,move,_active(work.hp,work,_w16_user),
                _active(work.max_hp,work,_w16_user),_w16_layers,eligible=_w16_runs)
            work=work._replace(stockpile_layers=_set_active(work.stockpile_layers,work,_w16_user,_w16_swallow.layers),
                hp=_set_active(work.hp,work,_w16_user,_w16_swallow.hp))
            if _device_public is not None:
                # A Swallow heal is an action-phase -heal line: it replaces the pre-item HP snapshot (as the self-heals).
                device_public.negative_hp_line(_device_public,work,_w16_user,_w16_swallow.healed,
                    source_class=device_public.negative_items.HP_ACTION)
                device_public.observe(_device_public,work,_w16_runs)
        if table.side_conditions is not None:
            # Gen 3 batch W04: Reflect, Light Screen, Mist and Safeguard (accuracy true, target allySide: no accuracy roll,
            # Protect or Substitute) start their condition on the effective user's side for 5 turns (-sidestart); a
            # second use while it is up fails (sim/side.ts:424-425, no onSideRestart: -fail). No caller_move==move gate
            # (WIRE-RULINGS M05.R3): the executing user owns the side condition, including called moves.
            _w04_set=side_rules.set_condition(table.side_conditions,side_rules.from_state(work),move,side,eligible=acts)
            work=side_rules.to_state(work,_w04_set.counters)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w04_set.started | _w04_set.failed)
        if table.power_markers is not None:
            # Gen 3 batch W14 (M09c): Charge (target self) and Mud Sport / Water Sport (target 'all': the user receives the
            # volatile, sim/battle.ts:2535-2536) give their user its bit. All three are accuracy true without a protect flag
            # and Status moves ignore type immunity, so `acts` (the executed move reached its effect; `move` is the
            # post-Sleep-Talk move) is the whole gate. Charge already up: onRestart, -start again, mask unchanged; a Sport
            # already up: -fail. -start|USER|Charge / Mud Sport / Water Sport: the public bag gains the name.
            _w14_set=power_markers.set_user_volatile(table.power_markers,_active(work.volatile,work,side),move,eligible=acts)
            work=work._replace(volatile=_set_active(work.volatile,work,side,_w14_set.volatile))
            if _device_public is not None:
                _w14_bit=table.power_markers.sets[move]
                for _w14_name,_w14_mask in (('charge',power_markers.CHARGE),('mudsport',power_markers.MUD_SPORT),
                                            ('watersport',power_markers.WATER_SPORT)):
                    _w14_line=(_w14_set.started | _w14_set.restarted) & (_w14_bit==jnp.uint32(_w14_mask))
                    device_public.volatile(_device_public,work,side,_w14_name,_w14_line,_w14_line)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (table.power_markers.sets[move]!=0))
        if table.reflect_steal is not None:
            # Gen 3 batch W27 (M15.R4, R5): Snatch / Magic Coat (priority +4, accuracy true, target self, no protect flag)
            # add the turn-local volatile to the user: SNATCH bit 23 / MAGIC_COAT bit 24 (reflect_steal.use;
            # g07_volatile_bits.md 1.1). Used once (the steal / bounce above removes it), cleared at the turn's actual residual
            # (end of step, reflect_steal.clear_turn_end on the ordinary-turn lane), so it survives a suspended mid-turn
            # request; cleared on departure (entry.py zeroes the whole mask) and at a faint (the faint union below); never
            # Baton-copied (not in baton.py's copy mask). A setter is never itself stolen or bounced, so `side` is its user.
            _w27_use=interception.use(table.reflect_steal,move,_active(work.volatile,work,side),acts=acts)
            work=work._replace(volatile=_set_active(work.volatile,work,side,_w27_use.volatile))
            # The -singleturn line has no owning public receipt: UNKNOWN there (fail closed).
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,acts & (table.reflect_steal.sets_bit[move]!=0))
        if table.items is not None:
            # Gen 3 batch W27 (X3 Choice identity): the lock is the ORIGINAL actor's (its outer move), never the snatcher's
            # or the Magic Coat holder's: _w27_actor equals `side` on every lane that was not redirected.
            locked = _active(work.choice_move,work,_w27_actor)
            lock = (caller_acts & (caller_move!=table.struggle)
                & table.items.choice_band[_active(work.item,work,_w27_actor)] & (locked == 0))
            work = work._replace(choice_move=_set_active(work.choice_move,work,_w27_actor,jnp.where(lock,caller_move,locked)))
        if table.linked_traps is not None:
            if _lifecycle_trace:
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.LINK_TRAP,
                    acts & hit & table.linked_traps.move[move],active=live)
            work=linking.apply(work,side,move,table.linked_traps,eligible=acts & hit)
        if table.effects is not None:
            # Fidelity M2: Wrap's volatileStatus partiallytrapped (data/moves.ts:21091-21104, accuracy 85 from
            # data/mods/gen4/moves.ts:1515-1518), applied by runMoveEffects after the hit: never on a miss, Protect, an
            # immunity or a Substitute hit, and addVolatile fails on a fainted target and on one already trapped (no
            # onRestart: no new duration roll). Duration random(3,7) (data/mods/gen4/conditions.ts:110-118) = 3+draws[s][7],
            # the attacker's column: Wrap never also uses primary sleep, Encore or Signal Beam. -activate|T|move: Wrap.
            _wrap_set=(acts & hit & ~immune & ~hits_sub & table.effects.wrap[move]
                & (_active(work.hp,work,foe)>0) & (_active(work.partial_trap_counter,work,foe)==0))
            work=work._replace(partial_trap_counter=_set_active(work.partial_trap_counter,work,foe,
                jnp.where(_wrap_set,3+chance[:,7],_active(work.partial_trap_counter,work,foe))),
                partial_trap_source=_set_active(work.partial_trap_source,work,foe,
                    jnp.where(_wrap_set,work.active[rows,side],_active(work.partial_trap_source,work,foe))))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_wrap_set)
        if table.encore is not None:
            # Duration uses the existing uniform [0,4) status-duration column:
            # a dispatched Encore cannot also inflict a primary sleep status.
            queued=(order==0) & ~state.pending_residual & ~switches[rows,foe] & ~displaced[rows,foe]
            if _lifecycle_trace:
                from . import engine_encore_callbacks as encore_callbacks
                _encore_pending=None;_encore_capture=None
                if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.encore is not None:
                    _public_trace,_encore_pending=encore_callbacks.begin(_public_trace,work,foe,move,_direct_hit_context,
                        table.encore,eligible=acts & hit & (caller_move==move),secondary=acts & hit & ~immune,roll=chance[:,7],queued=queued)
            work=repeating.apply(work,foe,move,chance[:,7],table.encore,eligible=acts & hit,queued=queued)
            if _lifecycle_trace:
                _public_trace,_encore_capture=encore_callbacks.finish(_public_trace,_encore_pending,work)
                _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.ENCORE,
                    acts & hit & table.encore.move[move],active=live,captured_encore=_encore_capture)
        _nightmare_before=work   # Gen 3 batch W13: secondary statuses and their berry cures (secondaries.apply)
        if table.secondary is not None:
            effective_weather=work.weather
            if table.weather is not None:
                effective_weather=climate.effective(table.weather,work.weather,
                    work.ability[rows[:,None],sides,work.active],work.hp[rows[:,None],sides,work.active])
            # Gen 3 batch W15 (M11c.R1, R4): Tri Attack's 20% secondary is the existing `secondary` coordinate (Serene Grace
            # doubles it inside secondary.apply); only when it passes is the status sampled from the acting side's
            # random_power column (random_power.secondary_chance / secondary_status, v % 3 -> brn, par, frz), and the status
            # then goes through secondary.apply's existing law unchanged. Other rows keep their static chance and status.
            # Gen 3 batch W05: a W05 lane ran its secondaries per hit (the hit loop above); it is excluded here (Twineedle's
            # row is in table.secondary, so removing the exclusion would visibly re-run it).
            if _lifecycle_trace:
                work,_public_trace=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,
                    eligible=acts & hit & ~immune & ~_w05_move,effective_weather=effective_weather,
                    substitute_hit=hits_sub,item_table=table.items,_status_trace=_public_trace,
                    _secondary_status_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,_device_public=_device_public,
                    random_power_table=table.random_power,
                    random_power_draw=None if table.random_power is None else random_power_draws[rows,side])
            else:
                work=secondaries.apply(work,side,move,secondary_draws[rows,side],table.secondary,
                    eligible=acts & hit & ~immune & ~_w05_move,effective_weather=effective_weather,
                    substitute_hit=hits_sub,item_table=table.items,_device_public=_device_public,
                    random_power_table=table.random_power,
                    random_power_draw=None if table.random_power is None else random_power_draws[rows,side])
        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
        if table.secondary is not None:
            # Fidelity patch B: Iron Tail's Def drop, Steel Wing's and Meteor Mash's self boost and Signal Beam's
            # confusion, on the same roll (one secondary entry per move); confusion lasts 2+draws[s][7].
            work,_chance_secondary=secondaries.apply_chance_effects(work,side,move,secondary_draws[rows,side],chance[:,7],
                table.secondary,eligible=acts & hit & ~immune,substitute_hit=hits_sub,_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_chance_secondary)
            # Gen 3 batch W21: hit 1's King's Rock of every move that stopped after one hit, last of its secondaries and
            # before AfterHit (Knock Off). W05 lanes and a completed second hit had theirs per hit above.
            _w21_single=acts & hit & ~immune & ~_w05_move
            if table.damage_moves is not None:_w21_single&=~_second
            work,_w21_flinch=_w21_kings_rock(work,1,_w21_single,hits_sub)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_flinch)
        if table.items is not None:
            # Knock Off (gen4 moves.ts onAfterHit, inherited by Gen 3): AfterHit runs after the
            # secondaries and, in Gen 3, before DamagingHit; only for a damaged non-Substitute target,
            # with the attacker still up, also when the hit KOs. TakeItem: Sticky Hold blocks with
            # -activate (gen4 abilities.ts, no HP check). The item is gone for good (itemKnockedOff).
            _knock=(acts & hit & ~immune & ~hits_sub & table.items.knock_off[move]
                & (_active(work.item,work,foe)>0) & (_active(work.hp,work,side)>0))
            _sticky=_knock & table.items.sticky_hold[_active(work.ability,work,foe)]
            _knocked=_knock & ~_sticky
            if _device_public is not None:_device_knock_before=work
            work=work._replace(item=_set_active(work.item,work,foe,jnp.where(_knocked,0,_active(work.item,work,foe))),
                item_knocked=_set_active(work.item_knocked,work,foe,_active(work.item_knocked,work,foe) | _knocked))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_knock)
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,_sticky)
                device_public.knock_off(_device_public,_device_knock_before,work,foe,_knocked)
            # Gen 3 batch W24 (WIRE-RULINGS M10.R4-R5; g09 section 4.1): Thief and Covet (data/moves.ts:19318-19333, :3111-3127;
            # Gen 3 Thief data/mods/gen5/moves.ts:926-930, Gen 3 Covet data/mods/gen3/moves.ts:184-187, NO contact flag)
            # take at AfterHit, the Knock Off gate's AfterHit above: after the secondaries and before DamagingHit, for a
            # damaged non-Substitute target with the attacker still up; a target KO'd by the hit still loses its item. The
            # attacker must hold nothing; Sticky Hold blocks (-activate, gen4 abilities.ts); Mail lets them through
            # (item_transfer.take). takeItem never writes lastItem. setItem runs the received item's Start at once (a
            # received White Herb is used on a negative stage); a received Choice Band locks at this move's AfterMove
            # (data/mods/gen4/items.ts:33-39) onto the ORIGINAL caller's move, as the lock site above.
            _take=item_transfer.take(table.items,move,_active(work.item,work,side),_active(work.item,work,foe),
                _active(work.ability,work,foe),_active(work.hp,work,side),after_hit=acts & hit & ~immune & ~hits_sub)
            work=work._replace(item=_set_active(work.item,work,side,_take.user_item))
            work=work._replace(item=_set_active(work.item,work,foe,_take.target_item))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_take.taken|_take.sticky_blocked)
            if _device_public is not None:
                device_public.reveal_ability(_device_public,work,foe,_take.sticky_blocked)
                device_public.w24_unprojected(_device_public,_take.taken)
            work,_take_herb=_white_herb(work,table,side,_take.taken,_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_take_herb)
            _take_locked=_active(work.choice_move,work,side)
            _take_lock=(_take.taken & caller_acts & (caller_move!=table.struggle)
                & table.items.choice_band[_active(work.item,work,side)] & (_take_locked==0))
            work=work._replace(choice_move=_set_active(work.choice_move,work,side,jnp.where(_take_lock,caller_move,_take_locked)))
        if table.absorption is not None:
            # Gen 3 onDamagingHit follows secondaries: a frozen target cannot
            # receive this Fire hit's burn, then thaws. Original-catalog Fire
            # only (not Hidden Power Fire); Substitute damage does not thaw.
            # Focus Band at 1 HP preserves DamagingHit even when it caps damage at zero.
            thawed = (((dealt > 0) | _w21_band) & ~hits_sub & table.absorption.fire_thaws[move]
                & (_active(work.status,work,foe) == m.FRZ))
            if _lifecycle_trace:
                _public_trace=status_callbacks.unknown(_public_trace,thawed)
            work = work._replace(status=_set_active(work.status,work,foe,
                jnp.where(thawed,m.NONE,_active(work.status,work,foe))),
                status_counter=_set_active(work.status_counter,work,foe,
                    jnp.where(thawed,0,_active(work.status_counter,work,foe))))
        _nightmare_before=work   # Gen 3 batch W13: an Effect Spore sleep on the attacker (apply_contact) is a new sleep
        if table.secondary is not None:
            if _lifecycle_trace:
                # Gen 3 batch W05: a W05 lane ran its contact event per hit (the hit loop above): excluded here.
                work,_public_trace = secondaries.apply_contact(work,side,move,phazing_draws[rows,side],table.secondary,
                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,item_table=table.items,_status_trace=_public_trace,
                    _rough_skin_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,
                    _rough_skin_capture=(kernel_risks.CapturedDirectHit(_direct_hit_context,_direct_ticket,side,
                        work.active[rows,side],work.active[rows,foe],move,_direct_write)
                        if _direct_hit_context is not None and _direct_hit_registered else None),_device_public=_device_public,
                    sleep_roll=effect_draws[rows,side,2],infatuation_table=table.infatuation)
            else:
                # Fidelity tier D: an Effect Spore sleep lasts 2+effect[s][2], the attacker's column (secondary.apply_contact).
                work = secondaries.apply_contact(work,side,move,phazing_draws[rows,side],table.secondary,
                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,item_table=table.items,_device_public=_device_public,
                    sleep_roll=effect_draws[rows,side,2],infatuation_table=table.infatuation)
            # Gen 3 batch W06 (contract C5): an Effect Spore sleep while either active holds Uproar is refused inside
            # secondaries.apply_contact itself (no write, no berry), so every caller of it (W05's per-hit one too) is gated.
        work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
        if table.secondary is not None:
            if _lifecycle_trace:
                # Gen 3 batch W05: a W05 lane ran Color Change per hit (the hit loop above): excluded here.
                work,_public_trace=secondaries.apply_color_change(work,side,typ,table.secondary,
                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,_status_trace=_public_trace,
                    _direct_hit_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None,move=move,_device_public=_device_public)
            else:
                work=secondaries.apply_color_change(work,side,typ,table.secondary,
                    eligible=acts & hit & (dealt>0) & ~hits_sub & ~_w05_move,_device_public=_device_public)
        if _lifecycle_trace:work,_public_trace=_lum_update(work,table,live & move_context,_public_trace,_device_public=_device_public,_infatuation_update=False)
        else:work = _lum_update(work,table,live & move_context,_device_public=_device_public,_infatuation_update=False)
        # Gen3 applies contact DamagingHit (and immediate Lum cure) before
        # recoil. A source about to faint can still consume its berry first.
        if _recoil_context is not None:
            _recoil_before=recoil_callbacks.Before(work.active[rows,side],work.active[rows,foe],
                _active(work.ability,work,side),_active(work.hp,work,side),_active(work.max_hp,work,side),_active(work.status,work,side))
            _public_trace=kernel_risks.recoil_on_tape(_public_trace,recoil,active=live,
                pending=_recoil_pending,before=_recoil_before)
        elif _lifecycle_trace:
            _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.RECOIL,
                recoil>0,active=live)
        hp = jnp.maximum(0,_active(work.hp,work,side)-recoil)
        work = work._replace(hp=_set_active(work.hp,work,side,hp))
        if _device_public is not None:
            device_public.hp_line(_device_public,work,side,recoil>0,
                source_class=device_public.HP_ACTION)
        if _recoil_context is not None:
            _public_trace=recoil_callbacks.record_device(_public_trace,_recoil_pending,recoil_callbacks.Write(
                _recoil_before.actor_physical,_recoil_before.target_physical,_recoil_before.ability,
                _recoil_before.old_hp,_active(work.hp,work,side),_recoil_before.maximum,_recoil_before.status))
        if table.infatuation is not None:
            # Gen3 tryMoveHit Update follows recoil. A recoil KO cannot use
            # Mental Herb, unlike a Lum consumed immediately by a status event.
            work=infatuation.update(work,table.infatuation,eligible=live & move_context,source_update=_move_action_ran,
                _device_public=_device_public)
        # Gen 3 batch W09 (I1 rule 1, WIRE CONTRACT 1): the I1 berries eat at the post-hit Update AFTER recoil
        # (data/mods/gen3/scripts.ts:492), never at the pre-recoil Lum site above, so a recoil KO leaves them uneaten.
        # Engine mask for :490 (`if (!damage && damage !== 0) return damage`): the move acted, hit and was not immune, and
        # did not hit a Substitute (a Substitute hit returns undefined), and is not a Status move (Baton Pass switches
        # before the closing Update; other Status moves eat at _w09_end below). A multi-hit move (W05) also ran the :472
        # Update after each hit (_w05_update); its hits_sub here is the last hit's, whose moveHit value :490 reads.
        _w09_post_hit=live & move_context & acts & hit & ~immune & ~hits_sub
        if table.combat is not None:_w09_post_hit=_w09_post_hit & ~table.combat.status_move[move]
        if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_w09_post_hit,_public_trace,_device_public=_device_public)
        else:work=_w09_update(work,table,_w09_post_hit,_device_public=_device_public)
        if table.held_extra is not None:
            # Gen 3 batch W21 (WIRE-RULINGS I4.R4, X18): Shell Bell at AfterMoveSecondarySelf (data/items.ts:5682-5687), with
            # the user's CURRENT item and its HP after recoil: max(1, total // 8) of the HP the target lost over all hits,
            # nothing at 0 HP or full HP. It is a plain heal: Liquid Ooze answers only drain and Leech Seed effects.
            # Bide's release runs inside BeforeMove (bide_release=_w06_release), so no AfterMoveSecondarySelf runs.
            _w21_bell_hp,_w21_bell=held_rules.shell_bell(table.held_extra,_active(work.item,work,side),_w21_total,
                _active(work.hp,work,side),_active(work.max_hp,work,side),eligible=acts & hit & ~immune,
                bide_release=_w06_release)
            work=work._replace(hp=_set_active(work.hp,work,side,_w21_bell_hp))
            hp=jnp.where(_w21_bell,_w21_bell_hp,hp)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w21_bell)
            if _device_public is not None:
                device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),_w21_bell)
                device_public.hp_line(_device_public,work,side,_w21_bell,source_class=device_public.HP_ACTION)
        # Gen 3 batch W27 (M15.R4; X7 positions 13-14): a stolen or bounced copy's useMove ends here. AfterMove (Spit Up's
        # onAfterMove, White Herb, W14 Charge's onAfterMove, W10, W17, the faint handling and everything after) belong to
        # the ORIGINAL actor's runMove, so `side` / `foe` return to it; the HP snapshots the faint queue reads are re-read
        # in that orientation on the redirected lanes (identity elsewhere). Neither phazing nor Baton Pass is snatchable or
        # reflectable in the Gen 3 view.
        _w27_redirected=_w27_stolen | _w27_bounced
        side=_w27_actor
        foe=1-side
        hp=jnp.where(_w27_redirected,_active(work.hp,work,side),hp)
        foe_hp=jnp.where(_w27_redirected,_active(work.hp,work,foe),foe_hp)
        if table.stockpile is not None:
            # Gen 3 batch W16 (M09d.R1, X3): Spit Up's onAfterMove removeVolatile (data/moves.ts:17685-17687), a move
            # singleEvent of runMove's AfterMove (sim/battle-actions.ts:365-369), before the onAnyAfterMove White Herb
            # below. `_w16_executed` (taken after the Sleep Talk dispatch) is the executed move: a Spit Up chosen directly or
            # called by a successful Sleep Talk loses its layers after a hit, a miss, Protect, a Ghost immunity or its own
            # Try failure; an aborted Spit Up (BeforeMove) or one merely selected by a failed Sleep Talk keeps them. The
            # Spit Up user is the executing side (Snatch cannot steal Spit Up: no snatch flag).
            work=work._replace(stockpile_layers=_set_active(work.stockpile_layers,work,side,
                stockpiling.spit_up_after_move(table.stockpile,move,_active(work.stockpile_layers,work,side),
                    reached=_w16_executed)))
        # Fidelity WH: the move's runMove reached AfterMove (it passed BeforeMove and PP: caller_acts, a miss, a failure or a
        # charge turn included), so every active White Herb holder's onAnyAfterMove runs (sim/battle-actions.ts:311-312),
        # after all of the move's effects (recoil included) and before runMove's faintMessages: a holder at 0 HP cannot
        # use it, and a Destiny Bond KO below comes after the user's restore. The user's here; the target's after a drag
        # (below), since a dragged-out mon is no longer active at AfterMove and the drag's Intimidate comes after it.
        work,_herb=_white_herb(work,table,side,caller_acts,_device_public=_device_public)
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_herb)
        # Gen 3 batch W14 (M09c.R1, R2; X3, X21): Charge's onAfterMove / onMoveAborted (the Gen 8 rule Gen 3 inherits,
        # data/mods/gen8/moves.ts:59-73) remove it for any move other than Charge, whatever its type. AfterMove follows
        # useMove for every move that passed BeforeMove and PP (caller_acts: a miss, a failure, a Solar Beam charge turn,
        # and a Focus Punch that lost its focus at onTry, data/mods/gen4/moves.ts:521-534, included) and names the
        # executed move (_w14_executed); MoveAborted (_w14_aborted) names the chosen move. The no-PP return runs neither;
        # the switch-time Pursuit interception (useMove only, X21) never enters this loop, so it clears nothing. Placed at
        # the end of the move's effects, after its BasePower read. -end|USER|Charge|[silent]: the bag drops 'charge'.
        _w14_named=jnp.where(caller_acts,_w14_executed,caller_move)
        _w14_cleared=power_markers.clear_after_move(table.power_markers,_active(work.volatile,work,side),_w14_named,
            after_move=caller_acts,aborted=_w14_aborted) if table.power_markers is not None else None
        if _w14_cleared is not None:
            work=work._replace(volatile=_set_active(work.volatile,work,side,_w14_cleared.volatile))
            if _device_public is not None:
                device_public.volatile(_device_public,work,side,'charge',jnp.zeros_like(_w14_cleared.ended),_w14_cleared.ended)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w14_cleared.ended)
        if table.restrictions is not None:
            # Gen 3 batch W10 (WIRE-RULINGS M08.R2, X7 position 15): Grudge's onFaint in runMove's Gen <= 4 Faint loop
            # (sim/battle-actions.ts:404-410). The holder (the foe) fainted from this actor's move (every foe HP loss in the
            # actor's action is its move's, as for Destiny Bond below): effect = that Move, no futuremove. The source must
            # still have HP after its own recoil (`hp`, data/moves.ts:7905: an Explosion user or a recoil KO does not
            # trigger) and the source's THEN-CURRENT lastMove decides (the caller for a Sleep Talk call). The PP loss is
            # final: nothing later restores it, so a source that later faints keeps it. Residual, future, self and
            # other faints never reach this hook (the cause is FAINT_OTHER here). A W05 multi-hit move reaches it once,
            # after its whole hit loop, whichever hit fainted the holder.
            _w10_cause=jnp.where(acts & (_bond_foe_hp>0) & (_active(work.hp,work,foe)==0),
                restriction_rules.FAINT_DIRECT_MOVE,restriction_rules.FAINT_OTHER)
            _w10_grudge=restriction_rules.grudge_on_faint(table.restrictions,holder_volatile=_active(work.volatile,work,foe),
                cause=_w10_cause,source_hp=_active(work.hp,work,side),source_last_move=_active(work.last_move,work,side),
                source_moves=_active(work.moves,work,side),source_pp=_active(work.pp,work,side))
            work=work._replace(pp=_set_active(work.pp,work,side,_w10_grudge.pp))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w10_grudge.activated)
        # Destiny Bond onFaint: the bonded foe fainted from this actor's move (every foe HP loss in
        # the actor's action is its move's), so the attacker faints after it at faintMessages.
        # Residual, recoil, confusion or Liquid Ooze faints are not Move effects and never trigger.
        _bond_trigger=(acts & (_bond_foe_hp>0) & (_active(work.hp,work,foe)==0)
            & ((_active(work.volatile,work,foe)&jnp.uint32(DESTINY_BOND))!=0) & (_active(work.hp,work,side)>0))
        work=work._replace(hp=_set_active(work.hp,work,side,jnp.where(_bond_trigger,0,_active(work.hp,work,side))))
        hp=jnp.where(_bond_trigger,0,hp)
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_bond_trigger)
        if _device_public is not None:device_public.observe(_device_public,work,_bond_trigger,record_damage=False)
        if _device_public is not None:_device_weather_before=work
        if table.weather is not None:
            _forecast_before=work
            if _lifecycle_trace:
                weather,counter,_public_trace = climate.set_move(work.weather,work.weather_counter,
                    table.weather.move_weather[move],eligible=acts,_weather_trace=_public_trace,
                    _actor_side=side,_actor_physical=work.active[rows,side],_move_id=move)
            else:
                weather,counter = climate.set_move(work.weather,work.weather_counter,
                    table.weather.move_weather[move],eligible=acts)
            work = work._replace(weather=weather,weather_counter=counter)
            if _device_public is not None:device_public.weather(_device_public,_device_weather_before,work,acts,side=side)
            # Forecast: setWeather's eachEvent('WeatherChange') on both actives, mid-action: the foe's later move this
            # step meets the new forme. A same-weather move fails without the event (no change).
            work,_public_trace=_forecast(work,table,acts,weather_since=_forecast_before,_public_trace=_public_trace,
                _lifecycle=_lifecycle_trace,_device_public=_device_public)
        if table.entry is not None:
            old_layers = work.spikes[rows,foe]
            if _spikes_context is not None:
                _spikes_requested=acts & table.entry.spikes_move[move]
                _public_trace,_spikes_ticket=execution_accounting.open_attempt(_public_trace,
                    execution_accounting.Site.SPIKES_WRITE,side,active=_spikes_requested)
            work = work._replace(spikes=work.spikes.at[rows,foe].set(jnp.where(
                acts & table.entry.spikes_move[move],jnp.minimum(3,old_layers+1),old_layers)))
            if _spikes_context is not None:
                _spikes_write=spikes_callbacks.Write(foe,old_layers,
                    work.spikes[rows,foe],acts & hit & ~immune)
                _public_trace=spikes_callbacks.record_device(_public_trace,_spikes_ticket,side,
                    work.active[rows,side],move,_spikes_write,_spikes_context,requested=_spikes_requested)
            if _lifecycle_trace:
                _public_trace=kernel_risks.spikes_on_tape(_public_trace,
                    acts & table.entry.spikes_move[move],active=live,
                    captured=(kernel_risks.CapturedSpikes(_spikes_context,_spikes_ticket,side,
                        work.active[rows,side],move,_spikes_write) if _spikes_context is not None else None))
        moves_cancelled |= acts & ((foe_hp == 0) | (hp == 0))
        if _lifecycle_trace:
            _public_trace=self_destruct_callbacks.actor_faint(_public_trace,work)
        if _public_trace is not None:
            _public_trace = public_callbacks.faint(_public_trace,foe,work.active[rows,foe],
                eligible=acts & hit & ~hits_sub & (dealt>0) & (foe_hp==0))
        if _direct_hit_context is not None and _direct_hit_registered:
            _public_trace=direct_ko_callbacks.finish_device(_public_trace,_direct_ko_pending,
                _active(work.hp,work,side),work.hp[rows,foe],work.active[rows,side],work.active[rows,foe],
                recoil_after=(recoil_callbacks.Write(work.active[rows,side],work.active[rows,foe],_active(work.ability,work,side),
                    _recoil_before.old_hp,_active(work.hp,work,side),_active(work.max_hp,work,side),_active(work.status,work,side))if _recoil_context is not None else None))

        if _lifecycle_trace:
            _public_trace=self_destruct_callbacks.finish(_public_trace,work)

        # Target side's onAnyAfterMove runs at end of runMove (before runAction's forceSwitchFlag dragIn).
        work,_herb=_white_herb(work,table,foe,caller_acts,_device_public=_device_public)
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_herb)
        if _device_public is not None:
            device_public.public_move_state(_device_public,_device_move_before,work,side,move,caller_acts,
                w07_charge=None if table.two_turn is None else table.two_turn.charge)
            _device_drag_before=work
        if table.phazing is not None:
            _forecast_before=work
            _whirlwind_pending=None
            if _lifecycle_trace and _direct_hit_registered and _direct_hit_context.data.whirlwind is not None:
                from . import engine_whirlwind_callbacks as whirlwind_callbacks
                _public_trace,_whirlwind_pending=whirlwind_callbacks.begin(_public_trace,work,side,move,caller_move,chosen_slot,phazing_draws[rows,side],_direct_hit_context,table,
                    eligible=acts,hit=hit,immune=immune,protected=_risk_protected,absorbed=_risk_absorbed)
            if _device_public is not None:
                # Gen 3 batch W01 (amended): Roar keeps its own Soundproof block (phazing.soundproof_blocks), but that block is
                # Soundproof's onTryHit (data/mods/gen7/abilities.ts:98-106), run only after a passed accuracy roll and Protect
                # (data/mods/gen3/scripts.ts:386-397), before the drag's own bench check: it prints -immune|TARGET|[from]
                # ability: Soundproof, which reveals the ability as the generic gate above does. The drag's own eligibility.
                device_public.reveal_ability(_device_public,work,foe,acts & hit & (hp>0) & table.phazing.move[move]
                    & dragging.soundproof_blocks(table.phazing,move,_active(work.ability,work,foe)) & (_active(work.hp,work,foe)>0))
            _w26_dragged_member=work.active[rows,foe]   # Gen 3 batch W26: the mon a successful drag removes
            if _whirlwind_pending is not None:
                work,changed,hazard_ko,_public_trace=dragging.drag(work,foe,move,phazing_draws[rows,side],
                    table.phazing,table.entry,eligible=acts & hit & (hp>0),_public_trace=_public_trace,_whirlwind_pending=_whirlwind_pending)
            else:
                work,changed,hazard_ko=dragging.drag(work,foe,move,phazing_draws[rows,side],
                    table.phazing,table.entry,eligible=acts & hit & (hp>0))
            if table.copy is not None:
                # Gen 3 batch W26 (M13.R5): phazing.drag's entry.depart passes no copy table (phazing.py is outside this
                # batch), so the dragged-out mon's Mimic copies revert here, after that depart's Transform revert and before
                # anything can bring it back in this step. lastMoveUsed was already cleared by that depart.
                work=shift.mimic_departure(work,foe,_w26_dragged_member,changed,table.copy)
            if table.items is not None:
                # Target pin 24c80eef (#12374): dragIn calls switchIn (sim/battle-actions.ts:226 -> 162-166),
                # stripping any held item from a knocked-off entrant before Update/AfterMove (_lum_update/_white_herb).
                _drag_strip=changed & _active(work.item_knocked,work,foe) & (_active(work.item,work,foe)>0)
                work=work._replace(item=_set_active(work.item,work,foe,jnp.where(_drag_strip,0,_active(work.item,work,foe))))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_drag_strip)
            if _device_public is not None:device_public.drag(_device_public,_device_drag_before,work,foe,table.entry,changed)
            # Forecast, in Showdown's order: a dragged-out living Cloud Nine / Air Lock holder's End (before the entrant is
            # installed: the pre-drag weather, no suppressor on that side), then the entrant's runSwitch events.
            work,_public_trace=_forecast(work,table,changed,departed=(_forecast_before,foe),weather=_forecast_before.weather,
                _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)
            work,_public_trace=_forecast(work,table,changed,entered=(_forecast_before,foe),_public_trace=_public_trace,
                _lifecycle=_lifecycle_trace,_device_public=_device_public)
            # Showdown 24c80eef sim/battle-actions.ts:208-209: dragIn calls runSwitch immediately, so its
            # SwitchIn priority-0 White Herb restores a phazer's Intimidate drop at once.
            work,_herb=_white_herb(work,table,side,changed & ~hazard_ko,_device_public=_device_public)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_herb)
            displaced=displaced.at[rows,foe].set(displaced[rows,foe] | changed)
            moves_cancelled |= hazard_ko
            # dragIn -> switchIn (sim/battle-actions.ts:226): a dragged-in entrant's Spikes KO returns before runSwitch,
            # and the move action's closing Update does not run before the replacement request.
            _drag_update = changed & ~hazard_ko
            if _lifecycle_trace:work,_public_trace=_lum_update(work,table,changed,_public_trace,_device_public=_device_public,
                _source_update=_drag_update)
            else:work=_lum_update(work,table,changed,_device_public=_device_public,_source_update=_drag_update)
            # Gen 3 batch W09: the dragging move action's closing Update (sim/battle.ts:2988-2990), after dragIn's
            # immediate runSwitch; none after an entrant's Spikes KO (the replacement request returns first, :2981-2986).
            if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_drag_update,_public_trace,_device_public=_device_public)
            else:work=_w09_update(work,table,_drag_update,_device_public=_device_public)
            _w09_dragged=changed
        if table.baton is not None:
            bench_alive = jnp.any(
                (work.hp[rows,side] > 0) & (jnp.arange(6)[None,:] != work.active[rows,side,None]),axis=1)
            passed = acts & table.baton.move[move] & (hp > 0) & bench_alive
            if _lifecycle_trace:
                from . import engine_baton_pass_callbacks as baton_callbacks
                _public_trace,_baton_start=baton_callbacks.begin_start(_public_trace,work,side,move,caller_move,
                    _direct_hit_context if _direct_hit_registered else None,acts=acts,eligible=caller_acts)
            work = work._replace(baton_pass=work.baton_pass.at[rows,side].set(
                work.baton_pass[rows,side] | passed))
            if _lifecycle_trace:
                _public_trace=baton_callbacks.finish_start(_public_trace,_baton_start,work,passed,acts&hit&~immune)
            # Only a first ordinary action can leave an opposing action queued.
            # A resumed Baton is already the final original action.
            save_foe = passed & (order == 0) & ~state.pending_residual & ~switches[rows,foe]
            queued_actor = jnp.where(save_foe,foe,queued_actor)
            paused |= passed
            _w09_passed = passed
        # All move effects, including self-KO/recoil and forced-entry hazards,
        # finish before the original runAction faint queue is processed.
        # Forecast runs at this queue's suppressor End. A target KO precedes recoil/Destiny Bond; Explosion instead
        # queues the actor first. The second queued mon is still active even at zero HP (getAllActive checks fainted).
        work,_public_trace=_forecast(work,table,live & move_context,fainted_since=_faint_before_hp,
            queue_first=jnp.where(explodes,side,foe),_public_trace=_public_trace,
            _lifecycle=_lifecycle_trace,_device_public=_device_public)
        work=_clear_fainted_boosts(work,_faint_before_hp,eligible=live & move_context)
        if table.effects is not None and (table.transform is not None or table.copy is not None):
            # Gen < 5 eachEvent('Update') after this action, before the next mover (sim/battle.ts:465,2938).
            # Only Skill Swap can change both abilities. Cures are independent on a Speed tie.
            _user_update=_transform_copied if table.transform is not None else jnp.zeros_like(acts)
            if table.copy is None:
                _updates=((side,_user_update),)
            else:
                _user_update|=_user_changed
                _user_first=stored_speed[rows,side]>=stored_speed[rows,foe]
                _fast=jnp.where(_user_first,side,foe)
                _updates=((_fast,jnp.where(_user_first,_user_update,_foe_changed)),
                          (1-_fast,jnp.where(_user_first,_foe_changed,_user_update)))
            for _holder,_changed in _updates:
                _nightmare_before=work   # Gen 3 batch W13: a copied Insomnia / Vital Spirit wakes the holder
                work,_cured,_unconfused=shift.update_cure(work,_holder,_changed,table.entry)
                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_cured|_unconfused)
                if _device_public is not None:
                    # An acquired ability reveals no original ability. Transform claims are ignored.
                    device_public.reveal_ability(_device_public,work,_holder,_cured|_unconfused,original=False)
                    device_public.observe(_device_public,work,_cured)
                    device_public.confusion_end(_device_public,work,_holder,_unconfused)
        # Gen 3 batch W09 (WIRE-RULINGS X7.16): the move action's closing Update (sim/battle.ts:2988-2990: gen < 5, not
        # 'start', not a switch/instaswitch). It runs only when no replacement request returns first (:2981-2986): both
        # actives alive and no Baton Pass switch; a drag already ran it at the drag site. A cancelled, paused or displaced
        # action runs none (_move_action_ran), as the infatuation source test reads it. After the transform update_cure
        # above (holder subOrder: ability 7 before item 8, sim/battle.ts:974-989).
        _w09_end=(_move_action_ran & ~_w09_dragged & ~_w09_passed
            & jnp.all(work.hp[rows[:,None],sides,work.active]>0,axis=1))
        if _lifecycle_trace:work,_public_trace=_w09_update(work,table,_w09_end,_public_trace,_device_public=_device_public)
        else:work=_w09_update(work,table,_w09_end,_device_public=_device_public)
    # Gen 3 action-phase faints request replacement BEFORE the residual action.
    # A KO cancels queued moves; direct Baton retains at most one selected foe
    # move. Both pause residuals, including hazard-KO recovery chains.
    # Post-residual replacement requests stay separate.
    turn_context = live & (~replacement | state.pending_residual)
    parties_alive = jnp.all(jnp.any(work.hp>0,axis=2),axis=1)
    active_alive = jnp.all(work.hp[rows[:,None],sides,work.active]>0,axis=1)
    defer_residual = turn_context & parties_alive & (~active_alive | paused)
    residual_ready = turn_context & parties_alive & active_alive & ~paused
    if _lifecycle_trace:
        # Source runAction('residual') adds its blank separator before handlers.
        _public_trace=lifecycle_callbacks.action_end(_public_trace,residual_ready)
    if _lifecycle_trace and _weather_hp_context is not None:
        _weather_hp_record=weather_speed_profile.retain_frame_device(_weather_hp_record,work,
            _public_trace.stream_id,_weather_hp_context[1],_public_trace)
    # Snapshot before Wish(order7), weather(order8), and order10 handlers.
    end_speed = _speeds(work,table)
    # Gen 3 batch W21 (WIRE-RULINGS I4.R4): the registered residual guards know the queue's Speeds when each is a live Speed
    # up to the 10000 cap or Quick Claw's 65535, and distinct unless both holders are lucky (the frozen tie coin orders them).
    _w21_lucky_speed = end_speed==held_rules.QUICK_CLAW_SPEED
    _w21_speeds_known = (jnp.all((end_speed>0)&((end_speed<=held_rules.SPEED_CAP)|_w21_lucky_speed),axis=1)
        & ((end_speed[:,0]!=end_speed[:,1]) | jnp.all(_w21_lucky_speed,axis=1)))
    if _lifecycle_trace:_weather_pre_wish=work
    if _status_residual_context is not None:
        if _status_registered:
            _weather_hp_record=status_residual_callbacks.retain_profile_device(_weather_hp_record,
                work,_public_trace.stream_id,_status_residual_context.weather_profile_data,hypothetical=_hypothetical,eligible=residual_ready)
            _status_cached_speed_ok=(_w21_speeds_known
                & jnp.all(_status_residual_context.data.engine_binding==_status_residual_context.weather_profile_data.engine_binding)
                & jnp.all(_status_residual_context.data.source_binding==_status_residual_context.weather_profile_data.source_binding))
            _status_queue=status_residual_callbacks.capture_queue_device(_public_trace,
                _status_residual_context.data,work.hp[rows[:,None],sides,work.active],
                work.status[rows[:,None],sides,work.active],end_speed,eligible=residual_ready)
    if _leftovers_context is not None:
        if _leftovers_registered:
            _weather_hp_record=leftovers_callbacks.retain_profile_device(_weather_hp_record,
                work,_public_trace.stream_id,_leftovers_context.weather_profile_data,hypothetical=_hypothetical,eligible=residual_ready)
            # Actual source cache, not a resample after Speed Boost/pinch.
            # The cap guard keeps original getStat's 10000 clamp inactive even
            # when an installed weather ability doubles a bounded live Speed.
            _leftovers_cached_speed_ok=(_w21_speeds_known
                & jnp.all(_leftovers_context.data.engine_binding==_leftovers_context.weather_profile_data.engine_binding)
                & jnp.all(_leftovers_context.data.source_binding==_leftovers_context.weather_profile_data.source_binding))
    if table.side_conditions is not None:
        # Gen 3 batch W04: the side residuals, orders 1 Reflect, 2 Light Screen, 3 Mist, 4 Safeguard (data/mods/gen4/
        # moves.ts:1140, :759, :938, :1178), before Wish (7) and weather (8): each counter loses 1, and one reaching 0
        # ends (-sideend; sim/battle.ts:530-537). Side handlers need no live holder. Each side's decrement is independent,
        # so the shuffled message order of equal side handlers (sim/battle.ts:414-427) changes no state and reads no draw.
        _w04_tick=side_rules.residual_tick(side_rules.from_state(work),
            eligible=residual_ready & jnp.all(jnp.any(work.hp > 0,axis=2),axis=1))
        work=side_rules.to_state(work,_w04_tick.counters)
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
            jnp.any(jnp.stack([jnp.any(_ended,axis=1) for _ended in _w04_tick.ended]),axis=0))
    if table.sustain is not None:
        ordinary = residual_ready & jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)
        for side in range(2):
            if _lifecycle_trace:
                from . import engine_self_move_callbacks as self_move_callbacks
                _wish_context=_direct_hit_context if _direct_hit_context is not None and _direct_hit_registered else None
                if _wish_context is not None and _wish_context.data.self_move is not None:
                    _public_trace,_wish_tick_pending=self_move_callbacks.begin(_public_trace,work,side,_wish_context.data.self_move.move_ids[2],_wish_context,code=self_move_callbacks.WISH_TICK,eligible=ordinary)
                else:
                    _wish_tick_pending=None
                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,execution_accounting.Site.WISH,side,active=ordinary & (work.wish_counter[:,side]>0))
            if _device_public is not None:_device_wish_before=work
            wish = recovery.wish_residual(_active(work.hp,work,side),_active(work.max_hp,work,side),
                work.wish_counter[:,side],eligible=ordinary)
            work = work._replace(hp=_set_active(work.hp,work,side,wish.hp),
                wish_counter=work.wish_counter.at[:,side].set(wish.counter))
            if _device_public is not None:device_public.wish(_device_public,side,ordinary,
                resolved=ordinary & (wish.hp>_active(_device_wish_before.hp,_device_wish_before,side)))
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,
                    ordinary & (wish.hp>_active(_device_wish_before.hp,_device_wish_before,side)),
                    source_class=device_public.HP_PRE_ITEM)
            if _lifecycle_trace:
                _public_trace,_wish_tick_capture=self_move_callbacks.finish(_public_trace,_wish_tick_pending,work)
    if table.weather is not None:
        ordinary = residual_ready & jnp.all(jnp.any(work.hp > 0,axis=2),axis=1)
        _forecast_before=work
        if _lifecycle_trace:
            weather,counter,_public_trace = climate.residual_clock(work.weather,work.weather_counter,
                eligible=ordinary,_weather_trace=_public_trace)
        else:
            weather,counter = climate.residual_clock(work.weather,work.weather_counter,eligible=ordinary)
        work = work._replace(weather=weather,weather_counter=counter)
        # Forecast: clearWeather's eachEvent('WeatherChange') when the clock ends the weather (no chip follows then).
        work,_public_trace=_forecast(work,table,ordinary,weather_since=_forecast_before,_public_trace=_public_trace,
            _lifecycle=_lifecycle_trace,_device_public=_device_public)
        active_abilities = work.ability[rows[:,None],sides,work.active]
        active_hp = work.hp[rows[:,None],sides,work.active]
        effective_weather = climate.effective(table.weather,weather,active_abilities,active_hp)
        if _lifecycle_trace:
            _weather_segment_before_count=_public_trace.count
            _weather_pre_writes=work  # actual AFTER Wish/clock, BEFORE either HP write
        # The field weather handler runs Weather on BOTH actives before
        # faintMessages/checkWin. A double last-mon weather KO is a Gen 3 tie.
        _faint_before_hp=work.hp
        for side in range(2):
            if _lifecycle_trace:_weather_old_hp=_active(work.hp,work,side)
            if _device_public is not None:_device_weather_old_hp=_active(work.hp,work,side)
            _w07_chip_eligible=ordinary
            if table.two_turn is not None:
                # Gen 3 batch W07 (M04.R2): a Dig / Dive holder's onImmunity skips sandstorm and hail damage
                # (data/moves.ts:3613-3615, :3782-3784; sim/battle.ts:2150), read from its REAL charge_move. The lifecycle
                # observers do not model the skip: fail closed on a skipped holder in any weather.
                _w07_weather_immune=two_turn_rules.weather_immune(table.two_turn,_active(work.charge_move,work,side))
                _w07_chip_eligible=ordinary & ~_w07_weather_immune
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,ordinary & _w07_weather_immune)
            hp = climate.chip(table.weather,effective_weather,_active(work.types,work,side),
                _active(work.ability,work,side),_active(work.hp,work,side),
                _active(work.max_hp,work,side),eligible=_w07_chip_eligible)
            work = work._replace(hp=_set_active(work.hp,work,side,hp))
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,ordinary & (hp<_device_weather_old_hp),
                    source_class=device_public.HP_PRE_ITEM)
            if _lifecycle_trace:
                _weather_before_count=_public_trace.count
                _public_trace=weather_effect_callbacks.weather_chip(_public_trace,side,work.active[rows,side],
                    _weather_old_hp,hp,_active(work.max_hp,work,side),_active(work.status,work,side),weather,
                    eligible=ordinary&(hp<_weather_old_hp),_defer_own_unknown=_weather_observer_context is not None)
                _public_trace=weather_order_callbacks.annotate_weather_chip(_public_trace,_weather_before_count,
                    side,work.active[rows,side],end_speed[:,0],end_speed[:,1],
                    eligible=ordinary&(hp<_weather_old_hp),_defer_own_unknown=_weather_observer_context is not None)
        if _lifecycle_trace:
            if _weather_observer_context is not None:
                _weather_segment=weather_hp_segment.order_segment_device(_public_trace,
                    _weather_segment_before_count,_weather_pre_wish,work,end_speed,
                    _weather_hp_record,_weather_observer_context[1],eligible=ordinary,
                    pre_writes_state=_weather_pre_writes,hypothetical=_hypothetical)
                _public_trace=_weather_segment.tape
                _weather_hp_record=_weather_segment.record
        work=_clear_fainted_boosts(work,_faint_before_hp,eligible=ordinary)
    # Selected order10/priority0 handlers snapshot SPEED before suborder; ability boosts do not re-sort the queued handlers.
    # Equal-speed Speed Boost(3), Leftovers(4), seed(5), status(6) use independent ties. Fidelity M2 (design 2.3):
    # partiallytrapped (subOrder 9, events 8-9) and Yawn (19, events 12-13) join the list (14 events; Encore moves to 10-11).
    # Showdown's comparePriority sorts by speed, then subOrder (sim/battle.ts:404-411); the multiplier is 64 as 2*19+1 > 31,
    # and the old events keep their relative order (subOrder*2+tie <= 29 < 32). An equal-Speed Wrap pair takes effect[0][3];
    # the inert Yawn pair (each handler touches only its holder) the fixed tie `sides`. The constants live in residual_order:
    # a position is a rank of all 14 keys and the loop never reorders (its invariants a, b), so POSITIONS gates each handler.
    # Gen 3 batch W13 (WIRE-RULINGS M09b.R1, X12): Ingrain (subOrder 1), Nightmare (7) and Curse (8) join as events 14-19
    # (20 events), each pair tied by its own residual_ties column; the multiplier 64 still exceeds the span 2*19+1-2 = 37.
    # Gen 3 batch W10 (M08.R5): Taunt (subOrder 15) joins as events 22-23 (24 events), its pair tied by column 4.
    _all_positions = _lifecycle_trace and table.entry is None   # R2: lifecycle mode without Speed Boost's accounting call
    event_sides = jnp.array(residual_order.EVENT_SIDES)
    event_suborder = jnp.array(residual_order.EVENT_SUBORDER)
    tie = jnp.concatenate((draws[:,1,0,None] ^ sides,
        draws[:,0,9,None] ^ sides,draws[:,0,10,None] ^ sides,draws[:,1,9,None] ^ sides,
        effect_draws[:,0,3,None] ^ sides,draws[:,1,11,None] ^ sides,
        jnp.broadcast_to(sides,(draws.shape[0],2)),
        # Gen 3 batch W13 (X12): events 14-19, Ingrain, Nightmare, Curse, each pair on its own residual_ties column
        # (RESIDUAL_TIE_COLUMN: 0, 1, 2), never an existing draws/effect column.
        residual_tie_draws[:,0,None] ^ sides,residual_tie_draws[:,1,None] ^ sides,
        residual_tie_draws[:,2,None] ^ sides,
        # Gen 3 batch W06 (M03.R5; WAVE-PLAN v3.1 W13 residual_ties column 3 = Uproar): events 20-21, the Uproar pair
        # (order 10, subOrder 11), on residual_ties column 3 (UPROAR_RESIDUAL_TIE_COLUMN); no fresh stream.
        residual_tie_draws[:,UPROAR_RESIDUAL_TIE_COLUMN,None] ^ sides,
        # Gen 3 batch W10 (X12): events 22-23, Taunt (10/15), on the frozen residual_ties column 4 (RESIDUAL_TIE_COLUMN).
        residual_tie_draws[:,4,None] ^ sides),axis=1)
    event_keys = residual_order.event_key(end_speed[:,event_sides],event_suborder[None,:],tie)
    event_order = jnp.argsort(event_keys,axis=1)
    for order in range(residual_order.EVENTS):
        _faint_before_hp=work.hp
        event = event_order[:,order]
        side = event % 2
        ability_event = residual_order.is_kind(event,'ability')
        heal_event = residual_order.is_kind(event,'heal')
        seed_event = residual_order.is_kind(event,'seed')
        status_event = residual_order.is_kind(event,'status')
        wrap_event = residual_order.is_kind(event,'wrap')
        encore_event = residual_order.is_kind(event,'encore')
        yawn_event = residual_order.is_kind(event,'yawn')
        ingrain_event = residual_order.is_kind(event,'ingrain')
        nightmare_event = residual_order.is_kind(event,'nightmare')
        curse_event = residual_order.is_kind(event,'curse')
        uproar_event = residual_order.is_kind(event,'uproar')
        taunt_event = residual_order.is_kind(event,'taunt')   # Gen 3 batch W10
        battle_continues = jnp.all(jnp.any(work.hp > 0, axis=2), axis=1)
        eligible = residual_ready & battle_continues
        if _device_public is not None:_device_residual_before=work
        hp = _active(work.hp,work,side)
        if _status_residual_context is not None:
            if _status_registered:
                _weather_hp_record=status_residual_callbacks.retain_profile_device(_weather_hp_record,
                    work,_public_trace.stream_id,_status_residual_context.weather_profile_data,hypothetical=_hypothetical,eligible=eligible)
        # R2: like Wrap and Yawn (R1), the older handlers run only at the positions their events can sort to. Elsewhere the
        # kind mask is all false: a handler writes back what it read and enters, appends and refuses nothing. Lifecycle mode
        # skips those accounting calls too; one with a false mask only re-ORs the ledger's sticky refusal into the tape.
        # Since Gen 3 batch W13, position 0 always holds an Ingrain event (its subOrder 1 is the lowest) and
        # POSITIONS['ability'] is 1, 2, 3, 13 (12 before W10's Taunt pair; 11 before W06), so lifecycle mode also emits
        # this gate at position 0. There ability_event is all false: Speed Boost's accounting call only performs that OR,
        # before any position-0 reader of the tape refusal (Encore's kernel-risk branch below), and Shed Skin cures,
        # boosts and reveals nothing (step_with_chance refuses a device observer in lifecycle mode). Without the entry
        # table _all_positions keeps them all.
        if (order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)):
            if table.entry is not None:
                boosts = _active(work.boosts,work,side)
                speed_boost = (eligible & ability_event & (hp > 0)
                    & (work.active_turns[rows,side] > 0)
                    & table.entry.speed_boost[_active(work.ability,work,side)])
                if _lifecycle_trace:
                    # The attempt exists at stage+6 too, even if min leaves no write.
                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,
                        execution_accounting.Site.SPEED_BOOST,side,active=speed_boost)
                boosts = boosts.at[:,4].set(jnp.where(speed_boost,jnp.minimum(6,boosts[:,4]+1),boosts[:,4]))
                work = work._replace(boosts=_set_active(work.boosts,work,side,boosts))
            if _device_public is not None and table.entry is not None:
                device_public.reveal_ability(_device_public,work,side,speed_boost & (_active(work.boosts,work,side)[:,4]!=_active(_device_residual_before.boosts,_device_residual_before,side)[:,4]))
            # f76228a1: Gen3 inherits Gen4 order 10/subOrder 3 and the base 33/100 cure.
            # This shares the ability pair with Speed Boost, but has no active-turn restriction.
            # end_speed was frozen before the loop: curing paralysis cannot reorder this queue.
            if table.entry is not None and table.entry.shed_skin is not None:
                _shed_skin_cure=(eligible & ability_event & (hp>0) & (_active(work.status,work,side)!=m.NONE)
                    & table.entry.shed_skin[_active(work.ability,work,side)] & (shed_skin_draws[rows,side]<33))
                if _lifecycle_trace:
                    _public_trace=status_callbacks.unknown(_public_trace,_shed_skin_cure)
                _nightmare_before=work
                work=work._replace(**{name:_set_active(getattr(work,name),work,side,
                    jnp.where(_shed_skin_cure,jnp.zeros_like(_active(getattr(work,name),work,side)),_active(getattr(work,name),work,side)))
                    for name in ('status','status_counter','sleep_skipped','rest_origin')})
                work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)   # W13: a Shed Skin sleep cure
                if _device_public is not None:
                    device_public.reveal_ability(_device_public,work,side,_shed_skin_cure)
                    device_public.observe(_device_public,work,_shed_skin_cure)
            # Gen 3 batch W23 (A2; WIRE-RULINGS "W23: A2", X12 "Rain Dish, 10/3"): Rain Dish's onResidual (order 10, subOrder
            # 3, onWeather undefined: data/mods/gen3/abilities.ts:189-199) is the third handler of this ability pair, no new
            # event or tie. The weather is evaluated HERE, on the current actives (the order-8 clock above has already run,
            # so Rain Dance's last turn gives none; a living Air Lock / Cloud Nine on either side suppresses it), as is the
            # holder's current ability. A living holder in effective rain heals baseMaxhp/16: battle.heal raises it to 1 and
            # caps it at the missing HP, nothing at full HP (sim/battle.ts:2294-2336). No activeTurns gate. A positive heal
            # alone prints -heal|X|hp|[from] ability: Rain Dish (pre-item), so it alone reveals the ability.
            if table.entry is not None and table.entry.rain_dish is not None and table.weather is not None:
                _rain_dish_weather=climate.effective(table.weather,work.weather,work.ability[rows[:,None],sides,work.active],
                    work.hp[rows[:,None],sides,work.active])
                _rain_dish_old=_active(work.hp,work,side);_rain_dish_max=_active(work.max_hp,work,side)
                _rain_dish_attempt=(eligible & ability_event & (_rain_dish_old>0) & (_rain_dish_weather==climate.RAIN)
                    & table.entry.rain_dish[_active(work.ability,work,side)])
                _rain_dish_heal=_rain_dish_attempt & (_rain_dish_old<_rain_dish_max)
                _rain_dish_new=jnp.where(_rain_dish_heal,
                    jnp.minimum(_rain_dish_max,_rain_dish_old+jnp.maximum(1,_rain_dish_max//16)),_rain_dish_old)
                if _lifecycle_trace:
                    # No owned emitter: the attempt (a full-HP one too) is recorded unhandled, as Speed Boost's is.
                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,
                        execution_accounting.Site.RAIN_DISH,side,active=_rain_dish_attempt)
                work=work._replace(hp=_set_active(work.hp,work,side,_rain_dish_new))
                # The shared heal/status HP write below stores where(heal_event, healed, hp) at this position (its elif
                # included): refresh the local so it carries the heal. The identity wherever Rain Dish did not heal. The
                # holder's 10/4 berry (Gen 3 batch W19) is a LATER event of this loop, so its threshold reads this healed HP.
                hp=jnp.where(_rain_dish_heal,_rain_dish_new,hp)
                if _device_public is not None:
                    device_public.reveal_ability(_device_public,work,side,_rain_dish_heal)
                    device_public.hp_line(_device_public,work,side,_rain_dish_heal,source_class=device_public.HP_PRE_ITEM)
        healed = hp
        if _leftovers_context is not None:
            # Literal BEFORE values precede both the numerical heal and item
            # consumption. No final item/state reconstruction or amount formula.
            _leftovers_physical=work.active[rows,side]
            _leftovers_item=_active(work.item,work,side)
            _leftovers_old_hp=hp
            _leftovers_maximum=_active(work.max_hp,work,side)
            _leftovers_status=_active(work.status,work,side)
            if _leftovers_registered:
                _weather_hp_record=leftovers_callbacks.retain_profile_device(_weather_hp_record,
                    work,_public_trace.stream_id,_leftovers_context.weather_profile_data,hypothetical=_hypothetical,eligible=eligible)
        if order in residual_order.POSITIONS['heal'] or _all_positions:   # R2: elsewhere heal_event is all false (healed stays hp)
            if table.items is not None:
                if _lifecycle_trace:
                    _execution_item=_active(work.item,work,side)
                    _execution_leftovers_requested=(eligible & heal_event & (hp>0)
                        & table.items.leftovers[_execution_item])
                    _execution_old_heal_hp=hp
                    _public_trace,_execution_leftovers_ticket=execution_accounting.open_attempt(
                        _public_trace,execution_accounting.Site.LEFTOVERS,side,
                        active=_execution_leftovers_requested)
                    _pinch_pending=None
                    if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.pinch_item is not None:
                        _public_trace,_pinch_pending=pinch_callbacks.begin(_public_trace,work,side,
                            _execution_item,_active(work.boosts,work,side),hp,_active(work.max_hp,work,side),
                            table.items,_direct_hit_context,eligible=eligible & heal_event)
                    else:
                        _public_trace=execution_accounting.unhandled_attempt(_public_trace,
                            execution_accounting.Site.PINCH_ITEM,side,
                            active=eligible & heal_event & (hp>0)
                            & (hp*4<=_active(work.max_hp,work,side)) & (table.items.pinch_stat[_execution_item]>=0))
                    if _leftovers_context is not None:
                        if _leftovers_registered and _leftovers_context.no_output_tables is not None:
                            _execution_full_hp_before=_leftovers_no_output.capture_before_device(
                                _public_trace,_execution_leftovers_ticket,work,event,_weather_hp_record,
                                _leftovers_context.no_output_tables,
                                requested=_execution_leftovers_requested&(hp==_active(work.max_hp,work,side)),hypothetical=_hypothetical)
                healed = held.leftovers_heal(table.items,_active(work.item,work,side),hp,
                    _active(work.max_hp,work,side),eligible=eligible & heal_event)
                if _device_public is not None:
                    device_public.reveal_item(_device_public,work,side,_active(work.item,work,side),eligible & heal_event & (healed>hp))
                _w24_pinch_before=_active(work.item,work,side)
                item,boosts=held.consume_pinch(table.items,_w24_pinch_before,
                    _active(work.boosts,work,side),hp,_active(work.max_hp,work,side),
                    eligible=eligible & heal_event)
                work=work._replace(item=_set_active(work.item,work,side,item),
                    boosts=_set_active(work.boosts,work,side,boosts))
                work=_w24_record(work,side,_w24_pinch_before,item!=_w24_pinch_before)   # W24: a pinch berry's eatItem (site 4)
                # Gen 3 batch W19 (WIRE-RULINGS "W19: I2"; X7 position 17): Oran, Sitrus and the five flavour berries in the
                # SAME existing residual 10/4 "heal" event pair as Leftovers and the pinch berries (residual_order.py:30-40):
                # one handler per side, both tied orders, no new event and no new tie. One held item per holder, so this
                # never meets a Leftovers heal or a pinch eat on the same holder. Eat at hp*2 <= max_hp on a living active;
                # heal through the shared HP write below; a disliked flavour starts confusion through the existing start
                # (2 + item_pick[side] % 4, read iff the Start runs; Own Tempo and an existing confusion block it, Safeguard
                # does not). The item clears through the existing residual item write.
                _w19_item_before=_active(work.item,work,side)
                _w19=berry_rules.consume_i2_berry(table.items,_w19_item_before,hp,_active(work.max_hp,work,side),
                    _active(work.nature,work,side),_active(work.confusion_counter,work,side),
                    (table.secondary.own_tempo[_active(work.ability,work,side)] if table.secondary is not None
                        else jnp.zeros(hp.shape,jnp.bool_)),
                    item_pick_draws[rows,side],eligible=eligible & heal_event)
                healed=jnp.where(_w19.eaten,_w19.hp,healed)
                if _device_public is not None:
                    device_public.reveal_item(_device_public,work,side,_w19_item_before,_w19.eaten)
                work=work._replace(item=_set_active(work.item,work,side,_w19.item),
                    confusion_counter=_set_active(work.confusion_counter,work,side,_w19.confusion))
                work=_w19_i2_eat_site_hook(work,side,_w19)
                if _device_public is not None:
                    device_public.volatile(_device_public,work,side,'confusion',jnp.ones_like(_w19.started),_w19.started)
                if _lifecycle_trace:
                    # No owning lifecycle receipt exists for the I2 eat lines yet: every eat is UNKNOWN (fail closed).
                    _public_trace=status_callbacks.unknown(_public_trace,_w19.eaten)
                # Gen 3 batch W20 (I3, unrefused now that W18 FOCUS_ENERGY, W19 item_pick and W24 last_item are all wired):
                # Lansat and Starf, the same residual 10/4 handler slot (held_extra.consume_pinch_extra). Starf reads W19's
                # item_pick stream (replayed on resume); every real eat writes last_item (W24 site 9).
                if table.held_extra is not None:
                    _w20_item_before=_active(work.item,work,side)
                    _w20=held_rules.consume_pinch_extra(table.held_extra,_w20_item_before,
                        _active(work.boosts,work,side),_active(work.volatile,work,side),hp,_active(work.max_hp,work,side),
                        item_pick_draws[rows,side],eligible=eligible & heal_event)
                    work=work._replace(item=_set_active(work.item,work,side,_w20.item),
                        boosts=_set_active(work.boosts,work,side,_w20.boosts),
                        volatile=_set_active(work.volatile,work,side,_w20.volatile))
                    work=_w24_record(work,side,_w20_item_before,_w20.eaten)   # W20 + W24: Lansat / Starf eatItem (site 9)
                    if _device_public is not None:
                        device_public.volatile(_device_public,work,side,'focusenergy',
                            (_active(work.volatile,work,side)&jnp.uint32(FOCUS_ENERGY))!=0,_w20.focus_started)
                    if _lifecycle_trace:   # no FULL callback for these eats: the frame is refused, never silently admitted
                        _public_trace=status_callbacks.unknown(_public_trace,_w20.eaten)
                if _device_public is not None:device_public.item_changes(_device_public,_device_residual_before,work,eligible & heal_event)
                if _lifecycle_trace:
                    _public_trace=pinch_callbacks.finish(_public_trace,_pinch_pending,item,boosts)
                if _leftovers_context is not None:
                    if _leftovers_registered:
                        _weather_hp_record=leftovers_callbacks.retain_profile_device(_weather_hp_record,
                            work,_public_trace.stream_id,_leftovers_context.weather_profile_data,hypothetical=_hypothetical,
                            eligible=eligible & heal_event)
        if order in residual_order.POSITIONS['status'] or _all_positions:   # R2: elsewhere status_event is all false
            if _lifecycle_trace:
                _execution_status=_active(work.status,work,side)
                _execution_status_requested=(eligible & status_event & (hp>0)
                    & ((_execution_status==m.BRN)|(_execution_status==m.PSN)|(_execution_status==m.TOX)))
                if _status_residual_context is not None and _status_registered:
                    _public_trace,_execution_status_ticket=execution_accounting.open_attempt(_public_trace,
                        execution_accounting.Site.STATUS_RESIDUAL,side,active=_execution_status_requested)
                else:
                    _public_trace=execution_accounting.unhandled_attempt(_public_trace,
                        execution_accounting.Site.STATUS_RESIDUAL,side,active=_execution_status_requested)
            if _status_residual_context is not None:
                # Literal BEFORE values at this exact numerical assignment. The
                # kernel-site ticket may capture its exact appended span later;
                # no ticket is consumed or physically qualified by this write.
                _status_physical=work.active[rows,side]
                _status_old_hp=_active(work.hp,work,side)
                _status_maximum=_active(work.max_hp,work,side)
                _status_old_status=_active(work.status,work,side)
                _status_old_counter=_active(work.status_counter,work,side)
                if _status_registered:
                    _status_lethal_pending=status_residual_callbacks.begin_lethal_device(_public_trace,work,
                        _execution_status_ticket,side,_status_residual_context.data,requested=_execution_status_requested)
                if _status_registered:
                    _weather_hp_record=status_residual_callbacks.retain_profile_device(_weather_hp_record,
                        work,_public_trace.stream_id,_status_residual_context.weather_profile_data,hypothetical=_hypothetical,
                        eligible=_execution_status_requested)
            residual = m.major_status_residual(hp,
                _active(work.max_hp, work, side), _active(work.status, work, side),
                _active(work.status_counter, work, side), active=eligible & status_event)
            work = work._replace(hp=_set_active(work.hp, work, side,jnp.where(heal_event,healed,residual.hp)),
                status_counter=_set_active(work.status_counter, work, side, residual.counter))
        elif order in residual_order.POSITIONS['heal']:
            # R2: no status event sorts here. major_status_residual with active all false deals 0 and returns the counter,
            # so the shared write above reduces to the heal's HP (the counter write is the identity).
            work = work._replace(hp=_set_active(work.hp,work,side,jnp.where(heal_event,healed,hp)))
        if _device_public is not None:
            # Leftovers has its own source-local notification. This baseline
            # update prevents a later status loss being netted against healing.
            if order in residual_order.POSITIONS['heal'] or _all_positions:device_public.observe(_device_public,work,eligible & heal_event)
            if order in residual_order.POSITIONS['status'] or _all_positions:
                device_public.hp_line(_device_public,work,side,
                    eligible & status_event & (residual.hp<hp),source_class=device_public.HP_POST_ITEM)
        if order in residual_order.POSITIONS['heal'] or _all_positions:
            if _leftovers_context is not None:
                if _leftovers_registered and _leftovers_context.no_output_tables is not None:
                    if table.items is not None:
                        _execution_full_hp_after=_leftovers_no_output.finish_device(_execution_full_hp_before,
                            _public_trace,work,_weather_hp_record,_leftovers_context.no_output_tables,hypothetical=_hypothetical)
                        _public_trace=execution_accounting.capture_leftovers_full_hp(_public_trace,
                            _execution_full_hp_after,no_output_tables=_leftovers_context.no_output_tables)
                        # Only this exact entered full-HP branch uses its typed
                        # no-output receipt; failed proofs remain sticky/unhandled.
                        _execution_leftovers_requested &= ~_execution_full_hp_before.requested
        if order in residual_order.POSITIONS['status'] or _all_positions:
            if _status_residual_context is not None:
                # Read AFTER the SAME HP/counter write, before later handlers. No
                # damage/stage formula, final-state reconstruction or faint event.
                _status_new_hp=_active(work.hp,work,side)
                _status_defer=False
                if _status_registered:
                    _weather_hp_record=status_residual_callbacks.retain_profile_device(_weather_hp_record,
                        work,_public_trace.stream_id,_status_residual_context.weather_profile_data,hypothetical=_hypothetical,
                        eligible=_execution_status_requested)
                    # Selected kernel-event coverage only. Original-hook/history
                    # equivalence is deliberately not inferred from speed membership.
                    _status_singleton_ok=status_residual_callbacks.singleton_queue_matches(_public_trace,
                        _status_residual_context.data,_status_queue,side,_status_physical,_status_old_hp,_active(work.status,work,side))
                    _status_guard_valid=(_profile_qualified(_weather_hp_record) & (_status_cached_speed_ok|_status_singleton_ok)
                        & ((_public_trace.refusal&~public_callbacks.UNINSTRUMENTED)==0))
                    from . import engine_outcome_diagnostics as _residual_diagnostics
                    _public_trace=_residual_diagnostics.record_residual_on_tape(_public_trace,
                        side,_status_physical,_profile_qualified(_weather_hp_record),_status_cached_speed_ok,
                        end_speed,_status_guard_valid,active=_execution_status_requested)
                    _status_defer=_status_guard_valid
                    _status_lethal_write=status_residual_callbacks.LethalWrite(_status_lethal_pending,work,_status_guard_valid)
                _public_trace=status_residual_callbacks.record_status_residual_device(_public_trace,
                    side,_status_physical,_status_old_hp,_active(work.hp,work,side),_status_maximum,
                    _status_old_status,_status_old_counter,_active(work.status_counter,work,side),
                    _status_residual_context.data,eligible=eligible & status_event & (_status_old_hp>0)
                    & ((_status_old_status==m.BRN)|(_status_old_status==m.PSN)|(_status_old_status==m.TOX)),
                    _defer_own_unknown=_status_defer,_lethal_write=_status_lethal_write if _status_registered else None)
                if _status_registered:
                    _status_lethal_requested=_status_lethal_pending.requested&(_status_new_hp==0)
                    _public_trace=status_residual_callbacks.finish_lethal_device(_public_trace,_status_lethal_write)
                    _status_execution=getattr(_public_trace,'execution',None)
                    if _status_execution is not None:
                        _status_ledger=execution_accounting.unhandled(_status_execution.ledger,
                            _execution_status_ticket,active=_execution_status_requested & ~_status_guard_valid,
                            tables=_status_execution.tables)
                        _public_trace=execution_accounting._put_context(_public_trace,_status_ledger,_status_execution)
                    _public_trace=execution_accounting.capture_status_residual_write(_public_trace,
                        _execution_status_ticket,requested=_execution_status_requested & _status_guard_valid & ~_status_lethal_requested,
                        positive_write=(_status_new_hp<_status_old_hp)&(_status_new_hp>0))
        if order in residual_order.POSITIONS['heal'] or _all_positions:
            if _leftovers_context is not None:
                # Record immediately AFTER this exact HP assignment. The immutable
                # Diagnostic mode retains UNKNOWN. The registered actual context
                # defers ONLY this new emitter latch; all prior refusals survive.
                _leftovers_new_hp=_active(work.hp,work,side)
                _leftovers_defer=False
                if _leftovers_registered:
                    _weather_hp_record=leftovers_callbacks.retain_profile_device(_weather_hp_record,
                        work,_public_trace.stream_id,_leftovers_context.weather_profile_data,hypothetical=_hypothetical,
                        eligible=eligible & heal_event)
                    _leftovers_defer=_profile_qualified(_weather_hp_record) & _leftovers_cached_speed_ok
                _public_trace=leftovers_callbacks.record_leftovers_heal_device(_public_trace,
                    side,_leftovers_physical,_leftovers_item,_leftovers_old_hp,_leftovers_new_hp,
                    _leftovers_maximum,_leftovers_status,_leftovers_context.data,
                    eligible=eligible & heal_event & (_leftovers_new_hp>_leftovers_old_hp),
                    _defer_own_unknown=_leftovers_defer)
            if _lifecycle_trace:
                if table.items is not None:
                    _public_trace=execution_accounting.capture_leftovers_write(_public_trace,
                        _execution_leftovers_ticket,requested=_execution_leftovers_requested,
                        positive_write=_active(work.hp,work,side)>_execution_old_heal_hp)
        if order in residual_order.POSITIONS['seed'] or _all_positions:   # R2: elsewhere seed_event is all false
            if table.sustain is not None:
                foe = 1-side
                if _lifecycle_trace:
                    from . import engine_leech_seed_callbacks as leech_callbacks
                    _leech_pending=None;_leech_capture=None;_leech_heal_pending=None
                    _leech_registered=(_direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.leech_seed is not None)
                    if _leech_registered:
                        _public_trace,_leech_pending=leech_callbacks.begin_drain(_public_trace,work,side,
                            _direct_hit_context,eligible=eligible & seed_event)
                    else:
                        _execution_seed_attempt=(eligible & seed_event & (_active(work.hp,work,side)>0)
                            & ((_active(work.volatile,work,side)&_execution_leech_seed)!=0))
                        _public_trace=execution_accounting.unhandled_attempt(_public_trace,
                            execution_accounting.Site.LEECH_DRAIN,side,active=_execution_seed_attempt)
                        _public_trace=execution_accounting.unhandled_attempt(_public_trace,
                            execution_accounting.Site.LEECH_HEAL,foe,
                            active=_execution_seed_attempt & (_active(work.hp,work,foe)>0))
                drained = recovery.leech(_active(work.hp,work,side),_active(work.max_hp,work,side),
                    _active(work.volatile,work,side),_active(work.hp,work,foe),_active(work.max_hp,work,foe),
                    eligible=eligible & seed_event)
                if table.damage_moves is not None:
                    # Liquid Ooze on Leech Seed (gen4 abilities.ts liquidooze onSourceTryHeal, inherited by Gen 3:
                    # 'leechseed' is in canOoze): the seeder takes the drained amount instead of healing it, also at full
                    # HP (TryHeal runs before heal's full-HP check), and the seeded Ooze holder is revealed.
                    _seed_amount=_active(work.hp,work,side)-drained.hp
                    _seed_ooze=(_seed_amount>0) & table.damage_moves.liquid_ooze[_active(work.ability,work,side)]
                    drained=drained._replace(recipient_hp=jnp.where(_seed_ooze,
                        jnp.maximum(0,_active(work.hp,work,foe)-_seed_amount),drained.recipient_hp))
                    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_seed_ooze)
                work = work._replace(hp=_set_active(work.hp,work,side,drained.hp))
                if _lifecycle_trace:
                    _public_trace,_leech_capture=leech_callbacks.finish_drain(_public_trace,_leech_pending,work,drained)
                    _public_trace,_leech_heal_pending=leech_callbacks.begin_heal(_public_trace,work,_leech_capture)
                work = work._replace(hp=_set_active(work.hp,work,foe,drained.recipient_hp))
                if _device_public is not None:
                    device_public.hp_line(_device_public,work,side,
                        eligible & seed_event & (drained.hp<_active(_device_residual_before.hp,_device_residual_before,side)),
                        source_class=device_public.HP_UNKNOWN)
                    device_public.hp_line(_device_public,work,foe,
                        eligible & seed_event & (drained.recipient_hp!=_active(_device_residual_before.hp,_device_residual_before,foe)),
                        source_class=device_public.HP_UNKNOWN)
                    # -damage|seeder|..|[from] ability: Liquid Ooze|[of] holder (B2 attributes the ability to the holder).
                    if table.damage_moves is not None:device_public.reveal_ability(_device_public,work,side,_seed_ooze)
                if _lifecycle_trace:
                    _public_trace,_leech_heal_capture=leech_callbacks.finish_heal(_public_trace,_leech_heal_pending,work)
        if order in residual_order.POSITIONS['wrap']:   # R1: elsewhere no wrap event sorts here (wrap_event is all false)
            # Fidelity M2: partiallytrapped's residual (data/mods/gen4/conditions.ts:110-118, data/mods/gen5/conditions.ts:
            # 8-23). fieldEvent lowers the duration first; at 0 its onEnd ends it (-end|X|Wrap|[partiallytrapped], no damage)
            # (sim/battle.ts:515-523). Otherwise a trapper that is not the foe's active, has fainted or has activeTurns 0
            # releases it silently; else the holder takes baseMaxhp/16, at least 1 (spreadDamage's clamp). A duration d thus
            # gives d-1 ticks. A fainted holder's handler is skipped.
            _wrap_counter=_active(work.partial_trap_counter,work,side);_wrap_source=_active(work.partial_trap_source,work,side)
            _wrap_holder=eligible & wrap_event & (_active(work.hp,work,side)>0) & (_wrap_counter>0)
            _wrap_held=((_wrap_source==work.active[rows,1-side]) & (_active(work.hp,work,1-side)>0)
                & (work.active_turns[rows,1-side]>0))
            _wrap_tick=_wrap_holder & (_wrap_counter>1) & _wrap_held
            _wrap_end=_wrap_holder & ~_wrap_tick
            _wrap_hp=_active(work.hp,work,side)
            _wrap_damage=jnp.minimum(_wrap_hp,jnp.maximum(1,_active(work.max_hp,work,side)//16))
            work=work._replace(hp=_set_active(work.hp,work,side,jnp.where(_wrap_tick,_wrap_hp-_wrap_damage,_wrap_hp)),
                partial_trap_counter=_set_active(work.partial_trap_counter,work,side,
                    jnp.where(_wrap_tick,_wrap_counter-1,jnp.where(_wrap_end,0,_wrap_counter))),
                partial_trap_source=_set_active(work.partial_trap_source,work,side,jnp.where(_wrap_end,-1,_wrap_source)))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_wrap_holder)
            if _device_public is not None:
                device_public.hp_line(_device_public,work,side,_wrap_tick,source_class=device_public.HP_POST_ITEM)
        if order in residual_order.POSITIONS['yawn']:   # R1: elsewhere no yawn event sorts here (yawn_event is all false)
            # Fidelity M2: Yawn's countdown (data/moves.ts:21156-21167; no onResidual, a duration only). At 0 its onEnd
            # prints -end|X|move: Yawn|[silent] and calls trySetStatus('slp', source): a statused holder stays as it is
            # (setStatus of its own status fails silently), Sleep Clause Mod refuses it while another living member sleeps
            # from a foe (the source is the foe; data/rulesets.ts:1386-1401), Insomnia and Vital Spirit refuse it (onSetStatus),
            # and Safeguard is not consulted. slp's onStart (data/mods/gen3/conditions.ts) rolls random(2,6) with no active
            # move: 2+effect[side][2], the drowsy mon's side. A Lum Berry cures it at once (AfterSetStatus).
            _yawn_counter=_active(work.yawn_counter,work,side)
            _nightmare_before=work   # W13: the Yawn sleep and its after_status_event (Lum) below, synced after both
            _yawn_holder=eligible & yawn_event & (_active(work.hp,work,side)>0) & (_yawn_counter>0)
            work=work._replace(yawn_counter=_set_active(work.yawn_counter,work,side,jnp.where(_yawn_holder,_yawn_counter-1,_yawn_counter)))
            from .effects import sleep_clause_blocked as _yawn_clause
            _yawn_sleep=(_yawn_holder & (_yawn_counter==1) & (_active(work.status,work,side)==m.NONE)
                & ~_yawn_clause(work,side))
            if table.secondary is not None:
                _yawn_sleep&=~table.secondary.ability_immunity[_active(work.ability,work,side),m.SLP]
            if table.locked_moves is not None:
                # Gen 3 batch W06 (M03.R4, contract C5): Yawn's end trySetStatus('slp') fails while any active holds Uproar;
                # the Yawn volatile still ends (its counter fell above).
                _w06_yawn_blocked=_yawn_sleep & locks.sleep_blocked(locks.holds_uproar(active_lock(work)))
                _yawn_sleep&=~_w06_yawn_blocked
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w06_yawn_blocked)
            work=work._replace(status=_set_active(work.status,work,side,jnp.where(_yawn_sleep,m.SLP,_active(work.status,work,side))),
                status_counter=_set_active(work.status_counter,work,side,
                    jnp.where(_yawn_sleep,2+effect_draws[rows,side,2],_active(work.status_counter,work,side))),
                sleep_skipped=_set_active(work.sleep_skipped,work,side,jnp.where(_yawn_sleep,0,_active(work.sleep_skipped,work,side))),
                rest_origin=_set_active(work.rest_origin,work,side,_active(work.rest_origin,work,side) & ~_yawn_sleep))
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_yawn_holder)
            if table.secondary is not None:
                if _lifecycle_trace:
                    work,_public_trace=secondaries.after_status_event(work,1-side,side,jnp.full_like(side,m.SLP),table.secondary,
                        applied=_yawn_sleep,item_table=table.items,_status_trace=_public_trace,_device_public=_device_public)
                else:
                    work=secondaries.after_status_event(work,1-side,side,jnp.full_like(side,m.SLP),table.secondary,
                        applied=_yawn_sleep,item_table=table.items,_device_public=_device_public)
            elif _device_public is not None:device_public.observe(_device_public,work,_yawn_sleep)
            work=_nightmare_sync(_nightmare_before,work,_device_public=_device_public)
        if order in residual_order.POSITIONS['ingrain']:   # W13: elsewhere no ingrain event sorts here
            # Gen 3 batch W13: Ingrain's onResidual (data/moves.ts:9629-9631; 10/1, data/mods/gen4/moves.ts:703-704). A living
            # ROOTED holder below max HP heals max(1, floor(maxhp/16)), capped: -heal|X|hp|[from] Ingrain (bare name; a pre-item
            # HP line: belief.py's pre-item tag list). Silent at full HP (sim/battle.ts:2308). A fainted holder is skipped.
            if table.residual_volatiles is not None:
                _ingrain=residual_volatiles.ingrain_residual(_active(work.volatile,work,side),_active(work.hp,work,side),
                    _active(work.max_hp,work,side),eligible=eligible & ingrain_event)
                work=work._replace(hp=_set_active(work.hp,work,side,_ingrain.hp))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,eligible & ingrain_event
                    & ((_active(work.volatile,work,side)&jnp.uint32(residual_volatiles.ROOTED))!=0))
                if _device_public is not None:
                    device_public.hp_line(_device_public,work,side,_ingrain.amount>0,source_class=device_public.HP_PRE_ITEM)
        if order in residual_order.POSITIONS['nightmare']:   # W13: elsewhere no nightmare event sorts here
            # Gen 3 batch W13: Nightmare's onResidual (data/moves.ts:12725-12728; 10/7, data/mods/gen4/moves.ts:991-992):
            # max(1, floor(maxhp/4)), capped at the HP: -damage|X|hp|[from] Nightmare (post-item, belief.py:2570). The residual
            # does not re-check sleep; the bit is cleared wherever the sleep ends (_nightmare_sync).
            if table.residual_volatiles is not None:
                _nightmare=residual_volatiles.nightmare_residual(_active(work.volatile,work,side),_active(work.hp,work,side),
                    _active(work.max_hp,work,side),eligible=eligible & nightmare_event)
                work=work._replace(hp=_set_active(work.hp,work,side,_nightmare.hp))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_nightmare.amount>0)
                if _device_public is not None:
                    device_public.hp_line(_device_public,work,side,_nightmare.amount>0,source_class=device_public.HP_POST_ITEM)
        if order in residual_order.POSITIONS['curse']:   # W13: elsewhere no curse event sorts here
            # Gen 3 batch W13: Curse's onResidual (data/moves.ts:3303-3305; 10/8, data/mods/gen4/moves.ts:284-285):
            # max(1, floor(maxhp/4)), capped: -damage|X|hp|[from] Curse (post-item, belief.py:2571).
            if table.residual_volatiles is not None:
                _curse=residual_volatiles.curse_residual(_active(work.volatile,work,side),_active(work.hp,work,side),
                    _active(work.max_hp,work,side),eligible=eligible & curse_event)
                work=work._replace(hp=_set_active(work.hp,work,side,_curse.hp))
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_curse.amount>0)
                if _device_public is not None:
                    device_public.hp_line(_device_public,work,side,_curse.amount>0,source_class=device_public.HP_POST_ITEM)
        if order in residual_order.POSITIONS['uproar']:   # W06: elsewhere no uproar event sorts here
            # Gen 3 batch W06 (M03.R5): Uproar's residual at order 10, subOrder 11 (data/mods/gen4/moves.ts:1487-1488): the
            # duration falls; at 0 onEnd (-end|X|Uproar); else onResidual deletes it after Struggle and prints [upkeep].
            if table.locked_moves is not None:
                _w06_uproar_live=eligible & uproar_event & (_active(work.hp,work,side)>0)
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                    _w06_uproar_live & locks.holds_uproar(active_lock(work,side)))
                _w06_uproar,_=locks.uproar_residual(table.locked_moves,active_lock(work,side),eligible=_w06_uproar_live,
                    used_struggle=_active(work.last_move,work,side)==table.struggle)
                work=_lock_put(work,side,_w06_uproar)
        if order in residual_order.POSITIONS['taunt']:   # W10: elsewhere no taunt event sorts here
            # Gen 3 batch W10 (WIRE-RULINGS M08.R5): Taunt's residual, order 10 / subOrder 15 (data/mods/gen4/moves.ts:
            # 1413-1414): the duration falls; at 0 it ends silently (gen3 :629-631). A fainted holder is skipped. Each
            # tick touches only its holder, so the pair's order (residual_ties column 4) changes no state.
            if table.restrictions is not None:
                _w10_tauntee=eligible & taunt_event & (_active(work.hp,work,side)>0) & (_active(work.taunt_counter,work,side)>0)
                _w10_tick=restriction_rules.taunt_tick(_active(work.taunt_counter,work,side),
                    eligible=eligible & taunt_event & (_active(work.hp,work,side)>0))
                work=work._replace(taunt_counter=_set_active(work.taunt_counter,work,side,_w10_tick.counter))
                # The counter BEFORE the tick decides: the tick that ends the Taunt is UNKNOWN too (fail closed).
                if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w10_tauntee)
        # R2: in lifecycle mode Encore runs at every position (its kernel-risk branch counts each visit).
        if order in residual_order.POSITIONS['encore'] or _lifecycle_trace:
            if table.encore is not None:
                if _lifecycle_trace:
                    from . import engine_encore_callbacks as encore_callbacks
                    _encore_residual_pending=None;_encore_residual_capture=None
                    _encore_attempt=eligible & encore_event & (_active(work.hp,work,side)>0) & (_active(work.encore_counter,work,side)>0)
                    if _direct_hit_context is not None and _direct_hit_registered and _direct_hit_context.data.encore is not None:
                        _public_trace,_encore_residual_pending=encore_callbacks.begin(_public_trace,work,side,
                            jnp.zeros_like(side),_direct_hit_context,table.encore,eligible=_encore_attempt,residual=True)
                work=repeating.residual(work,side,eligible=eligible & encore_event)
                if _lifecycle_trace:
                    _public_trace,_encore_residual_capture=encore_callbacks.finish(_public_trace,_encore_residual_pending,work)
                    _public_trace=kernel_risks.branch_on_tape(_public_trace,kernel_risks.Branch.ENCORE,
                        _encore_attempt,active=live,captured_encore=_encore_residual_capture)
        else:
            # R2: no Encore event sorts here. residual() with eligible all false keeps the counter and sets encore_move to
            # where(counter > 0, encore_move, 0), which clears only a stale move; that clear stays, as at every position.
            if table.encore is not None:
                work=work._replace(encore_move=_set_active(work.encore_move,work,side,
                    jnp.where(_active(work.encore_counter,work,side)>0,_active(work.encore_move,work,side),0)))
        # fieldEvent runs faintMessages after EACH callback. Preserve a Forecast reveal even when Castform faints in
        # a later callback, and latch its lifecycle refusal before later residual handlers qualify their writes.
        if order in (residual_order.POSITIONS['seed'] | residual_order.POSITIONS['status'] | residual_order.POSITIONS['wrap']
                | residual_order.POSITIONS['nightmare'] | residual_order.POSITIONS['curse']):   # W13: two more damaging kinds
            work,_public_trace=_forecast(work,table,eligible,fainted_since=_faint_before_hp,_public_trace=_public_trace,
                _lifecycle=_lifecycle_trace,_device_public=_device_public)
        work=_clear_fainted_boosts(work,_faint_before_hp,eligible=eligible)
    if table.future_attack is not None:
        # Gen 3 batch W08 (M07; WIRE-RULINGS X12 order 11, X14): the futuremove slot condition's Residual visit
        # (data/mods/gen4/conditions.ts:134-137 onResidualOrder 11), after the order-10 list and before Perish (12). A
        # slot condition's effectHolder is the slot's Pokemon, so the two sides sort by the occupants' Speed (the same
        # end_speed snapshot as the order-10 and Perish passes); an exact tie is the order-11 pair's own coordinate,
        # W13's residual_ties column 6 (residual_tie_draws, already key-derived when absent and the saved copy on a resumed
        # turn). Each visit decrements the duration and at 0 runs onEnd
        # (sim/battle.ts:530-537, data/conditions.ts:400-426): no hit into a fainted slot; else the hit through
        # trySpreadMoveHit (Invulnerability, then the stored accuracy with held_extra.accuracy_hit), the Substitute by
        # X23's whole-number rule, the HP write with no Endure / Protect / Wonder Guard / type immunity, then the hit
        # loop's eachEvent('Update') (sim/battle-actions.ts:1030). Focus Band (held_extra column 12) is refused by
        # ported/m07.json until W21, so no Focus Band step here.
        # Verdict W08 AMEND (faint resolution): the expiry takes fieldEvent's duration branch, which `continue`s past
        # the loop's resolveFaints (sim/battle.ts:530-537 against 578-583); Gen 3's hit loop resolves no faint
        # (sim/battle-actions.ts:1039 is gen >= 5); the end handler's checkWin (data/conditions.ts:425) reads pokemonLeft,
        # which only faintMessages lowers (sim/battle.ts:2617, 2676-2686). So a delayed KO is QUEUED (_w08_pending): the
        # zero-HP mon stays active with its ability, boosts and weather suppression until the next handler that is not
        # an expiry resolves it (_resolve_queued_faints): the other slot's non-expiring visit here, a Perish tick that does
        # not end below, or the post-Perish point after White Herb. The battle cannot end between the two visits, so the
        # pass's gate is taken once.
        if table.held_extra is None:
            raise ValueError('W08: the future_attack rows require the held_extra accuracy table')
        _w08_table=table.future_attack
        _w08_first=jnp.where(end_speed[:,0]!=end_speed[:,1],(end_speed[:,1]>end_speed[:,0]).astype(jnp.int32),
            residual_tie_draws[:,residual_order.FUTURE_TIE_COLUMN] & 1)
        # The Residual event reached order 11 in a battle not yet ended (an earlier handler's resolveFaints/checkWin).
        _w08_continues=residual_ready & jnp.all(jnp.any(work.hp>0,axis=2),axis=1)
        _w08_pass_hp=work.hp
        _w08_pending=jnp.zeros(work.active.shape,bool)
        _w08_queue_first=_w08_first
        for order in range(2):
            side=jnp.where(order==0,_w08_first,1-_w08_first)
            _w08_source_side=1-side
            _w08_live=_w08_continues & (work.future_counter[rows,side]>0)
            _w08_source=work.future_source[rows,side]
            _w08_source_slot=jnp.clip(_w08_source,0,5)
            # Still in Showdown's active list (not `.fainted`): alive, or zero HP with its delayed KO still queued. HP > 0
            # alone is not that test: a queued KO keeps its ability and boosts until the faint resolves.
            _w08_present=(work.hp[rows[:,None],sides,work.active]>0) | _w08_pending
            # The stored source's CURRENT accuracy stage: 0 once it has left the field or its faint has resolved
            # (switch-out and faintMessages both run clearVolatile, which resets its boosts: sim/pokemon.ts:1530-1539).
            _w08_source_on_field=((_w08_source>=0) & (work.active[rows,_w08_source_side]==_w08_source_slot)
                & _w08_present[rows,_w08_source_side])
            _w08_source_accuracy=jnp.where(_w08_source_on_field,work.boosts[rows,_w08_source_side,_w08_source_slot,5],0)
            # The source's Compound Eyes is RETAINED off the field and after a faint (verdict W08: source handlers are
            # collected explicitly, sim/battle.ts:1091-1092; Gen 3 ignoringAbility has no inactive test,
            # sim/pokemon.ts:879-885). Its identity is the CURRENT one: an active's ability (a copy counts, a queued KO
            # included), else the base ability, because clearVolatile at a switch-out or a resolved faint restores
            # this.ability = this.baseAbility (sim/pokemon.ts:1545), so a previously copied ability no longer counts.
            _w08_compound_eyes=jnp.zeros_like(_w08_live)
            if table.combat is not None:
                _w08_source_ability=jnp.where(_w08_source_on_field,work.ability[rows,_w08_source_side,_w08_source_slot],
                    work.base_ability[rows,_w08_source_side,_w08_source_slot])
                _w08_compound_eyes=(_w08_source>=0) & table.combat.compound_eyes[_w08_source_ability]
            _w08_sand_veil=jnp.zeros_like(_w08_live)
            if table.weather is not None:
                # sim/field.ts suppressingWeather skips only a `.fainted` active: a queued KO still suppresses.
                _w08_weather=climate.effective(table.weather,work.weather,
                    work.ability[rows[:,None],sides,work.active],
                    jnp.where(_w08_pending,1,work.hp[rows[:,None],sides,work.active]))
                _w08_sand_veil=table.weather.sand_veil[_active(work.ability,work,side)] & (_w08_weather==climate.SAND)
            # Gen 3 batch W07 on W08 (M04 x M07): a semi-invulnerable occupant (Fly / Dig / Dive / Bounce) blocks the
            # order-11 impact at trySpreadMoveHit's Invulnerability event, unless the stored source is locked on (below).
            # Foresight is read from the occupant's volatile bit, as the W05 loop reads it.
            _w08_invulnerable=(two_turn_rules.semi_invulnerable(table.two_turn,_active(work.charge_move,work,side))
                if table.two_turn is not None else jnp.zeros_like(_w08_live))
            _w11_delayed_sure=jnp.zeros_like(_w08_live)
            if table.markers is not None:
                # Gen 3 batch W11 on W08 (WIRE-RULINGS M09a.R1, X11): the lock of the STORED source against the slot's
                # CURRENT occupant bypasses Invulnerability and the accuracy roll (data/moves.ts:10420-10426). A source that
                # left the field or whose faint has resolved holds no lock (clearVolatile), though its bit is only cleared
                # at the end of this step. Lock-On itself expires in the unnumbered tail, after this order-11 impact.
                _w11_delayed_sure=marker_rules.sure_hit_pair(work.volatile,work.lock_on_target,_w08_source_side,
                    _w08_source_slot,work.active[rows,side],targeted=_w08_source_on_field)
                _w08_invulnerable=_w08_invulnerable & ~_w11_delayed_sure
            _w08_stored_move=work.future_move[rows,side]
            _w08_r=delayed.residual(_w08_table,delayed_accuracy_draws[rows,side],
                counter=work.future_counter[rows,side],stored_move=_w08_stored_move,
                stored_damage=work.future_damage[rows,side],stored_source=_w08_source,
                target_hp=_active(work.hp,work,side),target_substitute_hp=_active(work.substitute_hp,work,side),
                eligible=_w08_continues,invulnerable=_w08_invulnerable,
                target_foresight=(_active(work.volatile,work,side) & jnp.uint32(_W05_FORESIGHT))!=0,
                held_table=table.held_extra,target_item=_active(work.item,work,side),
                source_accuracy_stage=_w08_source_accuracy,target_evasion_stage=_active(work.boosts,work,side)[:,6],
                compound_eyes=_w08_compound_eyes,sand_veil=_w08_sand_veil,sure_hit=_w11_delayed_sure)
            _w08_hp=_active(work.hp,work,side)
            # Gen 3 batch W21 x W08 (I4.R1/R5): Focus Band on the delayed impact (column 12, landing target's own row;
            # Endure skips futuremove, so enduring=False; Substitute hits do not run Damage, so eligible=_w08_r.hits_mon).
            _w08_band=held_rules.focus_band_event(table.held_extra,_active(work.item,work,side),_w08_hp,_w08_r.mon_damage,
                held_rules.focus_band_delayed_roll(held_extra_draws[rows,side]),enduring=jnp.zeros_like(_w08_live),
                substitute_hit=jnp.zeros_like(_w08_live),eligible=_w08_r.hits_mon).activated
            _w08_cap=jnp.where(_w08_band,held_rules.capacity(_w08_hp,focus_band=True),_w08_hp)
            _w08_dealt=jnp.where(_w08_r.hits_mon,jnp.minimum(_w08_cap,_w08_r.mon_damage),0)
            work=work._replace(future_counter=work.future_counter.at[rows,side].set(_w08_r.counter),
                future_move=work.future_move.at[rows,side].set(_w08_r.move),
                future_damage=work.future_damage.at[rows,side].set(_w08_r.damage),
                future_source=work.future_source.at[rows,side].set(_w08_r.source),
                substitute_hp=_set_active(work.substitute_hp,work,side,jnp.where(_w08_r.hits_sub,_w08_r.substitute_hp,
                    _active(work.substitute_hp,work,side))),
                hp=_set_active(work.hp,work,side,_w08_hp-_w08_dealt))
            if table.locked_moves is not None:
                # Gen 3 batch W06 on W08 (M03.R4 x M07): a landed delayed hit is a Move Damage event on a Bide holder
                # (data/moves.ts:1286-1291), adding dealt HP and recording the original caster party index (_w08_source);
                # a Substitute hit adds nothing and a fainting holder is cleared by the faint union below.
                work=_lock_put(work,side,locks.bide_accumulate(table.locked_moves,active_lock(work,side),
                    damage=_w08_dealt,source=_w08_source,landed=_w08_r.hits_mon & (_w08_dealt>0)))
            if table.power_markers is not None:   # Rage: delayed Future Sight / Doom Desire Hit event
                work,_=_rage_hit(work,table,side,_w08_r.hits_mon,_device_public=_device_public)
            if table.callers is not None:
                # Gen 3 batch W25 x W08 (P14, M12.R5): gotAttacked for a landed delayed impact (Substitute included) with
                # source = the SETTER's party index, active or not (caller_wire.record_hit W08 HOOK); prev_* keeps the
                # turn's ordinary hit, which turn_start_trim promotes if the setter is no longer active.
                work=caller_wire.write_record(work,caller_rules.record_attack(caller_wire.read_record(work),side,
                    work.active[rows,side],_w08_stored_move,_w08_source,_w08_r.hits_mon | _w08_r.hits_sub))
            # A delayed KO joins the faint queue (spreadDamage's faint() only queues it).
            _w08_ko=_w08_r.hits_mon & (_w08_hp>0) & (_w08_dealt>=_w08_hp)
            _w08_queue_first=jnp.where(_w08_ko & ~jnp.any(_w08_pending,axis=1),side,_w08_queue_first)
            _w08_pending=_w08_pending | (_w08_ko[:,None] & (sides==side[:,None]))
            # No lifecycle receipt owns -end|TARGET|move: Future Sight, the -miss or the delayed -damage: fail closed.
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_w08_live)
            if _device_public is not None:
                # The delayed -damage is an UNTAGGED residual-phase line after the holder's order-10 item slot: the host
                # reader classifies it as an unrecognized residual source and discards the pre-item snapshot
                # (src/pokezero/belief.py:2677-2688); the device's HP_UNKNOWN does the same
                # (engine_device_negative_items.hp_line, discard). HP_ACTION would overwrite the snapshot with post-item
                # damage and rule out a true Leftovers holder that was at full HP at its slot.
                device_public.hp_line(_device_public,work,side,_w08_r.hits_mon & (_w08_dealt>0),
                    source_class=device_public.HP_UNKNOWN)
                device_public.observe(_device_public,work,_w08_r.due)
            # The hit loop's own Update point after a successful delayed hit (Substitute included: HIT_SUBSTITUTE is not
            # false), running the existing Update handlers (Lum Berry, infatuation's Update, and W09's I1 berries),
            # before the next handler.
            if _lifecycle_trace:
                work,_public_trace=_lum_update(work,table,_w08_r.lands,_public_trace,_device_public=_device_public)
                work,_public_trace=_w09_update(work,table,_w08_r.lands,_public_trace,_device_public=_device_public)
            else:
                work=_lum_update(work,table,_w08_r.lands,_device_public=_device_public)
                work=_w09_update(work,table,_w08_r.lands,_device_public=_device_public)
            # Only a visit that does not expire reaches fieldEvent's resolveFaints (sim/battle.ts:582): there an earlier
            # queued delayed KO resolves (Forecast at its suppressor's End, boosts reset). An expiry continues past it.
            work,_w08_pending,_public_trace=_resolve_queued_faints(work,table,_w08_pending,_w08_pass_hp,_w08_queue_first,
                _w08_live & ~_w08_r.due,_public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)
    else:
        _w08_pass_hp=work.hp
        _w08_pending=jnp.zeros(work.active.shape,bool)
        _w08_queue_first=jnp.zeros(work.active.shape[:1],jnp.int32)
    # Fidelity M2 (design 2.3): Perish Song's residual (data/mods/gen4/moves.ts:993-999, order 12), after the order-10
    # list. Faster first; an equal-Speed pair takes effect[1][3] & 1 (that side first). The duration falls; at 0 its onEnd
    # prints perish0 and faints the holder (faint() queues it), else -start|X|perishN. A fainted holder is skipped. The end
    # path runs no faintMessages before the next handler (sim/battle.ts:515-523), so both holders resolve even when the
    # first faint empties a side (Gen 3 checkWin with both sides empty is a tie): the pass is gated once, at its start.
    # W08 composition (verdict W08 AMEND): a delayed KO still queued from order 11 (_w08_pending) has not ended the
    # battle (pokemonLeft is unchanged) and its holder is not `.fainted`, so its Perish handler still runs
    # (sim/battle.ts:527-529). A tick that does not end (count >= 2) reaches resolveFaints (sim/battle.ts:582): the
    # queued delayed KOs resolve there, and if that empties a side the battle ends before the other holder's tick.
    _w08_pending_mon=_w08_pending[:,:,None] & (jnp.arange(work.hp.shape[2])[None,None,:]==work.active[:,:,None])
    if _device_public is not None:
        # BUG F1 (snapshot): each active whose Perish handler runs (alive, or a queued delayed KO) and its perish
        # counter (_perish_upkeep_line).
        _upkeep_alive=(work.hp[rows[:,None],sides,work.active]>0) | _w08_pending
        _upkeep_count=work.perish_counter[rows[:,None],sides,work.active]
    _perish_continues=residual_ready & jnp.all(jnp.any((work.hp>0) | _w08_pending_mon,axis=2),axis=1)
    _perish_first=jnp.where(end_speed[:,0]!=end_speed[:,1],(end_speed[:,1]>end_speed[:,0]).astype(jnp.int32),effect_draws[:,1,3] & 1)
    # The faint queue's snapshot and first side: queued order-11 KOs precede this pass's own faints.
    _forecast_perish_hp=jnp.where(_w08_pending_mon,_w08_pass_hp,work.hp)
    _perish_queue_first=jnp.where(jnp.any(_w08_pending,axis=1),_w08_queue_first,_perish_first)
    _perish_gate=_perish_continues
    _perish_flush_end=jnp.zeros_like(_perish_continues)
    for order in range(2):
        side=jnp.where(order==0,_perish_first,1-_perish_first)
        _faint_before_hp=work.hp
        _perish_counter=_active(work.perish_counter,work,side)
        _perish_holder=_perish_gate & ((_active(work.hp,work,side)>0) | _w08_pending[rows,side]) & (_perish_counter>0)
        _perish_faint=_perish_holder & (_perish_counter==1)
        work=work._replace(perish_counter=_set_active(work.perish_counter,work,side,jnp.where(_perish_holder,_perish_counter-1,_perish_counter)),
            hp=_set_active(work.hp,work,side,jnp.where(_perish_faint,0,_active(work.hp,work,side))))
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,_perish_holder)
        # perish0 then faint: a faint line, no -damage (as Destiny Bond's and Self-Destruct's faints).
        if _device_public is not None:device_public.observe(_device_public,work,_perish_faint,record_damage=False)
        work=_clear_fainted_boosts(work,_faint_before_hp,eligible=_perish_gate)
        if table.future_attack is not None:
            # A non-ending tick's resolveFaints resolves the queued delayed KOs (with any earlier queued Perish faint);
            # checkWin there can end the battle before the next holder's tick.
            _perish_flush=_perish_holder & (_perish_counter>1)
            work,_w08_pending,_public_trace=_resolve_queued_faints(work,table,_w08_pending,_forecast_perish_hp,
                _perish_queue_first,_perish_flush,_public_trace=_public_trace,_lifecycle=_lifecycle_trace,
                _device_public=_device_public)
            _perish_ended=_perish_flush & ~jnp.all(jnp.any(work.hp>0,axis=2),axis=1)
            _perish_flush_end=_perish_flush_end | _perish_ended
            _perish_gate=_perish_gate & ~_perish_ended
    if _device_public is not None:
        # BUG F1: a battle ended by the Perish pass's queued faints still prints |upkeep (unless a later handler's
        # faintMessages ends it first), so the device's upkeep is "the residual printed |upkeep", not residual_ready & ~done.
        # A queued delayed KO that empties a side is the same case.
        _upkeep_perish_end,_upkeep_living=_perish_upkeep_line(work,table,_perish_continues,_perish_first,_upkeep_alive,
            _upkeep_count,flush_end=_perish_flush_end)
        # Unlike a Perish faint, a delayed KO already printed its -damage ... 0 fnt line, so B2's sweep at |upkeep does
        # not see it at a positive HP: never swept as living.
        _upkeep_living=_upkeep_living & ~(_w08_pending_mon.any(axis=2))
    # Fidelity WH: White Herb's onResidual (order 29, after every Gen 3 handler above; data/items.ts:7697-7700). fieldEvent
    # skips a fainted holder and stops once the battle has ended (sim/battle.ts:510-514, 565-566). An equal-Speed pair is
    # inert (each restore touches only its own holder). Reached in Gen 3 when an Intimidate switch-in's drop met no later
    # AfterMove or SwitchIn this turn (see _white_herb).
    _herb_residual=residual_ready & jnp.all(jnp.any(work.hp>0,axis=2),axis=1)
    work,_herb=_white_herb_pair(work,table,0,_herb_residual,_device_public=_device_public)
    if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,jnp.any(_herb,axis=1))
    # Perish's duration-end callbacks both queue before faintMessages; the later queued recipient remains active at
    # the earlier suppressor's End, even if its HP is already zero. The next ordinary callback flushes the queue.
    # Delayed KOs still queued from order 11 resolve with them (verdict W08 AMEND); an already resolved one re-runs
    # Forecast idempotently (no weather change since).
    work,_public_trace=_forecast(work,table,_perish_continues,fainted_since=_forecast_perish_hp,queue_first=_perish_queue_first,
        _public_trace=_public_trace,_lifecycle=_lifecycle_trace,_device_public=_device_public)
    if table.future_attack is not None:
        # ... and their clearVolatile resets the boosts here, not at the delayed hit.
        work=_clear_fainted_boosts(work,_forecast_perish_hp,eligible=jnp.any(_w08_pending,axis=1))
    # Fidelity M1 (design 2.3): mustrecharge has a duration and no residual handler, so the Residual event
    # still decrements it, last (order false sorts after every numbered handler, sim/battle.ts). At 0 it ends
    # silently: a recharge action cancelled by a Gen 3 faint expires here. Fainted holders are cleared below;
    # a residual faint that ends the battle stops the Residual event first (checkWin, `if (this.ended) return`).
    _recharge_tick=residual_ready & jnp.all(jnp.any(work.hp>0,axis=2),axis=1)
    work=work._replace(recharge_counter=jnp.where(_recharge_tick[:,None,None] & (work.recharge_counter>0),
        work.recharge_counter-1,work.recharge_counter))
    if table.locked_moves is not None:
        # Gen 3 batch W06 (M03.R2, R3, R4, R6): lockedmove, rollout, iceball and bide have no onResidualOrder, so they run in
        # the same unnumbered tail as mustrecharge. Each handler touches only its own slot (the speedSort shuffle of a tie
        # changes only the log order), so each side's slots tick in one pass. A lockedmove that ends with trueDuration <= 1
        # adds confusion: 2 + lock_fatigue_draws[s] (the holder side's fatigue draw, never draws[s][7]), read only where
        # confusion's Start runs (not already confused, no Own Tempo).
        for _w06_side in range(2):
            _w06_tail_live=_recharge_tick & (_active(work.hp,work,_w06_side)>0)
            if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,
                _w06_tail_live & jnp.any(locks.present(active_lock(work,_w06_side)),axis=-1))
            _w06_tail,_w06_tail_res=locks.tail_residual(table.locked_moves,active_lock(work,_w06_side),eligible=_w06_tail_live,
                asleep=_active(work.status,work,_w06_side)==m.SLP,
                used_struggle=_active(work.last_move,work,_w06_side)==table.struggle)
            work=_lock_put(work,_w06_side,_w06_tail)
            _w06_tempo=(table.secondary.own_tempo[_active(work.ability,work,_w06_side)] if table.secondary is not None
                else jnp.zeros_like(_w06_tail_live))
            _w06_confusion=locks.fatigue_confusion(_w06_tail_res.fatigue,_active(work.confusion_counter,work,_w06_side),
                own_tempo=_w06_tempo,roll=lock_fatigue_draws[:,_w06_side])
            work=work._replace(confusion_counter=_set_active(work.confusion_counter,work,_w06_side,_w06_confusion))
            if _device_public is not None:device_public.observe(_device_public,work,_w06_tail_res.fatigue)
    if table.restrictions is not None:
        # Gen 3 batch W10 (WIRE-RULINGS M08.R5, X12): Disable has no residual order in Gen 3 (gen3 :210-211 deletes Gen 4's
        # 10/13), so its duration falls in the unnumbered tail with mustrecharge's (Pokemon-condition subOrder 2). At 0 it
        # ends (-end|X|Disable) and the recorded id clears. Each tick touches only its own holder and cannot end the battle,
        # so the order inside the tail group changes no state: residual_ties column 5 stays unread (X12 closure's proof
        # alternative). Only the living actives' volatiles are visited; departure and faint already zeroed the others.
        _w10_alive=work.hp[rows[:,None],sides,work.active]>0
        _w10_counter=work.disable_counter[rows[:,None],sides,work.active]
        _w10_dtick=restriction_rules.disable_tick(_w10_counter,work.disable_move[rows[:,None],sides,work.active],
            eligible=_recharge_tick[:,None] & _w10_alive)
        work=work._replace(disable_counter=work.disable_counter.at[rows[:,None],sides,work.active].set(_w10_dtick.counter),
            disable_move=work.disable_move.at[rows[:,None],sides,work.active].set(_w10_dtick.move))
        if _lifecycle_trace:_public_trace=status_callbacks.unknown(_public_trace,jnp.any(_recharge_tick[:,None] & _w10_alive
            & (_w10_counter>0),axis=1))
    # Gen 3 batch W11 (WIRE-RULINGS M09a.R3, X12): lockon is a duration-only condition with no residual order (unnumbered
    # tail, Pokemon subOrder 2; data/moves.ts:10417-10427, data/mods/gen4/moves.ts:763-768), so it ticks here with
    # mustrecharge and Disable, on the same eligibility. At 0 it ends silently (bit and both leaves cleared:
    # markers.residual_tick). Its tick touches only its own holder and prints nothing, so its place inside the tied tail
    # changes no outcome or line (X12 closure: no tie draw). Set at duration 2, it covers the holder's next turn and
    # expires at that residual.
    _w11_tick=marker_rules.residual_tick(work.volatile,work.lock_on_counter,work.lock_on_target,eligible=_recharge_tick)
    work=work._replace(volatile=_w11_tick.volatile,lock_on_counter=_w11_tick.counter,lock_on_target=_w11_tick.target)
    if table.special_damage is not None:
        # Gen 3 batch W17 (M11d.R3): Fury Cutter's duration, the same way (no residual handler): at 0 the volatile ends.
        _fury=special_damage.fury_cutter_residual(work.fury_cutter_mult,work.fury_cutter_turns,
            eligible=_recharge_tick[:,None,None] & (work.hp>0))
        work=work._replace(fury_cutter_mult=_fury.multiplier,fury_cutter_turns=_fury.turns)
    work=linking.prune(work)
    work=infatuation.clear_fainted(work,eligible=live)
    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,
        work.volatile & jnp.uint32(~(FOCUS_PUNCH|FOCUS_LOST)&0xffffffff)))
    work=work._replace(**{name:jnp.where(work.hp>0,getattr(work,name),0)
        for name in ("last_move","encore_move","encore_counter","charge_move","charge_counter")})
    # faintMessages -> clearVolatile(false) empties the volatiles, the Substitute too
    # (sim/battle.ts faintMessages, sim/pokemon.ts clearVolatile). The fainted holder
    # stays the active token until replaced; its replacement request sees no Substitute.
    work=work._replace(substitute_hp=jnp.where(work.hp>0,work.substitute_hp,0))
    # Fidelity B: the same clearVolatile ends confusion (reachable since Signal Beam starts it) and the Choice
    # lock (choicelock), so a forced-replacement request sees neither; departure clears both later anyway.
    work=work._replace(**{name:jnp.where(work.hp>0,getattr(work,name),0) for name in ("confusion_counter","choice_move")})
    # clearVolatile at the faint also ends Destiny Bond (design 2.4) and volatiles['truant'] (24c80eef), and (Gen 3 batch
    # W13, g07_volatile_bits.md bits 3, 18, 19) ingrain, nightmare and curse: residual_volatiles.FAINT_CLEAR; (Gen 3
    # batch W18, X8 F-CRIT row) focusenergy, bit 9; and (Gen 3 batch W27, X8 faint union, M15.R5) snatch / magiccoat
    # (bits 23, 24: reflect_steal.TURN_LOCAL), OR-ed in.
    work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,
        work.volatile & jnp.uint32(~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR|FOCUS_ENERGY|interception.TURN_LOCAL)&0xffffffff)))
    # Gen 3 batch W14 (M09c.R4; X8 faint union; g07_volatile_bits.md bits 14-17): and charge, mudsport, watersport, rage.
    work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))
    if table.restrictions is not None:
        # Gen 3 batch W10 (WIRE-RULINGS X8 faint union, M08.R4): the same clearVolatile ends torment, imprison and grudge
        # (bits 20-22) and the taunt and disable volatiles (their three leaves). The derived disabled slots of a holder
        # whose Disable was live are re-derived below (all False once disable_move is 0).
        _w10_bits=restriction_rules.TORMENT|restriction_rules.IMPRISON|restriction_rules.GRUDGE
        _w10_was=(state.disable_move>0) | (work.disable_move>0)
        work=work._replace(volatile=jnp.where(work.hp>0,work.volatile,work.volatile & jnp.uint32(~_w10_bits&0xffffffff)),
            **{name:jnp.where(work.hp>0,getattr(work,name),0) for name in ("taunt_counter","disable_counter","disable_move")})
        # P11: the disabled slot mask is DERIVED. Re-derive it from the canonical disable_move wherever a Disable was or is
        # live at this step (a Transform or a revert this step changed the slots: transform.py writes all-False, and the
        # recorded id restores the mask on the new slots, including a Transform into a foe that knows the move again).
        # A mon that never had a live Disable keeps its stored slots untouched.
        work=work._replace(disabled=jnp.where(_w10_was[...,None],restriction_rules.disable_mask(table.restrictions,
            work.moves,disable_move=work.disable_move,counter=work.disable_counter),work.disabled))
    # Gen 3 batch W11 (X8 faint union, M09a.R3): and minimize, foresight and lockon (bits 10, 12, 13; markers.MARKER_BITS)
    # with lockon's two leaves (counter 0, target -1), through markers.faint_clear.
    _w11_volatile,_w11_counter,_w11_target=marker_rules.faint_clear(work.volatile,work.lock_on_counter,work.lock_on_target,
        work.hp)
    work=work._replace(volatile=_w11_volatile,lock_on_counter=_w11_counter,lock_on_target=_w11_target)
    # Fidelity M1: and mustrecharge (design 2.4).
    work=work._replace(recharge_counter=jnp.where(work.hp>0,work.recharge_counter,0))
    # Gen 3 batch W06 (M03.R10): and every lock volatile with its payload, stamps and clock (lockedmove, rollout, iceball,
    # uproar, bide; bide_source back to -1), the external charge / recharge stamps with their payloads, and defensecurl.
    work=work._replace(**{name:jnp.where((work.hp>0)[...,None],getattr(work,name),0) for name in LOCK_SLOT_LEAVES},
        **{name:jnp.where(work.hp>0,getattr(work,name),0) for name in LOCK_MON_LEAVES if name!='bide_source'},
        bide_source=jnp.where(work.hp>0,work.bide_source,locks.BIDE_SOURCE_NONE),
        volatile=jnp.where(work.hp>0,work.volatile,work.volatile & jnp.uint32(~locks.DEFENSE_CURL & 0xffffffff)))
    work=_lock_stamp_ends(work)
    # Gen 3 batch W17: and furycutter. The party order does not change at a faint, only at the next installation.
    _fury=special_damage.fury_cutter_clear(work.fury_cutter_mult,work.fury_cutter_turns,eligible=work.hp<=0)
    work=work._replace(fury_cutter_mult=_fury.multiplier,fury_cutter_turns=_fury.turns)
    # Fidelity M2: and perishsong, yawn and partiallytrapped (design 2.4). A trapper's faint leaves its target's trap
    # until that target's next residual tick releases it silently (data/mods/gen5/conditions.ts:14-20).
    work=work._replace(**{name:jnp.where(work.hp>0,getattr(work,name),0) for name in ("perish_counter","yawn_counter","partial_trap_counter")},
        partial_trap_source=jnp.where(work.hp>0,work.partial_trap_source,-1))
    # Gen 3 batch W25 (P14, M12.R8): and attackedBy.
    work=caller_wire.faint_clear(work)
    # Transform: and the copy of a transformed active (transform.faint_revert, gated on the flag), so the replacement's
    # outgoing Speed (_speeds) and every step boundary see its original, as in Showdown.
    if table.transform is not None:work=shift.faint_revert(work)
    # Gen 3 batch W16 (M09d.R3): and stockpile (onEnd layers 0, data/mods/gen3/moves.ts:605-608; stockpile.clear). No
    # draw. Ungated by table.stockpile: a game that never used Stockpile has every layer 0 already (bitwise no-op).
    work=work._replace(stockpile_layers=stockpiling.clear(work.stockpile_layers,eligible=work.hp<=0))
    # Gen 3 batch W26 (M13.R5; P5, P7a): then the fainted active's Mimic copies and lastMoveUsed (the same clearVolatile),
    # always after the Transform revert above. Without a copy table only lastMoveUsed is cleared (no record can exist).
    work=shift.faint_mimic_departure(work,table.copy)
    alive = jnp.any(work.hp > 0, axis=2)
    done = ~jnp.all(alive, axis=1)
    winner = jnp.where(alive[:, 0], 0, jnp.where(alive[:, 1], 1, 2))
    final_queued_sw = jnp.where(done[:,None],-1,next_queued_switch_target)
    final_queued_rs = jnp.where(done[:,None],False,next_queued_run_switch)
    work = work._replace(done=done, winner=jnp.where(done, winner, -1),
        turn=state.turn + (live & ~replacement).astype(jnp.int32),
        pending_residual=defer_residual,
        queued_actor=jnp.where(defer_residual,queued_actor,-1),
        queued_actions=jnp.where((defer_residual & (queued_actor >= 0))[:,None],
            jnp.where(resuming[:,None],state.queued_actions,actions),0),
        queued_stall=jnp.where((defer_residual & (queued_actor >= 0))[:,None],saved_stall,0),
        residual_draws=jnp.where(defer_residual[:,None,None],draws,jnp.zeros_like(draws)),
        phazing_draws=jnp.where(defer_residual[:,None],phazing_draws,0),
        secondary_draws=jnp.where(defer_residual[:,None],secondary_draws,0),
        sleep_talk_draws=jnp.where(defer_residual[:,None],sleep_talk_draws,0),
        replacement_count=jnp.where(defer_residual,
            jnp.where(resuming,state.replacement_count+1,0),0),
        forced_switch=((jnp.take_along_axis(work.hp, work.active[..., None], axis=2)[..., 0] <= 0)
            | work.baton_pass) & alive & ~(final_queued_sw >= 0),
        baton_pass=work.baton_pass & ~done[:,None],
        queued_switch_target=final_queued_sw,
        queued_run_switch=final_queued_rs)
    # The effect stream is saved with the other blocks for a suspended turn (design 2.1), zero otherwise.
    work = work._replace(effect_draws=jnp.where(defer_residual[:,None,None],effect_draws,0),
        shed_skin_draws=jnp.where(defer_residual[:,None],shed_skin_draws,0))
    # Gen 3 batch W03b (X10, W03b condition 2): the one saved suspended-turn copy of the random_power stream, zero otherwise.
    work = work._replace(random_power_draws=jnp.where(defer_residual[:,None],random_power_draws,0))
    # Gen 3 batch W13: and of the residual_ties stream (all eight columns, verbatim), zero otherwise.
    work = work._replace(residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))
    # Gen 3 batch W05 (M01.R5): the saved suspended-turn copy of the multihit stream, zero otherwise (as random_power_draws).
    work = work._replace(multihit_draws=jnp.where(defer_residual[:,None,None],multihit_draws,0))
    # Gen 3 batch W08 (M07): the one saved suspended-turn copy of the delayed_accuracy stream, zero otherwise. A resumed
    # step that suspends again saves the replayed (original) value, so repeated suspension keeps the first draw.
    work = work._replace(delayed_accuracy_draws=jnp.where(defer_residual[:,None],delayed_accuracy_draws,0))
    # Gen 3 batch W06 (M03.R8 P4): and of the lock_fatigue stream (the original copy through repeated suspension), zero
    # otherwise: a completed turn leaves no stale draw.
    work = work._replace(lock_fatigue_draws=jnp.where(defer_residual[:,None],lock_fatigue_draws,0))
    # Gen 3 batch W19: and of the item_pick stream (both sides), zero otherwise (turn completion zeroes it).
    work = work._replace(item_pick_draws=jnp.where(defer_residual[:,None],item_pick_draws,0))
    # Gen 3 batch W21 (P9, X28): and of the held_extra stream, zero otherwise. quick_claw_draw is not reset here (P8): the
    # turn's roll stays until the next step that answers a move request.
    work = work._replace(held_extra_draws=jnp.where(defer_residual[:,None,None],held_extra_draws,0))
    # Gen 3 batch W18 (G8): and of the crit_third stream (both rows, all six hit columns, verbatim), zero otherwise. On a
    # resumed pause crit_third_draws IS state.crit_third_draws (restored above), so the original block survives.
    work = work._replace(crit_third_draws=jnp.where(defer_residual[:,None,None],crit_third_draws,0))
    # Gen 3 batch W26 (P7b; wave plan v3.1 section 4 amended "saved" policy): and of the conversion_type stream. At the first
    # suspension it is this step's fresh value; on a resumed step it is the replayed saved value (above), so a repeated
    # suspension keeps the original draw; completion (no deferral) zeroes it.
    work = work._replace(conversion_type_draws=jnp.where(defer_residual[:,None],conversion_type_draws,0))
    # Gen 3 batch W27 (G9; amended saved policy): and of the bounce_accuracy stream (both holder columns), zero otherwise.
    # bounce_accuracy_draws is already the replayed saved copy on a resumed step, so a repeated suspension keeps the
    # original draw; completion zeroes it; a Baton transfer or a new request never resamples it.
    work = work._replace(bounce_accuracy_draws=jnp.where(defer_residual[:,None],bounce_accuracy_draws,0))
    # Gen 3 batch W25 (M12.R7): and of the two caller streams, zero otherwise.
    work = work._replace(caller_pick_draws=jnp.where(defer_residual[:,None],caller_pick_draws,0),
        metronome_draws=jnp.where(defer_residual[:,None],metronome_draws,0))
    if _lifecycle_trace:
        from . import engine_baton_pass_callbacks as baton_callbacks
        _public_trace=baton_callbacks.finalize_request(_public_trace,work)
        from . import engine_terminal_callbacks as terminal_callbacks
        _public_trace=terminal_callbacks.capture_final_on_tape(_public_trace,work,active=live)
    ordinary = turn_context & ~defer_residual
    if table.entry is not None and table.entry.truant is not None:
        # Pinned Gen3 ability residual order27 (data/mods/gen3/abilities.ts:256-264 at 24c80eef).
        # Flips pokemon.truantTurn (truant_loaf) and syncs volatiles['truant'] (state.volatile bit TRUANT).
        # Runs even when no move executed (sleep/paralysis/etc), and never on an unfinished residual.
        # An end-of-turn faint replacement enters later and misses this flip.
        for side in range(2):
            active=work.active[:,side]
            old=work.truant_loaf[rows,side,active]
            old_vol=work.volatile[rows,side,active]
            holder=table.entry.truant[_active(work.ability,work,side)]
            tick=ordinary & ~work.done & (_active(work.hp,work,side)>0) & holder
            flipped=~old
            next_vol=jnp.where(flipped,old_vol | jnp.uint32(TRUANT),old_vol & jnp.uint32(~TRUANT & 0xffffffff))
            work=work._replace(
                truant_loaf=work.truant_loaf.at[rows,side,active].set(jnp.where(tick,flipped,old)),
                volatile=work.volatile.at[rows,side,active].set(jnp.where(tick,next_vol,old_vol)))
    if table.solar_beam is not None or table.two_turn is not None:
        # Gen 3 batch W07 (M04.R2): twoturnmove's duration 2 (data/conditions.ts:290) is the same residual tick and expiry
        # on the shared charge leaves for the seven members as for Solar Beam (no second counter).
        work=charging.residual(work,eligible=ordinary)
    # Gen 3 batch W06 (M03.R10): an external stamp ends with its payload (charge expiry above, recharge tick, faint).
    work=_lock_stamp_ends(work)
    # Gen 3 batch W09 (WIRE-RULINGS I1 rule 4, X7.16; berries.py WIRE CONTRACT 3): the residual action's closing Update
    # (sim/battle.ts:2868-2875, then :2988-2990), run only when no replacement request returns first (:2981-2986): the
    # battle continues and both actives are alive. Lum and infatuation run their onUpdate at the same event, then the I1
    # berries (a Chesto holder put to sleep by Yawn or a Persim holder fatigued by Thrash at the residual cures this
    # turn). Its lines follow |upkeep, after the device turn_end observation order, so the device carry does not project
    # them: a lane where this Update changed anything is refused by name (device_public.w09_unprojected), never dropped.
    _w09_post_residual=(residual_ready & ~work.done
        & jnp.all(work.hp[rows[:,None],sides,work.active]>0,axis=1))
    _w09_residual_before=work
    if _lifecycle_trace:
        work,_public_trace=_lum_update(work,table,_w09_post_residual,_public_trace,_source_update=_w09_post_residual)
        work,_public_trace=_w09_update(work,table,_w09_post_residual,_public_trace)
    else:
        work=_lum_update(work,table,_w09_post_residual,_source_update=_w09_post_residual)
        work=_w09_update(work,table,_w09_post_residual)
    if _device_public is not None:
        device_public.w09_unprojected(_device_public,_w09_post_residual & _w09_active_change(_w09_residual_before,work))
    if _lifecycle_trace:
        _public_trace=lifecycle_callbacks.finish(_public_trace,work,live=live,replacement=replacement,
            pending_before=state.pending_residual,residual_ready=residual_ready,
            defer_residual=defer_residual,turn_context=turn_context)
        _public_trace=kernel_risks.end_on_tape(_public_trace,work,active=live)
    work = work._replace(volatile=jnp.where(ordinary[:, None, None],
        work.volatile & jnp.uint32(~(FLINCH|FOCUS_PUNCH|FOCUS_LOST) & 0xffffffff), work.volatile))
    if table.reflect_steal is not None:
        # Gen 3 batch W27 (M15.R4, R5): snatch / magiccoat duration 1 ends at the residual of the turn they were set in
        # (sim/battle.ts:530-537), on the same ordinary-turn lane as FLINCH: not on a suspended step (defer_residual), so
        # the bits survive a suspended mid-turn request until the actual residual of the resumed step.
        work = work._replace(volatile=interception.clear_turn_end(work.volatile,ordinary=ordinary))
    if table.items is not None:
        # endTurn's DisableMove: choicelock's onDisableMove (data/conditions.ts) removes a lock whose
        # holder no longer holds a Choice item (a Knock Off). endTurn runs when the turn's queue
        # empties with no replacement request pending: exactly when a TURN line follows (an
        # end-of-turn faint defers it to the replacement step). Identity otherwise: a lock is only
        # set while the holder has Choice Band, and departure clears it.
        _end_turn=~work.done & ~work.pending_residual & ~jnp.any(work.forced_switch,axis=1)
        work=work._replace(choice_move=jnp.where(_end_turn[:,None,None] & ~table.items.choice_band[work.item],
            0,work.choice_move))
    if table.transform is not None or table.copy is not None:
        # DisableMove checks all four slots after Transform, Mimic or Sketch, including duplicate moves.
        work=shift.choice_unlock(work,~work.done & ~work.pending_residual & ~jnp.any(work.forced_switch,axis=1))
    work = jax.tree.map(lambda old, new: jnp.where(live.reshape((-1,) + (1,) * (old.ndim - 1)), new, old), state, work)
    if _device_public is not None:
        device_public.turn_end(_device_public,state,work,ordinary,upkeep=residual_ready & (~work.done | _upkeep_perish_end),
            leftovers=None if table.items is None else table.items.leftovers,residual=residual_ready,upkeep_living=_upkeep_living)
    result = StepResult(work, invalid, placeholders)
    if _device_public is not None:
        device_public.law_settle(_device_public)   # set_posterior_law 3: the eager ladder before the step's readouts
        return device_public.PublicStepResult(result,_device_public.trackers)
    if _lifecycle_trace:
        if _weather_observer_context is not None:
            return WeatherProfileTracedStep(result,_public_trace,_weather_hp_record)
    return result if _public_trace is None else public_callbacks.TracedStep(result,_public_trace)


def initialize_with_public(state,table,*,belief_tables=None,eligible=True,tie_coin=None):
    """Initialize actual entries and their public knowledge in one transaction."""
    context=device_public.initialize(state,belief_tables,port_tables=getattr(table,'public_port',None))
    result=initialize(state,table,eligible=eligible,tie_coin=tie_coin,_device_public=context)
    device_public.law_settle(context)   # set_posterior_law 3: the eager ladder before the first readout
    return device_public.Initialized(result,context.trackers)


def step_with_public(state,actions,table,trackers,*,belief_tables=None,chance_inputs=None):
    """Actual numerical step plus public carry; explicit chance is never redrawn."""
    if trackers.mon_features is None or trackers.observed_moves is None:
        raise ValueError('initialize_with_public tracker carry required')
    context=device_public.Context(trackers,belief_tables,port_tables=getattr(table,'public_port',None))
    chance=sample_chance_inputs(state) if chance_inputs is None else chance_inputs
    return step_with_chance(state,actions,table,chance,_device_public=context)


def _perish_upkeep_line(state,table,perish_continues,perish_first,alive,count,flush_end=None):
    """BUG F1: (ended [B], living [B,2]). ended: the lanes on which a battle ended by Perish Song's end path still prints
    |upkeep. living: each side's Perish faint whose |faint| line follows |upkeep (runAction's faintMessages, sim/battle.ts:2856):
    B2's non-proc sweep at |upkeep still sees that mon alive (engine_device_negative_items.upkeep's `living`).

    Showdown's residual prints |upkeep after fieldEvent('Residual') unless the battle has ended (`if (!this.ended)
    this.add('upkeep')`, sim/battle.ts:2838). The battle ends at a checkWin, which runs only in faintMessages: a handler
    callback's faintMessages (sim/battle.ts:565-566; a damaging residual's KO, so no |upkeep), or runAction's after the
    residual (2856). Perish Song's count reaching 0 takes the duration end path (515-520): its condition's onEnd prints perish0
    and only queues the faint (data/moves.ts:13262-13264; Gen 4's mod, inherited by Gen 3, only sets onResidualOrder 12,
    data/mods/gen4/moves.ts:993-999), and the path skips faintMessages. So a battle ended by Perish faints
    prints |upkeep before its |faint| lines, unless a later handler of the same Residual event reaches the loop's
    faintMessages first. Handlers are collected at the event's start and only a `.fainted` holder is skipped; a queued
    faint is not yet `.fainted`. Showdown runs that first later handler's own callback before its faintMessages ends the
    battle; the engine gates White Herb, the Truant flip and the recharge tick on the battle continuing, so it skips it,
    which is inert: a done state is never expanded or encoded. The Gen 3 handlers after Perish Song's order 12 that the
    engine models:
    - the other holder's Perish tick (count >= 2, a callback) after the first holder's end path (Speed order, perish_first);
    - Truant's onResidual (order 27, data/mods/gen3/abilities.ts:197-213) and White Herb's (order 29, data/items.ts);
    - the duration-only volatiles (order false, last) that do not end at this tick: stall (duration 2, set by a successful
      Protect/Detect/Endure this turn: protect_counter > 0), mustrecharge at duration 2 (recharge_counter == 2) and
      twoturnmove on Solar Beam's charge turn (charge_counter == 2; data/conditions.ts).
    Not modelled by the engine, so not here: the other order-false duration volatiles (lockedmove, Lock-On, Charge, Bide,
    Gen 3 Disable, Rollout, Fury Cutter).

    state: the step's state right after the Perish pass (items, abilities and counters before White Herb, the recharge tick
    and Solar Beam's residual). alive [B,2]: each active alive when the pass started (not fainted earlier, so its handlers
    run; a W08 delayed KO still queued counts); count [B,2]: their perish counters then. flush_end [B] (None: none): the
    pass's own non-ending tick resolved queued W08 delayed KOs and that ended the battle (no |upkeep). A battle emptied
    only by queued delayed KOs, with no later handler, prints |upkeep before their |faint| lines like Perish's."""
    rows=jnp.arange(state.hp.shape[0]);first=jnp.asarray(perish_first,jnp.int32)
    holder=perish_continues[:,None] & alive & (count>0)
    later=(holder & (count==1))[rows,first] & (holder & (count>1))[rows,1-first]
    if flush_end is not None:later |= jnp.asarray(flush_end,bool)
    pick=lambda value:value[rows[:,None],jnp.arange(2)[None,:],state.active]
    handlers=(pick(state.protect_counter)>0) | (pick(state.recharge_counter)==2) | (pick(state.charge_counter)==2)
    if table.entry is not None and table.entry.truant is not None:handlers |= table.entry.truant[pick(state.ability)]
    if table.items is not None:handlers |= table.items.white_herb[pick(state.item)]
    later |= jnp.any(alive & handlers,axis=1)
    ended=perish_continues & ~jnp.all(jnp.any(state.hp>0,axis=2),axis=1)
    return ended & ~later,holder & (count==1) & ~later[:,None]
