"""Gen 3 Low Kick, Fury Cutter, Beat Up, High Jump Kick and Jump Kick (batch M11d-mod): table builder and pure
functions, called by the step since batch W17 (transition.py; the party order is gpu_engine/party_order.py).

Design notes: docs/gen3/g11_low_kick_weight.md (Low Kick weight data), docs/gen3/g07_volatile_bits.md 1.2 and 2 (the
Fury Cutter counter leaves), docs/gen3/g01_multi_hit.md 1.2 and 3.3 (Beat Up's hits and chance columns).

State (per g07 1.2; the wire batch appends the leaves, this module never reads BattleState):
- `fury_cutter_mult` [B,2,6] int32, default 0: furycutter effectState.multiplier; 0 means no volatile, else 1..16.
- `fury_cutter_turns` [B,2,6] int32, default 0: furycutter effectState.duration (2 at each start/restart).
- Beat Up needs Showdown's current `side.pokemon` order (see beat_up_hitters). BattleState has no such leaf; the wire
  batch must add one (this disagrees with g01 section 2, which says Beat Up needs no leaf).
Callers pass every per-mon value explicitly.

Wiring contract (reviewer-ruled, before W17):
- Party order source: the order passed to beat_up_hitters must come from ONE authoritative source: either a registered
  `party_order` leaf, or the single installed-switch permutation the engine already keeps
  (gpu_engine/engine_request_order.py:147-156, `request_to_physical`). It cannot be recovered from HP and status
  alone (sim/battle-actions.ts:145-153 swaps positions at every installation). The initial lead order and every
  installation (voluntary switch, faint replacement, phazing, Baton Pass) must be verified against it.
- Beat Up goes through M01's multi-hit PER-HIT path, one hit at a time, with Substitute, Endure, Focus Band, King's
  Rock, the per-hit Update and last-hit (Counter / Revenge) bookkeeping applied per hit
  (data/mods/gen3/scripts.ts:431-492). beat_up_apply_unsubstituted is a reference loop for a target with no
  Substitute and no held-item/Endure intervention; it is NOT the general resolver. No eligible ally (count 0) means
  no damage and no crit or damage draw.
- Fury Cutter under a Substitute: damage is calculated (the basePowerCallback runs, `damage_calculated` True) but the
  hit's target is nulled (sim/battle-actions.ts:1122-1126), so onHit does not run (:1255, :1337-1339; `on_hit`
  False). A hit that KOs the Pokemon still reaches onHit (the target is not null, only at 0 HP): `on_hit` True.
- Crash (High Jump Kick / Jump Kick): crash_event RETURNS the amount and the lanes where battle.damage is called on
  the user; the caller routes that through the user's Damage event (the item survival gate: Focus Band) and only
  then subtracts HP. crash_applies takes the RESOLVED Fighting-immunity mask (Foresight honoured; Wonder Guard is not
  that immunity).

Species data: Low Kick needs the target's weighthg and Beat Up needs Gen 3 base Atk and base Def. The pool header
carries none of them (gpu_engine/generate_teams.cjs:62-82). from_metadata therefore takes an explicit mapping
species id -> (weighthg, base atk, base def) in the simulator's Gen 3 view and refuses (raises) if any vocabulary
species is missing; it never substitutes a default (g11 section 2). The mapping is generated mechanically from the
pinned simulator (Dex.mod('gen3')); base stats DO differ from data/pokedex.ts for some species (for example Pikachu's
Def is 30 in data/mods/gen5/pokedex.ts:52, 40 in data/pokedex.ts:536), so a raw pokedex read is wrong for base stats.

Simulator (Pokemon Showdown at the pinned commit; Gen 3 view):
- Low Kick: data/moves.ts:10449-10488 (accuracy 100, basePower 0, basePowerCallback :10453-10471 on
  target.getWeight(): >= 2000 -> 120, >= 1000 -> 100, >= 500 -> 80, >= 250 -> 60, >= 100 -> 40, else 20; pp 20,
  Fighting); data/mods/gen7/moves.ts:534-537 removes the Dynamax onTryHit. getWeight = max(1, ModifyWeight(weighthg))
  (sim/pokemon.ts:706-709); weighthg = weightkg * 10 (sim/dex-species.ts:322), set at setSpecies (sim/pokemon.ts:1418)
  and copied from the donor inside transformInto (sim/pokemon.ts:1291, :1313). The only ModifyWeight handlers are
  Heavy Metal and Light Metal (data/abilities.ts:1859-1867, :2334-2341; abilities num 134/135), Float Stone
  (data/items.ts:2189-2200, gen 5) and Autotomize (data/mods/gen5/moves.ts:54-59), none in the Gen 3 vocabulary.
- Fury Cutter: data/moves.ts:6311-6343 (accuracy 95, pp 20, Bug; basePowerCallback :6315-6322 adds the volatile when
  it is absent or move.hit === 1, then BP = clampIntRange(basePower * multiplier, 1, 160); condition duration 2,
  onStart multiplier 1, :6328-6339); data/mods/gen4/moves.ts:540-551 (basePower 10; onRestart doubles the multiplier
  while it is < 16 and resets duration to 2); data/mods/gen3/moves.ts:325-330 (onHit: source.addVolatile, i.e. a
  restart). A single-hit move has move.hit 0 (sim/dex.ts:320; Gen 3 sets move.hit only inside its multihit loop,
  data/mods/gen3/scripts.ts:415-433), so the callback adds the volatile only when it is absent. The callback runs in
  getDamage (sim/battle-actions.ts:1675-1677), i.e. only when the move reaches damage calculation. Residual
  decrements the duration and ends the volatile at 0 (sim/battle.ts:530-537; a fainted holder is skipped, :527-529).
- Beat Up: data/mods/gen3/moves.ts:31-56 (onModifyMove: type '???', category Special, allies = side.pokemon filtered
  by !fainted && !status -- the user itself included only when it has no status -- and multihit = allies.length;
  condition: the user's SpA is the next ally's species base Atk and the target's SpD is its species base Def, each
  with event.modifier reset to 1, priority -101); data/mods/gen4/moves.ts:72-78 (basePower 10, basePowerCallback 10
  per hit while allies remain); data/moves.ts:1150-1172 (accuracy 100, pp 10). With 0 allies multihit is 0 (falsy),
  so Gen 3 takes the single moveHit path (data/mods/gen3/scripts.ts:415, :477-479) and getDamage returns null from
  the callback (sim/battle-actions.ts:1678): no damage. Hits run in side.pokemon order while target.hp and
  pokemon.hp (data/mods/gen3/scripts.ts:431); each hit is its own getDamage (crit and damage roll).
  side.pokemon is reordered at every switch-in: the incoming and the outgoing active swap positions
  (sim/battle-actions.ts:145, :151-153).
- High Jump Kick: data/moves.ts:8904-8920 (accuracy 90, Fighting); data/mods/gen4/moves.ts:672-682 (pp 20);
  data/mods/gen3/moves.ts:357-367 (basePower 85; onMoveFail: if target.runImmunity('Fighting'), damage =
  getDamage(source, target, move, true) and the user takes clampIntRange(damage / 2, 1, floor(target.maxhp / 2))).
- Jump Kick: data/moves.ts:9845-9862 (accuracy 95, Fighting); data/mods/gen4/moves.ts:707-717 (pp 25);
  data/mods/gen7/moves.ts:488-491 (isNonstandard null); data/mods/gen3/moves.ts:372-382 (basePower 70; the same
  onMoveFail as High Jump Kick).
  MoveFail fires in Gen 3 useMoveInner only when tryMoveHit returned a falsy result (data/mods/gen3/scripts.ts:267-279):
  a miss, Protect, an immunity, a failed TryHit or Invulnerability. It does not fire when the move never reaches
  tryMoveHit (no target or a fainted target, :256-266; a failed TryMove, :212-215; any BeforeMove failure). The crash
  is battle.damage on the user with the move as effect (sim/battle.ts:2229-2238, spreadDamage :2147-2171) and is
  capped at the user's HP by pokemon.damage (sim/pokemon.ts:1618-1628). Note the cap is half the TARGET's max HP.
  spreadDamage runs the user's Damage event first (sim/battle.ts:2155), and the crash's effect is a Move, so Focus
  Band (data/items.ts:2271-2276: 1-in-10 draw, damage >= hp, effectType 'Move') can leave the crashing user at 1 HP.
  The module therefore never subtracts crash HP for the full engine (crash_event); apply_crash_no_item is only for a
  user whose item has no Damage handler.
  target.runImmunity('Fighting') runs the NegateImmunity event (sim/pokemon.ts:2272-2275): a Ghost target under
  Foresight (data/moves.ts:6117-6119) is NOT immune, so a missed kick into it crashes. Wonder Guard is an onTryHit
  failure (data/mods/gen4/abilities.ts:586-599), not part of runImmunity, so a kick blocked only by Wonder Guard
  (for example a Foresight'd Shedinja) does crash.
"""
import hashlib
import json
from pathlib import Path
from typing import Mapping, NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m

# Low Kick (data/moves.ts:10456-10468): (minimum weighthg, base power), checked from the top; below 100 it is 20.
LOW_KICK_STEPS = ((2000, 120), (1000, 100), (500, 80), (250, 60), (100, 40))
LOW_KICK_FLOOR_POWER = 20
FURY_CUTTER_BASE_POWER = 10        # data/mods/gen4/moves.ts:542
FURY_CUTTER_MAX_MULTIPLIER = 16    # data/mods/gen4/moves.ts:546 doubles while < 16
FURY_CUTTER_DURATION = 2           # data/moves.ts:6329 and data/mods/gen4/moves.ts:549
FURY_CUTTER_POWER_CAP = 160        # data/moves.ts:6319 clampIntRange(..., 1, 160)
BEAT_UP_POWER = 10                 # data/mods/gen4/moves.ts:74-78
MAX_BEAT_UP_HITS = 6               # a side has at most six Pokemon
CRASH_MOVES = ("highjumpkick", "jumpkick")
# The generated species rows (W17; docs/gen3/g11_low_kick_weight.md section 2).
SPECIES_FILE = Path(__file__).with_name("gen3_special_damage_species.json")
# Bind the generated Dex.mod('gen3') rows through this module's source pins (G11 §2).
SPECIES_SHA256 = "83918002f88701794bc2ca2ea8f14096f7fd0a49b1056554d620cf2092aa1ebe"
SPECIES_SCHEMA = "pokezero.gen3-special-damage-species.v1"
SIMULATOR_COMMIT = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"
# Vocabulary species that are not National Dex species (number 0, base Def 0): the generator writes no row for them
# (generate_gen3_special_damage.cjs NON_DEX_SPECIES, the same ids). No team has one, so their table row is all 0, like '_none'.
NON_DEX_SPECIES = ("missingno",)
SENTINEL_SPECIES = ("_none", "")


class SpecialDamageTable(NamedTuple):
    low_kick: jax.Array     # [M] bool, Low Kick
    fury_cutter: jax.Array  # [M] bool, Fury Cutter
    beat_up: jax.Array      # [M] bool, Beat Up
    crash: jax.Array        # [M] bool, High Jump Kick and Jump Kick (Gen 3 onMoveFail crash)
    weight_hg: jax.Array    # [S] int32, Gen 3 species weighthg; 0 only for the '_none' and NON_DEX_SPECIES rows
    base_atk: jax.Array     # [S] int32, Gen 3 species base Atk; 0 only for the '_none' and NON_DEX_SPECIES rows
    base_def: jax.Array     # [S] int32, Gen 3 species base Def; 0 only for the '_none' and NON_DEX_SPECIES rows
    # Gen 3 batch W17 (appended): False when the three species columns are not simulator data (all 0). The step then
    # refuses a reachable Low Kick or Beat Up before any work; it never reads a default weight or stat.
    species_ready: jax.Array | bool = True


def _missing_species(species, species_data):
    """The vocabulary species that need a row and have none (SENTINEL_SPECIES and NON_DEX_SPECIES need none)."""
    return [name for name in species if name not in SENTINEL_SPECIES and name not in NON_DEX_SPECIES and name not in species_data]


def from_metadata(metadata, species_data: Mapping[str, tuple]):
    """Move flags from vocabulary names; species columns from `species_data` (id -> (weighthg, atk, def)).

    Fails closed: raises ValueError if a vocabulary species other than '_none' and NON_DEX_SPECIES is missing from
    species_data, or has a value that is not a positive int (g11 section 2: no default weight).
    """
    moves = metadata["vocabulary"]["moves"]
    species = metadata["vocabulary"].get("species", metadata.get("species_names", ()))
    if not species:
        raise ValueError("special_damage: missing species vocabulary")
    missing = _missing_species(species, species_data)
    if missing:
        raise ValueError("special_damage: species data missing for vocabulary species: " + ", ".join(missing))
    rows = []
    for name in species:
        if name in SENTINEL_SPECIES or name in NON_DEX_SPECIES:
            rows.append((0, 0, 0))
            continue
        row = species_data[name]
        if not isinstance(row, (list, tuple)) or len(row) != 3 or any(type(v) is not int or v <= 0 for v in row):
            raise ValueError(f"special_damage: species data for {name} must be three positive ints, got {row!r}")
        rows.append(row)
    weight, atk, dfn = zip(*rows)
    return SpecialDamageTable(
        jnp.asarray([name == "lowkick" for name in moves]),
        jnp.asarray([name == "furycutter" for name in moves]),
        jnp.asarray([name == "beatup" for name in moves]),
        jnp.asarray([name in CRASH_MOVES for name in moves]),
        jnp.asarray(weight, jnp.int32), jnp.asarray(atk, jnp.int32), jnp.asarray(dfn, jnp.int32), jnp.asarray(True))


def load_species_data(path=SPECIES_FILE):
    """The generated species rows (id -> [weighthg, base atk, base def]), or None when the file has not been generated.

    gpu_engine/generate_gen3_special_damage.cjs writes it from a built simulator (Dex.mod('gen3')). A file with another
    schema, simulator revision or shape raises: a partly wrong file is never read as missing."""
    if not path.exists():
        return None
    raw = path.read_bytes()
    if path == SPECIES_FILE and hashlib.sha256(raw).hexdigest() != SPECIES_SHA256:
        raise ValueError("special_damage: generated species SHA-256 mismatch")
    doc = json.loads(raw)
    if (type(doc) is not dict or set(doc) != {"schema", "generator", "simulator_commit", "columns", "species"}
            or doc["schema"] != SPECIES_SCHEMA or doc["simulator_commit"] != SIMULATOR_COMMIT
            or doc["columns"] != ["weighthg", "base_atk", "base_def"] or type(doc["species"]) is not dict
            or not doc["species"] or any(name in doc["species"] for name in SENTINEL_SPECIES + NON_DEX_SPECIES)):
        raise ValueError(f"special_damage: {path.name} is not a {SPECIES_SCHEMA} file from {SIMULATOR_COMMIT}")
    return doc["species"]


def _species_rows(metadata, species):
    """An explicit override, even incomplete or None, never borrows missing values from the Dex."""
    for key in ("special_damage_species", "species_data", "species_table"):
        if key in metadata:
            return metadata[key]
    columns = ("species_weighthg", "species_base_atk", "species_base_def")
    if not any(key in metadata for key in columns):
        return load_species_data()
    values = [metadata.get(key) for key in columns]
    if all(isinstance(col, Mapping) for col in values):
        return {name: tuple(col[name] for col in values) for name in species if all(name in col for col in values)}
    if all(isinstance(col, (list, tuple)) and len(col) == len(species) for col in values):
        return dict(zip(species, zip(*values)))
    return None


def wire_from_metadata(metadata):
    """Retain move flags but refuse Low Kick and Beat Up if any required species row is unavailable."""
    species = metadata["vocabulary"].get("species", metadata.get("species_names", ()))
    data = _species_rows(metadata, species)
    if data is not None and not isinstance(data, Mapping):
        raise ValueError("special_damage: expected species rows keyed by species id")
    if species and data is not None and not _missing_species(species, data):
        return from_metadata(metadata, data)
    moves, zero = metadata["vocabulary"]["moves"], jnp.zeros(len(species) or 1, jnp.int32)
    flag = lambda names: jnp.asarray([name in names for name in moves])
    return SpecialDamageTable(flag(("lowkick",)), flag(("furycutter",)), flag(("beatup",)), flag(CRASH_MOVES),
                              zero, zero, zero, jnp.asarray(False))


# ---------------------------------------------------------------- Low Kick

def target_weight_hg(table, species, transformed, transform_species):
    """target.getWeight() for the opposing active: max(1, weighthg) (sim/pokemon.ts:706-709).

    A transformed target carries the donor's weighthg (sim/pokemon.ts:1313, inside transformInto); BattleState keeps
    the original in `species` and the donor's in `transform_species` (gpu_engine/state.py:102-105).
    """
    own = table.weight_hg[species]
    donor = table.weight_hg[transform_species]
    return jnp.maximum(1, jnp.where(jnp.asarray(transformed), donor, own))


def low_kick_power(weight_hg):
    """basePowerCallback (data/moves.ts:10453-10471) on an integer weighthg."""
    weight = jnp.asarray(weight_hg)
    power = jnp.full(weight.shape, LOW_KICK_FLOOR_POWER, jnp.int32)
    for minimum, bp in reversed(LOW_KICK_STEPS):
        power = jnp.where(weight >= minimum, bp, power)
    return power


# ---------------------------------------------------------------- Fury Cutter

def fury_cutter_power(multiplier):
    """BP = clampIntRange(10 * multiplier, 1, 160) (data/moves.ts:6319, basePower 10 from data/mods/gen4/moves.ts:542).

    `multiplier` is the user's leaf BEFORE this use; 0 (no volatile) reads as 1 because the callback first adds the
    volatile, whose onStart sets multiplier 1 (data/moves.ts:6316-6317, :6330-6332).
    """
    mult = jnp.asarray(multiplier)
    mult = jnp.where(mult > 0, mult, 1)
    return jnp.clip(FURY_CUTTER_BASE_POWER * mult, 1, FURY_CUTTER_POWER_CAP)


class FuryCutter(NamedTuple):
    multiplier: jax.Array  # fury_cutter_mult after the event
    turns: jax.Array       # fury_cutter_turns after the event


def fury_cutter_use(table, move, multiplier, turns, *, damage_calculated, on_hit):
    """The user's volatile through one use: the basePowerCallback, then the Gen 3 onHit.

    `damage_calculated`: getDamage ran for this target (accuracy, immunity, TryHit and Protect passed; a hit on a
    Substitute still computes damage). It adds the volatile when absent: multiplier 1, duration 2 (data/moves.ts:
    6316-6317, :6329-6332). `on_hit`: the move's onHit ran (data/mods/gen3/moves.ts:327-329), adding the volatile again:
    a restart doubles the multiplier while it is < 16 and resets the duration to 2 (data/mods/gen4/moves.ts:545-550);
    on an absent volatile it would start it instead. A miss runs neither, so the volatile simply ages out
    (fury_cutter_residual).

    Contract: a hit on a Substitute is damage_calculated=True, on_hit=False (the target is nulled before onHit,
    sim/battle-actions.ts:1122-1126, :1255, :1337-1339). A hit that KOs the target is damage_calculated=True,
    on_hit=True (a fainted target is still a target there).
    """
    mult, left = jnp.asarray(multiplier), jnp.asarray(turns)
    is_fc = table.fury_cutter[move]
    start = is_fc & jnp.asarray(damage_calculated) & (mult <= 0)
    mult = jnp.where(start, 1, mult)
    left = jnp.where(start, FURY_CUTTER_DURATION, left)
    hit = is_fc & jnp.asarray(on_hit)
    restart = hit & (mult > 0)
    fresh = hit & (mult <= 0)
    mult = jnp.where(restart & (mult < FURY_CUTTER_MAX_MULTIPLIER), mult * 2, mult)
    mult = jnp.where(fresh, 1, mult)
    left = jnp.where(hit, FURY_CUTTER_DURATION, left)
    return FuryCutter(mult, left)


def fury_cutter_residual(multiplier, turns, *, eligible):
    """Residual duration tick (sim/battle.ts:530-537): -1, and at 0 the volatile ends (multiplier 0).

    `eligible`: the holder is a living active (a fainted holder's handlers are skipped, sim/battle.ts:527-529).
    """
    mult, left = jnp.asarray(multiplier), jnp.asarray(turns)
    tick = jnp.asarray(eligible) & (left > 0)
    left = jnp.where(tick, left - 1, left)
    ended = tick & (left == 0)
    return FuryCutter(jnp.where(ended, 0, mult), left)


def fury_cutter_clear(multiplier, turns, *, eligible):
    """clearVolatile at switch-out and at a faint ends furycutter. Baton Pass copies it (no noCopy on the condition,
    data/moves.ts:6328-6339, data/mods/gen4/moves.ts:543-551; sim/pokemon.ts:1270-1274 copies multiplier and duration),
    so the wire batch copies both leaves to the recipient before clearing the passer."""
    mult, left = jnp.asarray(multiplier), jnp.asarray(turns)
    e = jnp.asarray(eligible)
    return FuryCutter(jnp.where(e, 0, mult), jnp.where(e, 0, left))


# ---------------------------------------------------------------- Beat Up

class BeatUpHitters(NamedTuple):
    slots: jax.Array  # [...,6] physical party indices in hit order, -1 after the last hitter
    count: jax.Array  # [...] number of hits (0: the move deals no damage)


def beat_up_hitters(party_order, hp, status):
    """move.allies (data/mods/gen3/moves.ts:37): side.pokemon in its CURRENT order, keeping members that are not
    fainted and have no major status. The user is one of them only if it has no status.

    `party_order` [...,6]: physical party indices in Showdown's side.pokemon order (-1 for an empty position). It starts
    as the team order and changes at every switch-in, where the incoming and the outgoing active swap positions
    (sim/battle-actions.ts:145, :151-153); BattleState does not hold it (wire batch). `hp`, `status` [...,6] are by
    physical index (status 0 = none, gpu_engine/mechanics.py:16).

    Contract: `party_order` comes from ONE authoritative source, a registered `party_order` leaf or the engine's
    installed-switch permutation (gpu_engine/engine_request_order.py:147-156); never reconstructed from HP/status.
    """
    order = jnp.asarray(party_order)
    safe = jnp.clip(order, 0, 5)
    alive = jnp.take_along_axis(jnp.asarray(hp), safe, axis=-1) > 0
    clean = jnp.take_along_axis(jnp.asarray(status), safe, axis=-1) == m.NONE
    valid = (order >= 0) & alive & clean
    position = jnp.arange(order.shape[-1])
    key = jnp.where(valid, position, position + order.shape[-1])
    ranked = jnp.argsort(key, axis=-1)
    slots = jnp.take_along_axis(order, ranked, axis=-1)
    keep = jnp.take_along_axis(valid, ranked, axis=-1)
    return BeatUpHitters(jnp.where(keep, slots, -1), jnp.sum(valid, axis=-1))


def beat_up_stats(table, party_species, hitters, target_species):
    """Per-hit (attack, defense) for Beat Up: each hitter's species base Atk (onModifySpA returns it with
    event.modifier 1, data/mods/gen3/moves.ts:42-49) and the target's species base Def (onFoeModifySpD,
    :50-54). Both read set.species, i.e. the original species, which BattleState keeps in `species` even while
    transformed (gpu_engine/state.py:102-105). `party_species` [...,6] by physical index; returns [...,6] attack
    (0 where no hitter) and [...] defense.
    """
    slots = hitters.slots
    species = jnp.take_along_axis(jnp.asarray(party_species), jnp.clip(slots, 0, 5), axis=-1)
    attack = jnp.where(slots >= 0, table.base_atk[species], 0)
    return attack, table.base_def[jnp.asarray(target_species)]


def beat_up_hit_damage(*, level, attack, defense, critical, roll, phase1_num=1, phase1_den=1, screen=False):
    """One Beat Up hit: Gen 3 getDamage with BP 10, the replaced stats, Special and type '???'.

    '???' gets no STAB (data/mods/gen3/scripts.ts:97), neutral effectiveness and no immunity (sim/pokemon.ts:2267),
    and no weather modifier; Special is never burn-halved (:59). Boost stages are irrelevant because the stat events
    replace the whole stat (event.modifier 1). `critical` and `roll` (85..100) are this hit's own draws: hit 1
    draws[s][4]/[s][5], hit 2 effect[s][0]/[s][1], hits 3-6 the multihit stream columns 1-8 (g01 3.3).
    `phase1_*`/`screen` pass through the ModifyDamagePhase1 chain (Light Screen once M05 is wired).
    """
    return m.gen3_damage(level=level, power=BEAT_UP_POWER, attack=attack, defense=defense,
        physical=False, critical=critical, typeless=True, phase1_num=phase1_num, phase1_den=phase1_den,
        screen=screen, roll=roll)


class BeatUpOutcome(NamedTuple):
    hp: jax.Array          # target HP after the hits
    hits: jax.Array        # hits that ran (the -hitcount value; 0 when count was 0)
    total: jax.Array       # sum of damage dealt (move.totalDamage)
    last: jax.Array        # damage of the last hit that ran (what gotAttacked records, scripts.ts:470, :486)


def beat_up_apply_unsubstituted(target_hp, hit_damage, count):
    """The Gen 3 hit loop (data/mods/gen3/scripts.ts:431-473) against a target with NO Substitute: hit i runs while
    i < count and the target has HP; each hit removes min(damage, hp) (sim/pokemon.ts:1618-1628). Endure, Focus Band
    and a Substitute are the caller's (the existing per-hit capacity rule, transition.py Bonemerang block).
    `hit_damage` [...,6] in hit order.

    NOT the general resolver: the wire batch resolves Beat Up through M01's per-hit multi-hit path (Substitute,
    Endure, Focus Band, King's Rock, per-hit Update and last-hit bookkeeping per hit, data/mods/gen3/scripts.ts:
    431-492). This is the reference form for the no-Substitute, no-intervention case only.
    """
    hp = jnp.asarray(target_hp)
    dmg = jnp.asarray(hit_damage)
    count = jnp.asarray(count)
    hits = jnp.zeros_like(hp)
    total = jnp.zeros_like(hp)
    last = jnp.zeros_like(hp)
    for i in range(MAX_BEAT_UP_HITS):
        runs = (i < count) & (hp > 0)
        dealt = jnp.where(runs, jnp.minimum(hp, dmg[..., i]), 0)
        hp = hp - dealt
        hits = hits + runs.astype(hits.dtype)
        total = total + dealt
        last = jnp.where(runs, dealt, last)
    return BeatUpOutcome(hp, hits, total, last)


# ---------------------------------------------------------------- High Jump Kick / Jump Kick

def resolved_fighting_immunity(type_immune, foresight):
    """[B] bool: target.runImmunity('Fighting') is false (sim/pokemon.ts:2259-2276). `type_immune`: the target's
    current types give Fighting a 0 multiplier (Ghost). `foresight`: the target has the Foresight volatile, whose
    onNegateImmunity (data/moves.ts:6117-6119) negates Ghost's Fighting immunity, so the result is False. Wonder Guard
    is NOT this immunity and must not be passed in `type_immune`. The wire batch may instead pass M09a's own resolved
    mask straight to crash_applies."""
    return jnp.asarray(type_immune, bool) & ~jnp.asarray(foresight, bool)


def crash_applies(table, move, *, reached_try_move_hit, landed, resolved_fighting_immune):
    """Gen 3 onMoveFail runs and damages the user (data/mods/gen3/moves.ts:360-366, :375-381).

    `reached_try_move_hit`: useMoveInner called tryMoveHit (the move executed with a living target; not stopped by
    BeforeMove, TryMove or a missing target, data/mods/gen3/scripts.ts:212-215, :256-267). `landed`: tryMoveHit
    returned a truthy result (accuracy passed, no Protect, no immunity, TryHit passed; a Substitute hit counts as
    landed). `resolved_fighting_immune`: target.runImmunity('Fighting') is false AFTER the NegateImmunity event
    (sim/pokemon.ts:2272-2275), i.e. the Foresight-resolved immunity (resolved_fighting_immunity), never the raw
    type-chart product. Wonder Guard is not this immunity (it is an onTryHit failure, so it only makes `landed`
    False and the kick crashes).
    """
    return (table.crash[move] & jnp.asarray(reached_try_move_hit) & ~jnp.asarray(landed)
        & ~jnp.asarray(resolved_fighting_immune, bool))


def crash_damage(full_damage, target_max_hp):
    """clampIntRange(damage / 2, 1, floor(target.maxhp / 2)) (data/mods/gen3/moves.ts:364, :379).

    `full_damage` is getDamage(source, target, move, true): the ordinary Gen 3 damage against that target with its own
    crit and damage roll, before any Substitute, Endure or immunity-from-TryHit. clampIntRange floors, then raises to
    the minimum, then lowers to the maximum (order matters only when floor(maxhp/2) is 0).
    """
    half = jnp.asarray(full_damage) // 2
    return jnp.minimum(jnp.maximum(half, 1), jnp.asarray(target_max_hp) // 2)


class CrashEvent(NamedTuple):
    amount: jax.Array   # [B] int32, the crash damage battle.damage passes to the user's Damage event (0 off `applies`;
                        #   may be 0 ON `applies`: a cap of floor(target.maxhp / 2) = 0, e.g. Foresight-negated Shedinja)
    applies: jax.Array  # [B] bool, battle.damage on the user runs its Damage event (user alive), WHATEVER the amount,
                        #   zero included. THIS is the Focus Band DRAW mask: onDamage calls randomChance(1, 10) first,
                        #   before testing lethality (data/items.ts:2273)
    lethal: jax.Array   # [B] bool, applies and amount >= user HP: the lanes where a successful Focus Band draw
                        #   SAVES the user (`damage >= target.hp`, data/items.ts:2273). NOT the draw mask


def crash_event(user_hp, amount, *, applies):
    """The crash's battle.damage call on the user, RETURNED for the caller (no HP is subtracted here).

    spreadDamage (sim/battle.ts:2135-2171) skips a user at 0 HP, accepts a damage of 0 (:2135 lets `0` through, :2147
    clamps only nonzero values), runs the user's Damage event with the move as effect (:2155; the kicks pass `move`,
    data/mods/gen3/moves.ts:364, :379), and only then calls pokemon.damage and emits `-damage` (:2171-2188). So a crash
    of amount 0 (the cap floor(target.maxhp / 2) is 0 against a Foresight-negated Shedinja, data/mods/gen3/moves.ts:364,
    :379) still runs the Damage event, and Focus Band's onDamage still DRAWS (randomChance first, data/items.ts:2273).

    Outputs: `applies` is the Damage-event mask and therefore the Focus Band DRAW mask (every living crashing user,
    amount 0 included). `lethal` is the SAVE mask (the draw succeeded AND amount >= HP keeps the user at 1 HP); it is
    NOT the draw mask. The caller draws on `applies`, saves on `draw & lethal`, and subtracts the gated amount itself.
    `applies` (the argument) is crash_applies' mask."""
    hp, amount = jnp.asarray(user_hp, jnp.int32), jnp.asarray(amount, jnp.int32)
    hurt = jnp.asarray(applies, bool) & (hp > 0)
    return CrashEvent(jnp.where(hurt, amount, 0), hurt, hurt & (amount >= hp))


def apply_crash_no_item(user_hp, event):
    """NOT FOR THE FULL ENGINE. Subtracts a crash_event's amount directly (pokemon.damage, sim/pokemon.ts:1618-1628:
    floored at 0; a 0 result is a faint the caller resolves). Valid only when the crashing user holds no item with a
    Damage handler (no Focus Band), i.e. when the Damage event cannot change the amount; the full item engine must
    route crash_event through its survival gate instead."""
    hp = jnp.asarray(user_hp, jnp.int32)
    return jnp.where(event.applies, jnp.maximum(0, hp - event.amount), hp)


# ---------------------------------------------------------------- base power resolution

def resolve_power(table, move, power, *, target_weight, fury_cutter_multiplier):
    """basePowerCallback results for the batch, before the BasePower event (sim/battle-actions.ts:1675-1708).

    Low Kick: low_kick_power(target_weight); Fury Cutter: fury_cutter_power(the user's leaf before this use);
    Beat Up: 10 per hit. Every other move keeps `power` (High Jump Kick and Jump Kick have fixed metadata power).
    """
    power = jnp.where(table.low_kick[move], low_kick_power(target_weight), power)
    power = jnp.where(table.fury_cutter[move], fury_cutter_power(fury_cutter_multiplier), power)
    return jnp.where(table.beat_up[move], BEAT_UP_POWER, power)
