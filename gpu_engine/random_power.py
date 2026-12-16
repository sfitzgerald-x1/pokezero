"""Gen 3 random-power moves: Magnitude, Present and Tri Attack's random status.

Module only (Gen 3 batch M11c-mod): pure table builder, the `random_power` chance-stream sampler and lane functions.
Nothing here is called by the step yet; the wire batch (W15) appends the stream to ChanceInputs and connects the
functions to gpu_engine/transition.py.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Magnitude, data/moves.ts:10897-10940 (accuracy 100, basePower 0, Ground, target allAdjacent, pp 30); the only mod
  entry is data/mods/gen7/moves.ts:563-566 (isNonstandard only). onModifyMove (:10907-10931): i = random(100);
  i < 5 -> magnitude 4, BP 10; < 15 -> 5, 30; < 35 -> 6, 50; < 65 -> 7, 70; < 85 -> 8, 90; < 95 -> 9, 110;
  else 10, 150. The magnitude number is public (`-activate|USER|move: Magnitude|N`, :10932-10934).
- Present, data/moves.ts:13924-13949 (accuracy 90, basePower 0, Normal, target normal, pp 15, no contact flag); no
  gen3-gen8 mod entry. onModifyMove (:13933-13945): rand = random(10); rand < 2 -> move.heal = [1, 4] and
  move.infiltrates = true (basePower stays 0); < 6 -> BP 40; < 9 -> BP 80; else BP 120.
- Tri Attack, data/moves.ts:19852-19871 (accuracy 100, basePower 80, Normal, target normal); no gen3-gen8 mod entry
  (data/mods/gen1 and gen2 only). secondary {chance: 20, onHit: sample(['brn', 'par', 'frz']) then
  target.trySetStatus(status, source)} (:19861-19867). Gen 3 makes it Physical (Normal is not a special type,
  data/mods/gen3/scripts.ts:5-13); the engine metadata already carries the Gen 3 class.
- Both onModifyMove handlers run in Gen 3 useMoveInner (data/mods/gen3/scripts.ts:163), after BeforeMove and before
  the accuracy roll, so the draw is taken even when the move then misses or is blocked.

Present's heal branch, traced through the Gen 3 path (the Gen 3 view resolves several points differently from the
move text):
- Natural immunity (a Ghost target) is checked in tryMoveHit (data/mods/gen3/scripts.ts:333-340) and ends the move
  with -immune after the accuracy roll (:398-401): no heal.
- Wonder Guard (data/mods/gen4/abilities.ts:586-599, inherited) returns null for any non-Status move that is not
  super-effective; Present is Physical, so it blocks every branch, the heal included (the engine's
  combat.wonder_guard_blocks already does this for a Physical row).
- A Substitute blocks the heal: the Gen 3 view of the substitute condition is data/mods/gen4/moves.ts:1305-1341, whose
  onTryPrimaryHit (:1309-1318) ignores `move.infiltrates` (only data/moves.ts:18349, the Gen 5+ view, checks it). It
  calls getDamage, which returns undefined for basePower 0 (sim/battle-actions.ts:1678), so it prints -fail and returns
  null: no heal and no Substitute damage.
- Otherwise getDamage returns undefined before the critical roll (sim/battle-actions.ts:1678 vs :1682-1701): no crit,
  no damage roll, no damage and no DamagingHit (spreadMoveHit counts numeric damage only, :1171-1178).
  runMoveEffects (sim/battle-actions.ts:1260-1281): a target at full HP fails (-fail|TARGET|heal); else
  battle.heal(floor(baseMaxhp * 1 / 4)) (gen < 5 floors, :1268-1269), which pokemon.heal caps at maxhp - hp
  (sim/pokemon.ts:1663-1675; sim/battle.ts:2294-2309).

Not represented here: Magnitude's hit on a Dig user and its x2 (group G3, batch M04); Tri Attack's Safeguard gate
(group G4, batch M05). The status admission (already statused, Fire vs brn, Ice vs frz, sun vs frz, Limber, Water
Veil, Magma Armor, Shield Dust, Serene Grace, Substitute, Synchronize, Lum) is the existing secondary.apply path;
this module only chooses the status.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m


MAGNITUDE = "magnitude"     # data/moves.ts:10897
PRESENT = "present"         # data/moves.ts:13924
TRI_ATTACK = "triattack"    # data/moves.ts:19852

# docs/gen3/g01_multi_hit.md section 3.3: ChanceInputs.random_power, [B,2], bound 30300 = lcm(100, 10, 101, 3), salt
# 2828427. Magnitude reads v % 100, Present v % 10, Tri Attack v % 3; Psywave (batch M11a) reads v % 101. Every
# modulus divides the bound, so each decoded value is exactly uniform.
RANDOM_POWER_SALT = 2828427
RANDOM_POWER_BOUND = 30300

# data/moves.ts:10908-10930: random(100) thresholds, then the base power and magnitude number of each band.
MAGNITUDE_MODULUS = 100
MAGNITUDE_THRESHOLDS = (5, 15, 35, 65, 85, 95)
MAGNITUDE_POWERS = (10, 30, 50, 70, 90, 110, 150)
MAGNITUDE_LEVELS = (4, 5, 6, 7, 8, 9, 10)

# data/moves.ts:13934-13944: random(10) thresholds; band 0 is the heal (basePower stays 0).
PRESENT_MODULUS = 10
PRESENT_THRESHOLDS = (2, 6, 9)
PRESENT_POWERS = (0, 40, 80, 120)
PRESENT_HEAL = (1, 4)       # move.heal = [1, 4] (:13936)

# data/moves.ts:19861-19866: secondary chance 20, then sample(['brn', 'par', 'frz']) in this order.
TRI_ATTACK_CHANCE = 20
TRI_ATTACK_STATUSES = (m.BRN, m.PAR, m.FRZ)


class RandomPowerTable(NamedTuple):
    magnitude: jax.Array    # [M] bool
    present: jax.Array      # [M] bool
    tri_attack: jax.Array   # [M] bool


class RandomPower(NamedTuple):
    power: jax.Array            # [B] int32, base power after onModifyMove (other rows: the caller's power)
    heal: jax.Array             # [B] bool, Present's heal branch (power 0)
    magnitude_level: jax.Array  # [B] int32, Magnitude's public number 4..10; 0 on other rows


class PresentHeal(NamedTuple):
    amount: jax.Array   # [B] int32, HP restored to the target (0 when nothing is healed)
    failed: jax.Array   # [B] bool, the heal branch reached runMoveEffects on a full-HP target (-fail|TARGET|heal)


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no onModifyMove or secondary onHit): vocabulary moves only."""
    names = metadata["vocabulary"]["moves"]
    return RandomPowerTable(
        jnp.asarray([name == MAGNITUDE for name in names], bool),
        jnp.asarray([name == PRESENT for name in names], bool),
        jnp.asarray([name == TRI_ATTACK for name in names], bool))


def random_power_chance(keys):
    """ChanceInputs.random_power [B,2] int32 in [0, RANDOM_POWER_BOUND) from the step's split keys.

    `keys` is split(state.keys, 2)[:, 1], the same keys sample_chance_inputs passes to shed_skin_chance; the draw is
    its own fold_in, so no existing field and no key advance reads it (g01_multi_hit.md 3.2 rules 1-2).
    """
    return jax.vmap(lambda key: jax.random.randint(
        jax.random.fold_in(key, RANDOM_POWER_SALT), (2,), 0, RANDOM_POWER_BOUND))(keys)


def _band(value, thresholds):
    value = jnp.asarray(value, jnp.int32)
    band = jnp.zeros_like(value)
    for threshold in thresholds:
        band = band + (value >= threshold).astype(jnp.int32)
    return band


def magnitude_band(draw):
    """[B] int32 band 0..6 of random(100) = draw % 100 (data/moves.ts:10908-10930)."""
    return _band(jnp.asarray(draw, jnp.int32) % MAGNITUDE_MODULUS, MAGNITUDE_THRESHOLDS)


def magnitude_power(draw):
    return jnp.asarray(MAGNITUDE_POWERS, jnp.int32)[magnitude_band(draw)]


def magnitude_level(draw):
    return jnp.asarray(MAGNITUDE_LEVELS, jnp.int32)[magnitude_band(draw)]


def present_band(draw):
    """[B] int32 band 0..3 of random(10) = draw % 10 (data/moves.ts:13934-13944); band 0 is the heal."""
    return _band(jnp.asarray(draw, jnp.int32) % PRESENT_MODULUS, PRESENT_THRESHOLDS)


def present_power(draw):
    return jnp.asarray(PRESENT_POWERS, jnp.int32)[present_band(draw)]


def present_heals(draw):
    return present_band(draw) == 0


def tri_attack_status(draw):
    """[B] int32 status code of sample(['brn', 'par', 'frz']) = that list's [draw % 3] (data/moves.ts:19864)."""
    return jnp.asarray(TRI_ATTACK_STATUSES, jnp.int32)[jnp.asarray(draw, jnp.int32) % 3]


def resolve_power(table, move, power, draw):
    """onModifyMove for every lane: Magnitude and Present rows get their drawn base power, others keep `power`.

    Call before every power-dependent step (the BasePower chain in combat.base_power, gen3_damage), where
    variable_moves.resolve is called; `draw` is the acting side's ChanceInputs.random_power.
    """
    is_magnitude = table.magnitude[move]
    is_present = table.present[move]
    power = jnp.asarray(power, jnp.int32)
    power = jnp.where(is_magnitude, magnitude_power(draw), power)
    power = jnp.where(is_present, present_power(draw), power)
    return RandomPower(power, is_present & present_heals(draw),
                       jnp.where(is_magnitude, magnitude_level(draw), 0).astype(jnp.int32))


def damage(heal, ordinary_damage):
    """[B] int32: Present's heal branch deals no damage (getDamage returns undefined, battle-actions.ts:1678).

    gen3_damage already returns 0 for power 0; this keeps a fixed-damage or Counter override from writing one.
    """
    return jnp.where(jnp.asarray(heal, bool), 0, jnp.asarray(ordinary_damage, jnp.int32))


def critical(heal, ordinary_critical):
    """[B] bool: no critical hit on the heal branch (getDamage returns at :1678, before the crit roll at :1682)."""
    return jnp.asarray(ordinary_critical, bool) & ~jnp.asarray(heal, bool)


def present_heal(heal, target_hp, target_max_hp, *, landed, substitute):
    """Present's heal on the target (sim/battle-actions.ts:1260-1281).

    `landed`: the move hit (accuracy passed, not protected, no natural immunity, no Wonder Guard); `substitute`: the
    target has a Substitute, which blocks the heal in the Gen 3 view (data/mods/gen4/moves.ts:1309-1318: -fail,
    no Substitute damage). A full-HP target fails; otherwise floor(max_hp / 4) (gen < 5 floors), capped at the
    missing HP. The engine's max_hp is the simulator's baseMaxhp (no Dynamax in Gen 3).
    """
    hp = jnp.asarray(target_hp, jnp.int32)
    max_hp = jnp.asarray(target_max_hp, jnp.int32)
    reaches = jnp.asarray(heal, bool) & jnp.asarray(landed, bool) & ~jnp.asarray(substitute, bool) & (hp > 0)
    full = hp >= max_hp
    amount = jnp.minimum(max_hp * PRESENT_HEAL[0] // PRESENT_HEAL[1], max_hp - hp)
    return PresentHeal(jnp.where(reaches & ~full, jnp.maximum(amount, 0), 0).astype(jnp.int32), reaches & full)


def secondary_chance(table, move, static_chance):
    """[B] int32 secondary chance: Tri Attack's 20 (data/moves.ts:19862), others keep the SecondaryTable's chance.

    Serene Grace's doubling stays in secondary.apply.
    """
    return jnp.where(table.tri_attack[move], TRI_ATTACK_CHANCE, jnp.asarray(static_chance, jnp.int32))


def secondary_status(table, move, draw, static_status):
    """[B] int32 status a passed secondary tries to set: Tri Attack's drawn brn/par/frz, others the static status.

    The draw is consumed only for the choice: whether the status lands (chance roll, Shield Dust, Substitute, an
    existing status, type/ability/sun immunity, Synchronize, Lum) is secondary.apply's existing law.
    """
    return jnp.where(table.tri_attack[move], tri_attack_status(draw), jnp.asarray(static_status, jnp.int32))
