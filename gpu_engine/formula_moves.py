"""Gen 3 HP- and level-formula moves: Eruption, Water Spout, Endeavor, Super Fang, Psywave, False Swipe.

Module only (Gen 3 batch M11a-mod): a pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch (W03) connects them to the base-power resolution, the damage result, the critical flag, the Try step
and the damage capacity in gpu_engine/transition.py. No new BattleState leaf is needed (docs/gen3/README.md: "G11's
formula moves other than Low Kick need no state"). Psywave reads one draw of the `random_power` ChanceInputs stream
(docs/gen3/g01_multi_hit.md section 3.3: shape [B,2], bound 30300, salt 2828427, Psywave = 50 + v % 101).

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/). Gen 3 damage goes
through sim/battle-actions.ts getDamage (no gen3/gen4 override) and Gen 3's own tryMoveHit
(data/mods/gen3/scripts.ts:287-500):
- Eruption data/moves.ts:4894-4911 and Water Spout data/moves.ts:20668-20685 (no gen3-gen8 mod entry): basePower 150,
  `basePowerCallback: move.basePower * pokemon.hp / pokemon.maxhp` (:4898-4902, :20672-20676); getDamage then
  clampIntRange(basePower, 1) (sim/battle-actions.ts:1679) before the BasePower event (:1708). Target
  allAdjacentFoes, but in singles there is one target, so no spread modifier (data/mods/gen3/scripts.ts:238, :69).
- Endeavor data/moves.ts:4790-4810 + data/mods/gen4/moves.ts:421-429: `damageCallback: target.hp - pokemon.hp`
  (getUndynamaxedHP is plain hp without Dynamax, sim/pokemon.ts:769-775); gen4 onTry: `if (pokemon.hp >= target.hp)
  { -fail; return null }`. Try runs at data/mods/gen3/scripts.ts:302, before Invulnerability, immunity, the accuracy
  roll and TryHit (Protect, Wonder Guard) (:322-397).
- Super Fang data/moves.ts:18468-18483 (no mod entry): `damageCallback: clampIntRange(target.hp / 2, 1)`.
- Psywave data/moves.ts:14297-14313 + data/mods/gen5/moves.ts:651-654 (accuracy 80) + data/mods/gen7/moves.ts:727-730
  (isNonstandard null): `damageCallback: random(50, 151) * pokemon.level / 100`, not floored there (:14302).
  random(50, 151) is uniform on 50..150 (sim/prng.ts:91-102). The fraction is removed when the damage is applied:
  spreadDamage clampIntRange(damage, 1) (sim/battle.ts:2147, :2162) and Pokemon.damage `if (d < 1 && d > 0) d = 1;
  d = trunc(d)` (sim/pokemon.ts:1618-1621).
- damageCallback moves return at sim/battle-actions.ts:1665, after the type-immunity check (:1660-1662) and before the
  critical-hit roll (:1682-1701) and the damage roll: no crit, no roll, no STAB or effectiveness multiplier. Wonder
  Guard's TryHit still blocks them (data/mods/gen4/abilities.ts:593-597: only Status and ??? pass), which the step's
  `immune` mask already carries.
- False Swipe data/moves.ts:5145-5161 (no mod entry): `onDamagePriority: -20; onDamage: if (damage >= target.hp)
  return target.hp - 1`. The Damage event runs only in spreadDamage on the Pokemon (sim/battle.ts:2155); a hit on a
  Substitute goes through the gen4 substitute condition (data/mods/gen4/moves.ts:1309-1340), which runs no Damage
  event, so the Substitute can break normally.

Not represented here: Psywave's fractional damage against a Substitute. The gen4 substitute condition subtracts the
unfloored getDamage value from the Substitute's HP (data/mods/gen4/moves.ts:1313-1322), so the Substitute can hold a
fractional remainder, which an integer `substitute_hp` cannot. The first such hit breaks or keeps the Substitute exactly
as the floored value does, and later integer hits agree too (an integer hit D breaks a remainder R iff D >= ceil(R)),
but a second fractional Psywave hit on the same Substitute can differ. The fraction is zero for every roll only at
level 100. The wire batch must refuse that case (see the batch RESULT); `psywave_damage` is exact for a hit on the
Pokemon.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# data/moves.ts:4898-4902 (Eruption), :20672-20676 (Water Spout): basePower * hp / maxhp.
HP_SCALED_MOVES = ("eruption", "waterspout")
# data/moves.ts:4794-4796 damageCallback; data/mods/gen4/moves.ts:423-428 onTry.
ENDEAVOR = "endeavor"
# data/moves.ts:18472-18474 damageCallback: clampIntRange(target.hp / 2, 1).
SUPER_FANG = "superfang"
# data/moves.ts:14301-14303 damageCallback: random(50, 151) * level / 100.
PSYWAVE = "psywave"
# data/moves.ts:5154-5157 onDamage: damage >= target.hp -> target.hp - 1.
FALSE_SWIPE = "falseswipe"
# random(50, 151): from 50 inclusive, 151 exclusive (sim/prng.ts:101), so 101 values.
PSYWAVE_MIN = 50
PSYWAVE_SPAN = 101
# docs/gen3/g01_multi_hit.md 3.3: random_power bound 30300 = lcm(100, 10, 101, 3); 30300 = 300 * 101, so v % 101 is
# unbiased.
RANDOM_POWER_BOUND = 30300


class FormulaMoveTable(NamedTuple):
    hp_scaled: jax.Array    # [M] bool, Eruption / Water Spout basePowerCallback
    endeavor: jax.Array     # [M] bool, Endeavor damageCallback and onTry
    half_hp: jax.Array      # [M] bool, Super Fang damageCallback
    psywave: jax.Array      # [M] bool, Psywave damageCallback
    false_swipe: jax.Array  # [M] bool, False Swipe onDamage


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no callback fields): vocabulary moves only."""
    names = metadata["vocabulary"]["moves"]
    return FormulaMoveTable(
        jnp.asarray([name in HP_SCALED_MOVES for name in names], bool),
        jnp.asarray([name == ENDEAVOR for name in names], bool),
        jnp.asarray([name == SUPER_FANG for name in names], bool),
        jnp.asarray([name == PSYWAVE for name in names], bool),
        jnp.asarray([name == FALSE_SWIPE for name in names], bool))


def fixed_damage(table, move):
    """[B] bool: the move's damage comes from a damageCallback (Endeavor, Super Fang, Psywave), so the step's
    `power > 0` gates (a basePower-0 row) must also admit it as a damaging hit."""
    return table.endeavor[move] | table.half_hp[move] | table.psywave[move]


def hp_scaled_power(base_power, hp, max_hp):
    """[B] int32 Eruption / Water Spout base power: clampIntRange(basePower * hp / maxhp, 1).

    The callback's binary64 quotient (data/moves.ts:4899) is floored by clampIntRange (sim/battle-actions.ts:1679).
    With integer operands below 2**20 a non-integer quotient is at least 1/maxhp away from an integer, far more than
    one binary64 ulp, so the integer floor division equals the simulator's floor of the float quotient.
    """
    base = jnp.asarray(base_power, jnp.int32)
    hp = jnp.asarray(hp, jnp.int32)
    max_hp = jnp.maximum(jnp.asarray(max_hp, jnp.int32), 1)
    return jnp.maximum(1, base * hp // max_hp)


def power(table, move, base_power, hp, max_hp):
    """[B] int32: the base power after the move's basePowerCallback, before the BasePower event.

    `base_power` is the step's power for the move (the table's metadata basePower, 150 for both members); `hp` and
    `max_hp` are the user's current and maximum HP when it moves. Other rows keep `base_power`. The wire batch calls
    this where `variable.resolve` runs, before `combat.base_power` (Blaze / Torrent / Thick Fat), which matches the
    simulator's order (callback :1676, clamp :1679, BasePower event :1708).
    """
    base = jnp.asarray(base_power, jnp.int32)
    return jnp.where(table.hp_scaled[move], hp_scaled_power(base, hp, max_hp), base)


def endeavor_fails(table, move, user_hp, target_hp):
    """[B] bool: Endeavor's gen4 onTry returns null with `-fail` when the user's HP is at least the target's
    (data/mods/gen4/moves.ts:423-428). Try runs before the accuracy roll, Protect and immunity
    (data/mods/gen3/scripts.ts:302-304), so a failure is neither a miss nor an immunity."""
    return table.endeavor[move] & (jnp.asarray(user_hp, jnp.int32) >= jnp.asarray(target_hp, jnp.int32))


def psywave_percent(draw):
    """[B] int32 in 50..150: random(50, 151) from one `random_power` draw in [0, RANDOM_POWER_BOUND)."""
    return PSYWAVE_MIN + jnp.asarray(draw, jnp.int32) % PSYWAVE_SPAN


def psywave_damage(level, draw):
    """[B] int32 Psywave damage on the Pokemon: max(1, floor(random(50, 151) * level / 100)).

    data/moves.ts:14302 leaves the fraction; spreadDamage's clampIntRange(damage, 1) and Pokemon.damage
    (sim/pokemon.ts:1620-1621: below 1 becomes 1, then trunc) floor it with a minimum of 1.
    """
    return jnp.maximum(1, psywave_percent(draw) * jnp.asarray(level, jnp.int32) // 100)


def super_fang_damage(target_hp):
    """[B] int32: clampIntRange(target.hp / 2, 1) (data/moves.ts:18473) = max(1, floor(hp / 2))."""
    return jnp.maximum(1, jnp.asarray(target_hp, jnp.int32) // 2)


def endeavor_damage(user_hp, target_hp):
    """[B] int32: target.hp - pokemon.hp (data/moves.ts:4795); positive whenever onTry passed. 0 on a failed lane."""
    return jnp.maximum(0, jnp.asarray(target_hp, jnp.int32) - jnp.asarray(user_hp, jnp.int32))


def damage(table, move, ordinary_damage, *, user_hp, target_hp, level, psywave_draw, immune):
    """[B] int32 getDamage for the damageCallback members; other rows keep `ordinary_damage`.

    `target_hp` is the target Pokemon's current HP (also behind a Substitute: getDamage reads target.hp and the gen4
    substitute condition caps the result at the Substitute's HP, which the step's capacity already does). `level` is
    the user's level and `psywave_draw` its `random_power` draw. A type immunity or Wonder Guard (`immune`) gives 0
    (sim/battle-actions.ts:1660-1662; data/mods/gen3/scripts.ts:398-400).
    """
    fixed = jnp.where(table.endeavor[move], endeavor_damage(user_hp, target_hp),
        jnp.where(table.half_hp[move], super_fang_damage(target_hp), psywave_damage(level, psywave_draw)))
    fixed = jnp.where(jnp.asarray(immune, bool), 0, fixed)
    return jnp.where(fixed_damage(table, move), fixed, jnp.asarray(ordinary_damage, jnp.int32))


def critical(table, move, ordinary_critical):
    """[B] bool: a damageCallback move never rolls a critical hit (getDamage returns at sim/battle-actions.ts:1665,
    before :1682-1701), so the step's crit flag is cleared on those rows. Eruption, Water Spout and False Swipe crit
    normally."""
    return jnp.asarray(ordinary_critical, bool) & ~fixed_damage(table, move)


def false_swipe_capacity(table, move, capacity, target_hp, hits_sub):
    """[B] int32: False Swipe's onDamage (data/moves.ts:5155-5157) turns damage >= target.hp into target.hp - 1 on the
    Pokemon. As a cap on the step's damage capacity this is min(capacity, hp - 1); on a Substitute (no Damage event,
    data/mods/gen4/moves.ts:1309-1340) the capacity is unchanged. A 1-HP target takes 0: the Damage event returns 0
    and Pokemon.damage(0) changes nothing (sim/battle.ts:2155-2171, sim/pokemon.ts:1619)."""
    capped = jnp.minimum(jnp.asarray(capacity, jnp.int32), jnp.maximum(0, jnp.asarray(target_hp, jnp.int32) - 1))
    applies = table.false_swipe[move] & ~jnp.asarray(hits_sub, bool)
    return jnp.where(applies, capped, jnp.asarray(capacity, jnp.int32))
