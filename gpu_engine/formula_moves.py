"""Gen 3 HP- and level-formula moves: Eruption, Water Spout, Endeavor, Super Fang, Psywave, False Swipe.

Module only (Gen 3 batch M11a-mod): a pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch (W03) connects them to the base-power resolution, the damage result, the critical flag, the Try step
and the damage capacity in gpu_engine/transition.py. No new BattleState leaf is needed (docs/gen3/README.md: "G11's
formula moves other than Low Kick need no state"). Psywave reads one draw of the `random_power` ChanceInputs stream
(docs/gen3/g01_multi_hit.md section 3.3: shape [B,2], bound 30300, salt 2828427, Psywave = 50 + v % 101). The stream is
the ONE defined by gpu_engine/random_power.py (M11c): its bound, salt and sampler are imported, not redefined.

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

Psywave against a Substitute (reviewer M11a item 1). The Gen 3 callback is `(random(50, 151) * level) / 100`
(data/moves.ts:14302; the gen5 and gen7 mod entries change only accuracy and isNonstandard), so every value is r*L/100
with integers r in 50..150 and L in 1..100: the fraction always has denominator 100 (PSYWAVE_DENOMINATOR) before
reduction. The gen4 substitute condition subtracts that unfloored value from the Substitute's HP
(data/mods/gen4/moves.ts:1313-1322: `if (damage > sub.hp) damage = sub.hp; sub.hp -= damage; if (sub.hp <= 0) break`),
before any clamp (the clamps are spreadDamage's, sim/battle.ts:2147, :2162, which a Substitute hit never reaches).
`psywave_exact` returns the value as numerator / PSYWAVE_DENOMINATOR next to the floored integer used against the
Pokemon; `substitute_hit_exact` is the gen4 subtraction in units of 1/100 (the storage proposed to the reviewer in the
batch RESULT; not wired). Caveat: Showdown computes in binary64, so r*L/100 is rounded unless r*L is a multiple of 25;
the exact model can differ from binary64 only at an exact rational tie (damage == remaining Substitute HP) involving a
non-dyadic value (see the batch RESULT).

WIRE CONTRACT (binding on the wire batch; stated as the reviewer gave it in the module review verdict, M11a; nothing
below is implemented by this module):
1. Psywave into a Substitute: implement exact fractional Substitute state (the proposal goes to the reviewer before any
   wire batch) or formally refuse the unsupported combination; the latter does not meet the unrestricted full-run
   goal.
2. Endeavor's failure is a Try failure: run `endeavor_try` before invulnerability, immunity, accuracy and Protect
   (data/mods/gen4/moves.ts:421-429, data/mods/gen3/scripts.ts:292-323). A failed lane must not consume an accuracy
   draw or emit a miss.
3. False Swipe caps BEFORE Focus Band's activation decision (onDamagePriority -20 vs -40, data/moves.ts:5154-5157,
   data/items.ts:2271-2277): pass `false_swipe_damage(...).damage` as the damage Focus Band sees, not merely clamp the
   final HP afterwards. Psywave shares the existing M11c `random_power` stream (gpu_engine/random_power.py), not
   another stream.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .random_power import RANDOM_POWER_BOUND, RANDOM_POWER_SALT, random_power_chance
# Re-exported on purpose: the one shared random-power stream; the wire batch and the tests read these from here.
SHARED_RANDOM_POWER = (RANDOM_POWER_BOUND, RANDOM_POWER_SALT, random_power_chance)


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
# data/moves.ts:14302 divides by 100: the exact value is r * level / PSYWAVE_DENOMINATOR.
PSYWAVE_DENOMINATOR = 100
# RANDOM_POWER_BOUND (30300 = 300 * 101, so v % 101 is unbiased), RANDOM_POWER_SALT and random_power_chance are imported
# from gpu_engine/random_power.py above: one stream, one coordinate (docs/gen3/g01_multi_hit.md 3.3).


class FormulaMoveTable(NamedTuple):
    hp_scaled: jax.Array    # [M] bool, Eruption / Water Spout basePowerCallback
    endeavor: jax.Array     # [M] bool, Endeavor damageCallback and onTry
    half_hp: jax.Array      # [M] bool, Super Fang damageCallback
    psywave: jax.Array      # [M] bool, Psywave damageCallback
    false_swipe: jax.Array  # [M] bool, False Swipe onDamage


class PsywaveDamage(NamedTuple):
    numerator: jax.Array    # [B] int32, r * level: the callback value is numerator / denominator EXACTLY
    denominator: int        # PSYWAVE_DENOMINATOR (100), the same for every lane
    hp_damage: jax.Array    # [B] int32, max(1, floor(numerator / 100)): what a hit on the Pokemon removes


class SubstituteHit(NamedTuple):
    units: jax.Array        # [B] int32, Substitute HP after the hit, in units of 1/PSYWAVE_DENOMINATOR
    dealt_units: jax.Array  # [B] int32, Substitute HP removed, same units (the capped `damage`, gen4/moves.ts:1319-1322)
    broken: jax.Array       # [B] bool, `sub.hp <= 0` (gen4/moves.ts:1324): the Substitute breaks


class EndeavorTry(NamedTuple):
    failed: jax.Array    # [B] bool, onTry returned null: `-fail`, no accuracy draw, no `-miss`, no immunity message
    proceeds: jax.Array  # [B] bool, the lanes that may go on to Invulnerability, immunity, the accuracy draw, Protect


class FalseSwipeDamage(NamedTuple):
    damage: jax.Array              # [B] int32, the Damage event's relay value after False Swipe's onDamage (-20)
    capped: jax.Array              # [B] bool, False Swipe lowered the damage to hp - 1
    focus_band_reached: jax.Array  # [B] bool, the event reaches Focus Band's -40 handler (and its randomChance roll)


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


def endeavor_try(table, move, user_hp, target_hp, *, acts):
    """Endeavor's Try step, exposed as the gate BEFORE accuracy (reviewer M11a item 2).

    Gen 3 tryMoveHit runs singleEvent('Try') at data/mods/gen3/scripts.ts:302, before Invulnerability (:322), the type
    immunity (:333-340), the accuracy roll (:386) and TryHit / Protect (:391); a falsy Try returns false there (:303).
    So on `failed` lanes (acts, Endeavor, user HP >= target HP, data/mods/gen4/moves.ts:424) nothing later runs: no
    accuracy draw is consumed, no `-miss` and no `-immune` is printed, Protect is not consulted. `proceeds` is the mask
    the caller ANDs into everything after Try; non-Endeavor rows pass through as `acts`. The test reads the user's and
    the target's CURRENT HP (also a semi-invulnerable or Ghost target: Try precedes both checks).
    """
    acts = jnp.asarray(acts, bool)
    failed = acts & endeavor_fails(table, move, user_hp, target_hp)
    return EndeavorTry(failed, acts & ~failed)


def psywave_percent(draw):
    """[B] int32 in 50..150: random(50, 151) from one `random_power` draw in [0, RANDOM_POWER_BOUND).

    `draw` is the acting side's column of the shared stream, random_power.random_power_chance(keys)[:, side]."""
    return PSYWAVE_MIN + jnp.asarray(draw, jnp.int32) % PSYWAVE_SPAN


def psywave_exact(level, draw):
    """Psywave's callback value EXACTLY: numerator / PSYWAVE_DENOMINATOR with numerator = r * level, and the floored
    integer for a hit on the Pokemon (data/moves.ts:14302; spreadDamage clampIntRange(damage, 1), sim/battle.ts:2147,
    and Pokemon.damage trunc, sim/pokemon.ts:1620-1621). numerator <= 150 * 100, so int32 is exact."""
    numerator = psywave_percent(draw) * jnp.asarray(level, jnp.int32)
    return PsywaveDamage(numerator, PSYWAVE_DENOMINATOR, jnp.maximum(1, numerator // PSYWAVE_DENOMINATOR))


def psywave_damage(level, draw):
    """[B] int32 Psywave damage on the Pokemon: max(1, floor(random(50, 151) * level / 100)).

    data/moves.ts:14302 leaves the fraction; spreadDamage's clampIntRange(damage, 1) and Pokemon.damage
    (sim/pokemon.ts:1620-1621: below 1 becomes 1, then trunc) floor it with a minimum of 1. NOT the value a
    Substitute loses: use `psywave_exact` for that.
    """
    return psywave_exact(level, draw).hp_damage


def substitute_units(substitute_hp):
    """[B] int32 integer Substitute HP in units of 1/PSYWAVE_DENOMINATOR (Substitute starts at floor(maxhp / 4),
    data/moves.ts:18341, an integer)."""
    return jnp.asarray(substitute_hp, jnp.int32) * PSYWAVE_DENOMINATOR


def substitute_hit_exact(units, damage_units):
    """The gen4 substitute condition's subtraction (data/mods/gen4/moves.ts:1319-1324) in units of 1/100.

    `units` [B]: the Substitute's remaining HP times 100 (> 0 when a Substitute is up); `damage_units` [B]: the
    getDamage value times 100 (Psywave's `psywave_exact(...).numerator`, or 100 * an integer damage). `damage > hp`
    caps it at hp; hp -= damage; the Substitute breaks when hp <= 0. Exact rational arithmetic; see the module
    docstring for where binary64 can differ. Not wired: this is the representation proposed in the batch RESULT.
    """
    u = jnp.asarray(units, jnp.int32)
    d = jnp.minimum(jnp.asarray(damage_units, jnp.int32), u)
    after = u - d
    return SubstituteHit(after, d, after <= 0)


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


def false_swipe_damage(table, move, damage, target_hp, hits_sub, *, enduring=False):
    """False Swipe's onDamage as a cap applied BEFORE Focus Band's decision (reviewer M11a item 3).

    In the Damage event (sim/battle.ts:2155) handlers run by descending priority (sim/battle.ts:421, :429): Endure -10
    (data/moves.ts:4833), False Swipe -20 (data/moves.ts:5154-5156: `damage >= target.hp` -> `target.hp - 1`), Focus
    Band -40 (data/items.ts:2271-2277). So Focus Band receives the CAPPED value and its `damage >= target.hp` fails.
    Pass `damage` of this result to held_extra.focus_band_activates. When the cap returns 0 (a 1-HP target), runEvent
    stops at that falsy relay value (sim/battle.ts:929-937), so Focus Band's handler, and its randomChance(1, 10) roll,
    is not reached (`focus_band_reached` False). `damage` [B] is the step's damage entering the event (an integer >= 1);
    `hits_sub` lanes run no Damage event (data/mods/gen4/moves.ts:1309-1340) and are returned unchanged with
    focus_band_reached False. `enduring` [B] bool: the target's Endure (-10) runs first and gives hp - 1 itself, so False
    Swipe never changes an Endure lane (`capped` False there), and an Endure return of 0 also stops the event.
    """
    d = jnp.asarray(damage, jnp.int32)
    hp = jnp.asarray(target_hp, jnp.int32)
    on_mon = ~jnp.asarray(hits_sub, bool)
    d = jnp.where(jnp.asarray(enduring, bool) & on_mon & (d >= hp), jnp.maximum(0, hp - 1), d)
    capped = table.false_swipe[move] & on_mon & (d >= hp)
    out = jnp.where(capped, jnp.maximum(0, hp - 1), d)
    return FalseSwipeDamage(out, capped, on_mon & (out != 0))
