"""Gen 3 one-hit KO moves (Fissure, Guillotine, Horn Drill, Sheer Cold) and Sturdy's OHKO block.

Module only (Gen 3 batch M02-mod): pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch connects them in place of the ordinary accuracy, damage and TryHit results.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Members, all `ohko`, accuracy 30, basePower 0, target normal:
  Fissure data/moves.ts:5519-5534 (Ground), Guillotine data/moves.ts:8007-8022 (Normal), Horn Drill
  data/moves.ts:8985-9000 (Normal), Sheer Cold data/moves.ts:16202-16217 (Ice; `ohko: 'Ice'` there, but
  data/mods/gen6/moves.ts:109-112 sets `ohko: true`, which Gen 3 inherits, so no Ice-type immunity in Gen 3).
- Accuracy, data/mods/gen3/scripts.ts:368-388 (tryMoveHit): for an OHKO move against a target that is not
  semi-invulnerable, accuracy is reset to 30 (bypassing the accuracy/evasion stages computed at :348-367 and the
  ModifyAccuracy event at :379, so Hustle, Compound Eyes, Sand Veil and Bright Powder do not apply); if
  user.level >= target.level it becomes 30 + (user.level - target.level), else the move fails with
  `-immune|TARGET|[ohko]` and returns before the accuracy roll. The Accuracy event (:384; Lock-On's
  onSourceAccuracy, data/moves.ts:10424-10426) may still make it `true`. The roll is randomChance(accuracy, 100)
  (:386), i.e. random(100) < accuracy (sim/prng.ts:115-117), so an accuracy of 100 or more always hits.
- Sturdy, Gen 3 view = data/abilities.ts:4683-4700 with data/mods/gen4/abilities.ts:493-497 removing onDamage
  (no gen3 entry): only onTryHit, `if (move.ohko) { -immune|[from] ability: Sturdy; return null }`. TryHit runs
  after a passed accuracy roll (gen3/scripts.ts:390-397), so the roll happens first and Sturdy then blocks.
- Damage, sim/battle-actions.ts:1664 (getDamage, not overridden by the gen3 mod): `gen === 3 ? target.hp :
  target.maxhp`, after the type-immunity check at :1660-1662 and before any critical hit or damage roll. Through a
  Substitute the gen4 condition (data/mods/gen4/moves.ts:1309-1340) calls the same getDamage and caps at the
  Substitute's HP; Endure's cap at HP-1 applies as for any move. The step's existing capacity logic does both.

Not represented here (the engine has no state for them yet): the semi-invulnerable branch of :369 (Fly, Dig, Dive,
Bounce; batch M04) and Lock-On / Mind Reader's sure hit (batch M09a). `accuracy(..., sure_hit=...)` takes the
latter as an input so M09a can wire it; it defaults to False.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# data/moves.ts:5528, :8016, :8994 `ohko: true`; Sheer Cold data/mods/gen6/moves.ts:111 `ohko: true`.
OHKO_MOVES = ("fissure", "guillotine", "horndrill", "sheercold")
# data/mods/gen3/scripts.ts:370 `accuracy = 30` (a constant, not move.accuracy).
BASE_ACCURACY = 30
# data/abilities.ts:4684-4689 onTryHit (Gen 3 keeps only this handler: data/mods/gen4/abilities.ts:495).
STURDY = "sturdy"


class OhkoTable(NamedTuple):
    ohko: jax.Array    # [M] bool, move.ohko in the Gen 3 view
    sturdy: jax.Array  # [A] bool, Sturdy's OHKO TryHit block


class OhkoAccuracy(NamedTuple):
    hit: jax.Array         # [B] bool, the accuracy result (OHKO rows replaced, other rows = the ordinary result)
    level_fail: jax.Array  # [B] bool, OHKO move against a higher-level target: -immune|[ohko], no roll


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no `ohko` field): vocabulary moves and abilities only."""
    vocab = metadata["vocabulary"]
    return OhkoTable(
        jnp.asarray([name in OHKO_MOVES for name in vocab["moves"]], bool),
        jnp.asarray([name == STURDY for name in vocab["abilities"]], bool))


def accuracy_count(user_level, target_level):
    """[B] int32 OHKO accuracy 30 + (user - target) (data/mods/gen3/scripts.ts:370-372).

    Meaningful only where user_level >= target_level; values of 100 or more always hit a roll in [0, 100).
    """
    user = jnp.asarray(user_level, jnp.int32)
    target = jnp.asarray(target_level, jnp.int32)
    return BASE_ACCURACY + user - target


def accuracy(table, move, user_level, target_level, roll, *, ordinary_hit, sure_hit=False):
    """The accuracy step for every lane: OHKO rows by gen3/scripts.ts:368-388, other rows unchanged.

    `roll` is the existing accuracy draw (ChanceInputs.draws column 6, bound 100) and `ordinary_hit` the step's
    existing `m.accuracy_hit(...)` result. For an OHKO move the stages, Hustle, Compound Eyes and Sand Veil are not
    applied (they are inside `ordinary_hit`, which is ignored on those rows). A level failure is a miss whatever the
    roll or `sure_hit`, because it returns before the Accuracy event and the roll.
    """
    is_ohko = table.ohko[move]
    user = jnp.asarray(user_level, jnp.int32)
    target = jnp.asarray(target_level, jnp.int32)
    level_ok = user >= target
    rolled = jnp.asarray(roll, jnp.int32) < accuracy_count(user, target)
    ohko_hit = level_ok & (jnp.asarray(sure_hit, bool) | rolled)
    hit = jnp.where(is_ohko, ohko_hit, jnp.asarray(ordinary_hit, bool))
    return OhkoAccuracy(hit, is_ohko & ~level_ok)


def sturdy_blocks(table, move, target_ability):
    """[B] bool: the target's Sturdy returns null from TryHit for an OHKO move (data/abilities.ts:4684-4689).

    The caller ANDs this with the hit that passed accuracy and Protect (both run first) and removes it from `hit`,
    as it does for the absorption abilities' TryHit; it reads the target's current ability (a Traced Sturdy too).
    """
    return table.ohko[move] & table.sturdy[target_ability]


def damage(table, move, target_hp, ordinary_damage, *, immune):
    """[B] int32: an OHKO move's getDamage is the target's current HP (sim/battle-actions.ts:1664, Gen 3), 0 on a
    type immunity (:1660-1662); other rows keep `ordinary_damage`. No critical hit and no damage roll are applied.
    """
    hp = jnp.asarray(target_hp, jnp.int32)
    ohko_damage = jnp.where(jnp.asarray(immune, bool), 0, hp)
    return jnp.where(table.ohko[move], ohko_damage, jnp.asarray(ordinary_damage, jnp.int32))


def critical(table, move, ordinary_critical):
    """[B] bool: an OHKO move never rolls a critical hit (getDamage returns at battle-actions.ts:1664 before the
    crit check), so the step's crit flag is cleared on OHKO rows (it feeds public damage reveals)."""
    return jnp.asarray(ordinary_critical, bool) & ~table.ohko[move]
