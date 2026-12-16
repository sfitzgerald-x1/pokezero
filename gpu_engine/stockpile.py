"""Gen 3 Stockpile, Spit Up and Swallow (batch M09d-mod): table builder and pure functions, not yet wired.

State: one per-mon counter leaf, `stockpile_layers` [B,2,6] int32, default 0 (docs/gen3/g07_volatile_bits.md 1.2).
0 means no stockpile volatile; 1..3 is the volatile's `layers`. No volatile bit is allocated for it (g07 1.1).
Callers pass the active's slice of that leaf explicitly, so this module does not read BattleState.

Simulator (Pokemon Showdown at the pinned commit; Gen 3 view):
- Stockpile: data/moves.ts:17967-18019 (accuracy true, target self, volatileStatus 'stockpile', onTry fails at
  layers >= 3, :17976-17978), with the Gen 3 override data/mods/gen3/moves.ts:591-610 (pp 10; a condition with
  NO stat boosts: onStart layers = 1, onRestart fails at 3 else layers + 1, onEnd layers = 0; noCopy).
- Spit Up: data/moves.ts:17669-17691 (no mod override): basePowerCallback layers * 100 (:17673-17676); onTry fails
  without the volatile (:17682-17684); onAfterMove removes it (:17685-17687). Gen 3 makes it Physical, being Normal
  (data/mods/gen3/scripts.ts:4-15). onTry runs in tryMoveHit before Invulnerability and accuracy
  (data/mods/gen3/scripts.ts:302-304); AfterMove runs in runMove after useMove whatever its result
  (sim/battle-actions.ts:365-369), so a miss, a Protect block, a Ghost immunity or an onTry failure still removes it.
- Swallow: data/moves.ts:18580-18605, onTry overridden by data/mods/gen4/moves.ts:1353-1358 (fails without the
  volatile) and onHit by data/mods/gen7/moves.ts:941-951: heal modify(maxhp, [0.25, 0.5, 1][layers - 1]), then
  remove the volatile whether or not the heal succeeded.
- modify: sim/battle.ts:2365-2376, trunc((trunc(value * trunc(numerator * 4096)) + 2047) / 4096); heal:
  sim/battle.ts:2294-2309 (a zero amount, a fainted target or a full-HP target heals nothing).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

MAX_LAYERS = 3                     # data/mods/gen3/moves.ts:601 onRestart fails at layers >= 3
SPIT_UP_POWER_PER_LAYER = 100      # data/moves.ts:17675 layers * 100
# Swallow's healAmount [0.25, 0.5, 1] (data/mods/gen7/moves.ts:945) as modify's 4096ths: trunc(x * 4096).
SWALLOW_MODIFIER = (1024, 2048, 4096)


class StockpileTable(NamedTuple):
    stockpile: jax.Array  # [M] bool, Stockpile
    spit_up: jax.Array    # [M] bool, Spit Up
    swallow: jax.Array    # [M] bool, Swallow


def from_metadata(metadata):
    names = metadata["vocabulary"]["moves"]
    return StockpileTable(jnp.asarray([name == "stockpile" for name in names]),
        jnp.asarray([name == "spitup" for name in names]),
        jnp.asarray([name == "swallow" for name in names]))


def try_fails(table, move, layers):
    """The move's onTry failure from the user's current layers, read after PP and before accuracy.

    Stockpile fails at 3 layers (data/moves.ts:17976-17978; the Gen 3 onRestart, data/mods/gen3/moves.ts:601, agrees).
    Spit Up (data/moves.ts:17682-17684) and Swallow (data/mods/gen4/moves.ts:1355-1357) fail with no volatile.
    """
    layers = jnp.asarray(layers)
    return ((table.stockpile[move] & (layers >= MAX_LAYERS))
        | ((table.spit_up[move] | table.swallow[move]) & (layers <= 0)))


def spit_up_power(table, move, power, layers):
    """basePowerCallback (data/moves.ts:17673-17676): layers * 100 for Spit Up, before the BasePower event.

    Other moves keep `power`. A Spit Up with no layers fails at onTry (try_fails) and never reaches damage; its
    power is left as given.
    """
    layers = jnp.asarray(layers)
    return jnp.where(table.spit_up[move] & (layers > 0), layers * SPIT_UP_POWER_PER_LAYER, power)


def stockpile_gain(table, move, layers, *, eligible):
    """A successful Stockpile: addVolatile starts at 1 layer (onStart) or adds one (onRestart), at most 3.

    `eligible` is the move executing (past BeforeMove, PP and the earlier gates). No stat changes: the Gen 3
    condition (data/mods/gen3/moves.ts:594-609) replaces the boosting one of data/moves.ts:17980-18014.
    """
    layers = jnp.asarray(layers)
    gains = jnp.asarray(eligible) & table.stockpile[move] & (layers < MAX_LAYERS)
    return jnp.where(gains, layers + 1, layers)


def swallow_amount(max_hp, layers):
    """modify(maxhp, healAmount[layers - 1]) (data/mods/gen7/moves.ts:944-946, sim/battle.ts:2365-2376).

    `layers || 1` makes 0 read as 1 (:944). The rounding is half-down, not floor: 303 -> 76 at one layer.
    """
    layers = jnp.asarray(layers)
    index = jnp.clip(jnp.where(layers > 0, layers, 1), 1, MAX_LAYERS) - 1
    modifier = jnp.asarray(SWALLOW_MODIFIER, jnp.int32)[index]
    return (jnp.asarray(max_hp) * modifier + 2047) // 4096


class SwallowResult(NamedTuple):
    hp: jax.Array      # the user's HP after the heal
    layers: jax.Array  # the user's layers after removeVolatile
    healed: jax.Array  # bool, the heal restored HP (False is the "-fail ... heal" line)


def swallow(table, move, hp, max_hp, layers, *, eligible):
    """Swallow's onHit (data/mods/gen7/moves.ts:943-950) for a user that passed onTry (it has layers).

    battle.heal (sim/battle.ts:2294-2309): a zero amount, a fainted user or a full-HP user heals nothing (-fail);
    otherwise HP rises by the amount, capped at max HP (sim/pokemon.ts:1663-1675). The volatile is removed either way.
    """
    hp, max_hp, layers = jnp.asarray(hp), jnp.asarray(max_hp), jnp.asarray(layers)
    runs = jnp.asarray(eligible) & table.swallow[move] & (layers > 0)
    amount = swallow_amount(max_hp, layers)
    healed = runs & (amount > 0) & (hp > 0) & (hp < max_hp)
    return SwallowResult(jnp.where(healed, jnp.minimum(max_hp, hp + amount), hp),
        jnp.where(runs, 0, layers), healed)


def spit_up_after_move(table, move, layers, *, reached):
    """Spit Up's onAfterMove removeVolatile (data/moves.ts:17685-17687).

    `reached` is runMove reaching AfterMove (sim/battle-actions.ts:365-369): past BeforeMove and the PP deduction,
    whatever useMove returned (a miss, a Protect block, an immunity or the onTry failure included).
    """
    layers = jnp.asarray(layers)
    return jnp.where(jnp.asarray(reached) & table.spit_up[move], 0, layers)


def clear(layers, *, eligible):
    """clearVolatile at switch-out and at a faint ends stockpile (onEnd sets layers 0, data/mods/gen3/moves.ts:605-608).

    Baton Pass never copies it (noCopy, data/mods/gen3/moves.ts:595), so a recipient starts at 0.
    """
    layers = jnp.asarray(layers)
    return jnp.where(jnp.asarray(eligible), 0, layers)
