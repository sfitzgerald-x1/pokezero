"""Gen 3 side conditions (Reflect, Light Screen, Mist, Safeguard) and Brick Break's screen removal.

Module only (Gen 3 batch M05-mod): a pure table builder and lane functions over explicit per-side counter arrays.
Nothing here is called by the step yet; the wire batch (W04) appends the four [B,2] counter leaves to BattleState and
calls these functions at the set site, every damage computation, the status / confusion / Yawn / stage-drop gates,
Brick Break's hit and the side residual. Design note: docs/gen3/g04_side_conditions.md.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/; sim/dex.ts:732-747 merges
an `inherit: true` entry's `condition` field by field over the parent's):
- Reflect: data/moves.ts:14847-14887 (Status, accuracy true, pp 20, target allySide, sideCondition 'reflect',
  condition duration 5 at :14858); data/mods/gen5/moves.ts:703 replaces onAnyModifyDamage, then
  data/mods/gen4/moves.ts:1126-1143 deletes it (`onAnyModifyDamage: undefined`) and adds onAnyModifyDamagePhase1
  (:1131-1139): when target !== source, the target is on the screen's side (sim/side.ts:411-413), the Gen 3 category
  is Physical, and the hit is not a crit, ×0.5 in singles (:1136). onSideResidualOrder 1, no subOrder (:1140-1141).
  The durationCallback's Light Clay (data/moves.ts:14859-14864) is a Gen 4 item (data/items.ts:3464-3472): always 5.
- Light Screen: data/moves.ts:10322-10361 (pp 30, duration 5 at :10333), data/mods/gen4/moves.ts:745-762: the same for
  Special (:750-758). onSideResidualOrder 2 (:759).
- Mist: data/moves.ts:12081-12122 (pp 30, duration 5 at :12092). onTryBoost (:12093-12108): when there is a source
  and target !== source, every negative entry of the requested boost is deleted; `-activate|move: Mist` prints only
  when the effect has no `secondaries` (:12104). data/mods/gen4/moves.ts:934-941: onSideResidualOrder 3.
- Safeguard: data/moves.ts:15579-15634 (pp 25, duration 5 at :15590; Persistent at :15591-15597 is a CAP ability,
  data/abilities.ts:5710-5717, absent from Gen 3). onSetStatus (:15598-15609): no block without an effect and a
  source, nor for the Yawn condition's sleep (:15600); otherwise blocks when target !== source, printing
  `-activate|move: Safeguard` only for Synchronize or a move without secondaries (:15604). onTryAddVolatile
  (:15610-15617): blocks `confusion` and `yawn` when target !== source (message only for a move without
  secondaries). data/mods/gen4/moves.ts:1174-1181: onSideResidualOrder 4.
- Brick Break: data/mods/gen3/moves.ts:107-115 replaces the base onTryHit (data/moves.ts:1825-1843, BP 75, Fighting,
  accuracy 100, pp 15): removes 'reflect' and 'lightscreen' from source.side.foe. The move's OWN onTryHit is a
  singleEvent in spreadMoveHit (sim/battle-actions.ts:1105, reached through moveHit :1430-1437), which Gen 3's
  tryMoveHit calls only after the accuracy roll, runEvent('TryHit') (Protect, Wonder Guard, ...) and the natural
  immunity return (data/mods/gen3/scripts.ts:386-401, :478). So a miss, Protect, Wonder Guard or a Ghost target
  leaves the screens up, and the removal comes before the Substitute check (battle-actions.ts:1115-1120) and before
  damage, so Brick Break's own hit is never halved.
- Re-using an active condition fails: none of the four defines onSideRestart (sim/side.ts:424-425 returns false).
- Duration: set to 5 (sim/side.ts:428-438), and each Residual decrements it, removing the condition (onSideEnd,
  `-sideend`) when it reaches 0 (sim/battle.ts:530-537, side handlers found through the duration key at
  sim/battle.ts:1240-1255). So the condition covers the setting turn and the next four turns. It is a side
  condition: switching and fainting do not clear it.
- Screens act in Gen 3's ModifyDamagePhase1 after burn and before weather (data/mods/gen3/scripts.ts:58-76), which is
  the existing `screen` argument of `mechanics.gen3_damage` (composed with Flash Fire's phase-1 factor, skipped on a
  crit). A confusion self-hit has target === source and is not halved.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# condition.duration, data/moves.ts:14858 (Reflect), :10333 (Light Screen), :12092 (Mist), :15590 (Safeguard).
DURATION = 5
# Condition codes; the order equals onSideResidualOrder (data/mods/gen4/moves.ts:1140, :759, :938, :1178).
NONE, REFLECT, LIGHT_SCREEN, MIST, SAFEGUARD = range(5)
# Moves whose sideCondition sets one of the four (data/moves.ts:14856, :10331, :12090, :15588).
SET_MOVES = {"reflect": REFLECT, "lightscreen": LIGHT_SCREEN, "mist": MIST, "safeguard": SAFEGUARD}
# data/mods/gen3/moves.ts:107-115.
BRICK_BREAK = "brickbreak"
# Side residual orders 1..4 (gen4 mod lines above); used by the wire batch to place the tick before Wish (order 7).
RESIDUAL_ORDER = {REFLECT: 1, LIGHT_SCREEN: 2, MIST: 3, SAFEGUARD: 4}

# The effect that causes a status, volatile or boost, as the Safeguard / Mist handlers distinguish it.
EFFECT_MOVE = 0            # a move without `secondaries` (Thunder Wave, Growl, Swagger, Yawn, Memento): message
EFFECT_MOVE_SECONDARY = 1  # a move with `secondaries` (Thunderbolt, Acid, Dynamic Punch): silent
EFFECT_SYNCHRONIZE = 2     # Synchronize's status (Safeguard prints for it, data/moves.ts:15604)
EFFECT_ABILITY = 3         # any other ability (Static, Poison Point, Effect Spore, Intimidate)
EFFECT_YAWN = 4            # the Yawn condition's sleep (data/moves.ts:15600: never blocked)


class SideConditionTable(NamedTuple):
    sets: jax.Array         # [M] int32, the condition code the move's sideCondition starts (NONE otherwise)
    brick_break: jax.Array  # [M] bool, the move's onTryHit removes the foe's Reflect and Light Screen


class SideCounters(NamedTuple):
    """Turns left per side ([B,2] int32 each; 0 = absent). The wire batch builds this from the BattleState leaves."""
    reflect: jax.Array
    light_screen: jax.Array
    mist: jax.Array
    safeguard: jax.Array


class SetResult(NamedTuple):
    counters: SideCounters
    started: jax.Array  # [B] bool, the condition started (-sidestart)
    failed: jax.Array   # [B] bool, it was already active: addSideCondition returned false (-fail)


class BreakResult(NamedTuple):
    counters: SideCounters
    removed_reflect: jax.Array       # [B] bool, -sideend|FOE|Reflect
    removed_light_screen: jax.Array  # [B] bool, -sideend|FOE|move: Light Screen


class Gate(NamedTuple):
    blocked: jax.Array    # [B] bool
    announced: jax.Array  # [B] bool, -activate|TARGET|move: Safeguard


class MistResult(NamedTuple):
    boosts: jax.Array     # [B,K] int32, the requested boost with blocked negative entries set to 0
    activated: jax.Array  # [B] bool, Mist deleted at least one entry
    announced: jax.Array  # [B] bool, -activate|TARGET|move: Mist


class Tick(NamedTuple):
    counters: SideCounters
    ended: SideCounters  # [B,2] bool each: the condition reached 0 this residual (-sideend)


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no sideCondition field): vocabulary moves only."""
    moves = metadata["vocabulary"]["moves"]
    return SideConditionTable(
        jnp.asarray([SET_MOVES.get(name, NONE) for name in moves], jnp.int32),
        jnp.asarray([name == BRICK_BREAK for name in moves], bool))


def empty_counters(batch_size):
    """All four counters zero, shaped like the BattleState leaves the wire batch appends."""
    zero = lambda: jnp.zeros((batch_size, 2), jnp.int32)
    return SideCounters(zero(), zero(), zero(), zero())


def _rows(counter):
    return jnp.arange(counter.shape[0])


def _get(counter, side):
    """[B] value on `side` (a Python int or a [B] int array)."""
    return counter[_rows(counter), side]


def set_condition(table, counters, move, side, *, eligible):
    """The user's move starts its side condition on its own side `side` (target allySide).

    `eligible` [B] bool: the move executes and reaches its effect (the step's `acts` for its own move). A row whose
    counter is already nonzero fails and keeps its counter (sim/side.ts:424-425); otherwise the counter becomes 5.
    """
    kind = table.sets[move]
    eligible = jnp.asarray(eligible, bool) & (kind != NONE)
    started = jnp.zeros_like(eligible)
    failed = jnp.zeros_like(eligible)
    out = []
    for code, counter in zip((REFLECT, LIGHT_SCREEN, MIST, SAFEGUARD), counters):
        current = _get(counter, side)
        mine = eligible & (kind == code)
        start = mine & (current == 0)
        started |= start
        failed |= mine & (current > 0)
        out.append(counter.at[_rows(counter), side].set(jnp.where(start, DURATION, current)))
    return SetResult(SideCounters(*out), started, failed)


def screen_flag(counters, defender_side, physical, *, self_hit=False):
    """[B] bool for `gen3_damage(screen=...)`: Reflect for a Physical hit, Light Screen for a Special one, on the
    defender's side. `physical` is the Gen 3 type-based category the step already resolves (Hidden Power by its
    type). A confusion self-hit (target === source) passes `self_hit=True` and is never halved. Crits are handled
    inside gen3_damage (it ignores `screen` on a crit)."""
    phys = jnp.asarray(physical, bool)
    up = jnp.where(phys, _get(counters.reflect, defender_side) > 0, _get(counters.light_screen, defender_side) > 0)
    return up & ~jnp.asarray(self_hit, bool)


def damage_screen(table, counters, move, defender_side, physical, *, self_hit=False):
    """screen_flag with Brick Break's rows cleared.

    The step computes damage before it resolves accuracy and Protect. Brick Break deals damage only on a hit that
    passed accuracy, every TryHit and the immunity check, and on exactly those hits its onTryHit has already removed
    the foe's screens; so its damage is computed without a screen.
    """
    return screen_flag(counters, defender_side, physical, self_hit=self_hit) & ~table.brick_break[move]


def brick_break(table, counters, move, foe_side, *, eligible):
    """Brick Break's onTryHit: zero the foe side's Reflect and Light Screen (Mist and Safeguard stay).

    `eligible` [B] bool: the move passed accuracy, Protect and every target TryHit and is not naturally immune
    (in the step: acts & hit & ~immune, `immune` already including Wonder Guard). A Substitute does not stop it.
    """
    do = jnp.asarray(eligible, bool) & table.brick_break[move]
    reflect = _get(counters.reflect, foe_side)
    screen = _get(counters.light_screen, foe_side)
    rows = _rows(counters.reflect)
    new = counters._replace(
        reflect=counters.reflect.at[rows, foe_side].set(jnp.where(do, 0, reflect)),
        light_screen=counters.light_screen.at[rows, foe_side].set(jnp.where(do, 0, screen)))
    return BreakResult(new, do & (reflect > 0), do & (screen > 0))


def status_gate(counters, target_side, *, other_mon, effect_kind):
    """Safeguard's onSetStatus for a major status about to be set on a mon of `target_side`.

    `other_mon` [B] bool: the status has an effect and a source Pokemon that is not the target (a foe's move, a
    secondary, the defender's contact ability on the attacker, Synchronize); False for Rest and other self-caused
    statuses. `effect_kind`: one of the EFFECT_* codes. The Yawn condition's sleep is never blocked.
    """
    kind = jnp.asarray(effect_kind, jnp.int32)
    blocked = (_get(counters.safeguard, target_side) > 0) & jnp.asarray(other_mon, bool) & (kind != EFFECT_YAWN)
    return Gate(blocked, blocked & ((kind == EFFECT_MOVE) | (kind == EFFECT_SYNCHRONIZE)))


def volatile_gate(counters, target_side, *, other_mon, effect_kind):
    """Safeguard's onTryAddVolatile; the caller uses it for `confusion` and `yawn` only (no other volatile is
    blocked). `other_mon` as in status_gate (False for a lock-move's own fatigue confusion)."""
    kind = jnp.asarray(effect_kind, jnp.int32)
    blocked = (_get(counters.safeguard, target_side) > 0) & jnp.asarray(other_mon, bool)
    return Gate(blocked, blocked & (kind == EFFECT_MOVE))


def mist_gate(counters, target_side, boosts, *, other_mon, effect_kind):
    """Mist's onTryBoost on the REQUESTED boost [B,K] (the deltas, before they are added to the stages).

    Where Mist is up on the target's side and `other_mon` (a source that is not the target: a foe's move or
    secondary, Intimidate, Memento) holds, every negative entry becomes 0; positive entries pass (Swagger's +2 Atk).
    Self-inflicted drops (Overheat, Superpower, non-Ghost Curse) have other_mon False.
    """
    b = jnp.asarray(boosts, jnp.int32)
    up = (_get(counters.mist, target_side) > 0) & jnp.asarray(other_mon, bool)
    drop = up[:, None] & (b < 0)
    activated = jnp.any(drop, axis=-1)
    kind = jnp.asarray(effect_kind, jnp.int32)
    return MistResult(jnp.where(drop, 0, b), activated, activated & (kind != EFFECT_MOVE_SECONDARY))


def residual_tick(counters, *, eligible):
    """The side residual (orders 1-4, both sides): each nonzero counter loses 1; a counter reaching 0 ends.

    `eligible` [B] bool: the battle runs its end-of-turn residual. Side handlers have no fainted holder, so an empty
    or fainted active does not stop the tick (sim/battle.ts:527-537)."""
    e = jnp.asarray(eligible, bool)[:, None]
    out, ended = [], []
    for counter in counters:
        live = e & (counter > 0)
        new = jnp.where(live, counter - 1, counter)
        out.append(new)
        ended.append(live & (new == 0))
    return Tick(SideCounters(*out), SideCounters(*ended))
