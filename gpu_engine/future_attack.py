"""Gen 3 delayed attacks (Future Sight, Doom Desire): the `futuremove` slot condition.

Module only (Gen 3 batch M07-mod): a pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch (W08) adds the state leaves and connects the functions to the move-use site and to a new order-11
residual. Design note: docs/gen3/g05_delayed_attack.md (state leaves, chance stream, call order).

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Future Sight, data/mods/gen4/moves.ts:553-588 (accuracy 90, basePower 80, pp 15; flags from
  data/mods/gen8/moves.ts:172-175; type Psychic and ignoreImmunity from data/moves.ts:6397-6431). Its onTry
  (:558-587) fails if the target's slot already holds `futuremove` (:559), else computes
  `getDamage(source, target, {basePower 80, category Special, willCrit false, type '???'}, true)` NOW (:560-568) and
  stores `duration 3`, the move, the source and `moveData {accuracy 90, damage, Special, type '???',
  flags {metronome, futuremove}}` (:569-584), then returns null (no hit this turn).
- Doom Desire, data/mods/gen3/moves.ts:218-250 (over data/mods/gen4/moves.ts:331-365 and data/moves.ts:3852-3884):
  the same with basePower 120 and category **Physical** (:224-225, :241) and stored accuracy 85 (:238); the move's own
  accuracy 85 and basePower 120 are data/mods/gen4/moves.ts:333-334, pp 5 is data/moves.ts:3858.
- Use time, data/mods/gen3/scripts.ts:287-304 (tryMoveHit): the `Try` event (onTry) runs at :302, BEFORE the
  Invulnerability event (:322), type immunity (:333), the accuracy roll (:386) and TryHit (Protect, Wonder Guard,
  :391). So a future move sets up whatever the target's accuracy/evasion, Protect, semi-invulnerability or type, and
  consumes no accuracy draw. useMoveInner keeps a futuremove even without a valid target (:262).
- Stored damage, sim/battle-actions.ts:1643-1780 (getDamage) with data/mods/gen3/scripts.ts:51-137 (modifyDamage):
  `willCrit: false` (no crit roll, :1696-1701); stat stages and Atk/SpA/Def/SpD events of the user and target at
  use time; burn halves the Physical Doom Desire (scripts.ts:59); ModifyDamagePhase1 (screens, :64); weather keys on
  the type, so nothing for '???' (:76); `???` gets no STAB (:97); runEffectiveness of '???' is neutral; then the
  damage roll (:130; sim/battle.ts:2424-2427). `mechanics.gen3_damage(typeless=True)` is exactly this chain.
- The slot condition, data/conditions.ts:379-427 with data/mods/gen4/conditions.ts:134-137 (onResidualOrder 11):
  the Residual fieldEvent decrements `duration` and, at 0, calls the end handler instead of onResidual
  (sim/battle.ts:530-537); a slot condition is still visited when its holder has fainted (:527-528). So a use in
  turn T hits at the end of turn T+2 (3 -> 2 -> 1 -> 0). onEnd (conditions.ts:400-426): no hit if the slot's Pokemon
  has fainted (:404-407; the condition is gone either way); else `trySpreadMoveHit([target], source, hitMove, true)`
  (:417-419), then checkWin (:425).
- Hit time, sim/battle-actions.ts:616-686 (trySpreadMoveHit; Gen <= 6 order at :645-648): Invulnerability (:622;
  a semi-invulnerable target is missed), type immunity (none for '???'), TryHit (Protect needs flags.protect,
  sim/battle.ts:1324-1328, and hitMove has none; Gen 3 Wonder Guard ignores '???',
  data/mods/gen4/abilities.ts:593), then accuracy, data/mods/gen4/scripts.ts:122-178: the stored accuracy (90 / 85)
  with the SOURCE's current accuracy stage and the TARGET's evasion stage (:142-161), then ModifyAccuracy (:162):
  the source's Compound Eyes (data/mods/gen4/abilities.ts:66-74; Gen 3 abilities stay live off the field,
  sim/pokemon.ts:879-880) and the target's Sand Veil in sandstorm (data/mods/gen4/abilities.ts:395-405). Gen 3
  Hustle keys on the move's TYPE, and '???' is not in its list (data/mods/gen3/abilities.ts:89-97), so Hustle never
  lowers a future hit. Then the fixed damage: a Substitute absorbs it (data/mods/gen4/moves.ts:1309-1340, no
  bypasssub flag), Endure does not cap it (data/mods/gen4/moves.ts:434-435), and it is capped at the HP.

- Hit-time accuracy is the inherited data/mods/gen4/scripts.ts:122-178 hitStepAccuracy (reached from
  data/conditions.ts:417-419 trySpreadMoveHit), not Gen 3's tryMoveHit: stages (:142-161, the target's evasion read
  through ModifyBoost, so the foresight volatile's onModifyBoost, data/moves.ts:6120-6124, turns a positive evasion
  stage into 0), then ModifyAccuracy (:162), which also runs the TARGET's Bright Powder (data/mods/gen4/items.ts:24-31,
  x0.9) and Lax Incense (data/mods/gen3/items.ts:164-170, x0.95). That is exactly held_extra.accuracy_hit's law, so
  `hit` routes through it. Invulnerability (sim/battle-actions.ts:622, gen4/scripts.ts:112-121) runs first; Lock-On's
  onSourceInvulnerability (data/moves.ts:10420-10423) can turn it off, so `hit` takes the RESULT after that bypass.
- Focus Band (data/items.ts:2271-2277, onDamagePriority -40) rolls `randomChance(1, 10)` in the Damage event of any
  Move damage on the Pokemon, which includes this hit (effect is the hitMove). Endure skips futuremove damage
  (data/mods/gen4/moves.ts:434-435). So the HP write belongs to the caller: `impact` returns the damage the Damage
  event receives and the mask of lanes where it is the Pokemon (not a Substitute) that takes it.

WIRE CONTRACT (binding on the wire batch; stated as the reviewer gave it in the module review verdict, M07; nothing below
is implemented by this module):
1. Accuracy: pass the item-aware inputs (`held_table` = held_extra.from_metadata(...), `target_item` = the slot
   occupant's item), the occupant's foresight volatile as `target_foresight`, and `invulnerable` = the occupant's
   semi-invulnerability AFTER the stored source's Lock-On bypass (not simply the charging bit). Impact uses the
   inherited gen4/scripts.ts:112-177 path reached via data/conditions.ts:400-419, not the ordinary Gen 3 direct-hit
   path.
2. HP: `impact` is not the final HP writer. Apply the target's Focus Band with its independent delayed roll
   (held_extra.focus_band_delayed_roll, held_extra.focus_band_activates with enduring=False) before the HP loss, then
   write the HP (held_extra.capacity). Do NOT apply Endure (data/mods/gen4/moves.ts:433-438), Protect, type immunity,
   Wonder Guard (data/mods/gen4/abilities.ts:593) or normal typed contact effects. Run damage-triggered updates and
   victory checks before the next residual event.
3. Preserve `future_source` as a party identity, and save the delayed accuracy and residual-tie draws through
   suspended turns. A use-time launch failure (occupied slot) must not replace the existing attack or consume its
   damage draw. Do not recalculate damage against the replacement occupant.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import held_extra
from . import mechanics as m


# data/mods/gen4/moves.ts:553 futuresight; data/mods/gen3/moves.ts:218 doomdesire.
FUTURE_MOVES = ("futuresight", "doomdesire")
# Stored getDamage basePower: data/mods/gen4/moves.ts:562 (80); data/mods/gen3/moves.ts:224 (120).
BASE_POWER = {"futuresight": 80, "doomdesire": 120}
# Stored getDamage category: data/mods/gen4/moves.ts:563 "Special"; data/mods/gen3/moves.ts:225 "Physical".
PHYSICAL = frozenset({"doomdesire"})
# Stored moveData accuracy rolled at hit time: data/mods/gen4/moves.ts:576 (90); data/mods/gen3/moves.ts:238 (85).
HIT_ACCURACY = {"futuresight": 90, "doomdesire": 85}
# Object.assign duration: data/mods/gen4/moves.ts:570; data/mods/gen3/moves.ts:232.
DURATION = 3
# data/mods/gen4/conditions.ts:136 onResidualOrder (the base 3 at data/conditions.ts:395 is overridden for Gen 3).
RESIDUAL_ORDER = 11
# No source recorded (matches the -1 convention of trap_source / partial_trap_source / attract_source).
NO_SOURCE = -1


class FutureTable(NamedTuple):
    future: jax.Array    # [M] bool, the move sets the `futuremove` slot condition
    power: jax.Array     # [M] int32, stored-damage basePower (0 on other rows)
    physical: jax.Array  # [M] bool, stored-damage category Physical (Doom Desire in Gen 3)
    accuracy: jax.Array  # [M] int32, stored moveData accuracy rolled at the hit (0 on other rows)


class FutureSlot(NamedTuple):
    """The target side's slot leaves after a use, plus the use outcome."""
    counter: jax.Array  # [B] int32
    move: jax.Array     # [B] int32
    damage: jax.Array   # [B] int32
    source: jax.Array   # [B] int32
    started: jax.Array  # [B] bool, the condition was set (-start|SOURCE|Future Sight / Doom Desire)
    failed: jax.Array   # [B] bool, the slot already held one: onTry returned false (data/mods/gen4/moves.ts:559)


class FutureTick(NamedTuple):
    counter: jax.Array  # [B] int32, after this residual's decrement
    due: jax.Array      # [B] bool, the duration reached 0 now: the end handler runs


class FutureHit(NamedTuple):
    lands: jax.Array   # [B] bool, the stored damage is dealt
    missed: jax.Array  # [B] bool, due, target alive, but semi-invulnerable or the accuracy roll failed (-miss)
    wasted: jax.Array  # [B] bool, due but the slot's Pokemon has fainted: no -end, no hit (conditions.ts:404-407)


class FutureImpact(NamedTuple):
    """A landed hit, split at the Damage event. Nothing here writes the Pokemon's HP."""
    substitute_hp: jax.Array  # [B] int32, target Substitute HP after the hit (no Damage event on a Substitute)
    sub_dealt: jax.Array      # [B] int32, HP the Substitute lost
    hits_sub: jax.Array       # [B] bool, the Substitute took it
    mon_damage: jax.Array     # [B] int32, the damage the Damage event receives on the Pokemon (before any HP cap)
    hits_mon: jax.Array       # [B] bool, the Pokemon takes it: run Focus Band, then the HP write, on these lanes


class FutureDamage(NamedTuple):
    hp: jax.Array             # [B] int32, target HP after the hit
    substitute_hp: jax.Array  # [B] int32, target Substitute HP after the hit
    dealt: jax.Array          # [B] int32, damage taken by the Substitute or the HP
    hits_sub: jax.Array       # [B] bool, the Substitute took it


class FutureResidual(NamedTuple):
    counter: jax.Array
    move: jax.Array
    damage: jax.Array
    source: jax.Array
    substitute_hp: jax.Array
    sub_dealt: jax.Array
    mon_damage: jax.Array
    hits_mon: jax.Array
    due: jax.Array
    lands: jax.Array
    missed: jax.Array
    wasted: jax.Array
    hits_sub: jax.Array


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no futuremove field): vocabulary moves only."""
    names = metadata["vocabulary"]["moves"]
    return FutureTable(
        jnp.asarray([name in FUTURE_MOVES for name in names], bool),
        jnp.asarray([BASE_POWER.get(name, 0) for name in names], jnp.int32),
        jnp.asarray([name in PHYSICAL for name in names], bool),
        jnp.asarray([HIT_ACCURACY.get(name, 0) for name in names], jnp.int32))


def use_damage(table, move, *, level, attacker_stats, defender_stats, attacker_boosts, defender_boosts,
               burned=False, guts=False, hustle=False, attack_num=1, attack_den=1, defense_num=1, defense_den=1,
               screen=False, roll=100):
    """[B] int32: the damage stored at use (data/mods/gen4/moves.ts:560-568, data/mods/gen3/moves.ts:222-230).

    `attacker_stats` / `defender_stats` are [B,6] (HP, Atk, Def, SpA, SpD, Spe) and the boosts [B,7] (Atk, Def, SpA,
    SpD, Spe, Acc, Eva) of the user and the CURRENT target, at use time. The category is the stored one (Doom Desire
    Physical, Future Sight Special), which picks Atk/Def or SpA/SpD as transition.py does for an ordinary hit. No
    crit (willCrit false), no STAB and neutral effectiveness ('???'), no weather (it keys on the type). The caller
    resolves `attack_num/den` and `defense_num/den` with the stored category and move type 0 ('???'), so no type item
    (Metal Coat, Twisted Spoon) applies, while Choice Band, Huge Power, Guts, Marvel Scale and the species items do.
    `hustle` is Hustle's Atk factor (data/abilities.ts:1911-1914, unconditional on the stat; gen3_damage gates it on
    Physical). `roll` is 85..100 (the user's ordinary damage-roll column, 85 + draws[s][5]). 0 on other rows.
    """
    physical = table.physical[move]
    a = jnp.asarray(attacker_stats, jnp.int32)
    d = jnp.asarray(defender_stats, jnp.int32)
    ab = jnp.asarray(attacker_boosts, jnp.int32)
    db = jnp.asarray(defender_boosts, jnp.int32)
    shape = jnp.shape(physical)
    no = jnp.zeros(shape, bool)
    return m.gen3_damage(
        level=jnp.asarray(level, jnp.int32), power=table.power[move],
        attack=jnp.where(physical, a[..., 1], a[..., 3]),
        defense=jnp.where(physical, d[..., 2], d[..., 4]),
        attack_stage=jnp.where(physical, ab[..., 0], ab[..., 2]),
        defense_stage=jnp.where(physical, db[..., 1], db[..., 3]),
        physical=physical, critical=no, stab=no, typeless=jnp.ones(shape, bool),
        burned=jnp.broadcast_to(jnp.asarray(burned, bool), shape),
        guts=jnp.broadcast_to(jnp.asarray(guts, bool), shape),
        hustle=jnp.broadcast_to(jnp.asarray(hustle, bool), shape),
        attack_num=attack_num, attack_den=attack_den, defense_num=defense_num, defense_den=defense_den,
        weather_num=1, weather_den=1, phase1_num=1, phase1_den=1,
        screen=jnp.broadcast_to(jnp.asarray(screen, bool), shape),
        effectiveness_num=1, effectiveness_den=1, immune=no, roll=roll)


def start(table, move, damage, source, *, counter, stored_move, stored_damage, stored_source, acts):
    """The use: set the target side's slot leaves, or fail if the slot already holds one.

    `counter`, `stored_*` are the TARGET side's current leaves [B]; `damage` is `use_damage(...)`, `source` the user's
    party index. `acts` is the step's "this move executes" lane (after sleep, paralysis, confusion and the other
    BeforeMove gates). There is no accuracy roll, Protect or immunity check at use (gen3/scripts.ts:302 runs onTry
    before all of them). A failed use leaves the existing condition untouched (onRestart returns false,
    data/conditions.ts:389-394; sim/side.ts:476-478).
    """
    is_future = jnp.asarray(acts, bool) & table.future[move]
    counter = jnp.asarray(counter, jnp.int32)
    free = counter == 0
    started = is_future & free
    return FutureSlot(
        jnp.where(started, DURATION, counter),
        jnp.where(started, jnp.asarray(move, jnp.int32), jnp.asarray(stored_move, jnp.int32)),
        jnp.where(started, jnp.asarray(damage, jnp.int32), jnp.asarray(stored_damage, jnp.int32)),
        jnp.where(started, jnp.asarray(source, jnp.int32), jnp.asarray(stored_source, jnp.int32)),
        started, is_future & ~free)


def tick(counter, *, eligible):
    """The order-11 Residual visit: duration - 1; `due` where it reaches 0 (sim/battle.ts:530-537).

    Independent of the slot occupant's HP: a fainted holder's slot condition is still visited (sim/battle.ts:527-528).
    `eligible` is "the Residual event reached order 11 in this battle" (not ended earlier this residual).
    """
    c = jnp.asarray(counter, jnp.int32)
    ticking = jnp.asarray(eligible, bool) & (c > 0)
    return FutureTick(jnp.where(ticking, c - 1, c), ticking & (c == 1))


def foresight_evasion_stage(stage, target_foresight):
    """[B] int32 evasion stage as ModifyBoost hands it to hitStepAccuracy (data/mods/gen4/scripts.ts:153): the foresight
    volatile's onModifyBoost (data/moves.ts:6120-6124) turns a positive stage into 0; zero and negative stages stay.
    The same law as markers.evasion_stage, taking the volatile as a bool."""
    s = jnp.asarray(stage, jnp.int32)
    return jnp.where(jnp.asarray(target_foresight, bool) & (s > 0), 0, s)


def hit(table, stored_move, roll, *, due, target_hp, invulnerable, target_foresight, held_table, target_item,
        source_accuracy_stage=0, target_evasion_stage=0, compound_eyes=False, sand_veil=False, sure_hit=False):
    """The end handler's hit test (data/conditions.ts:400-419 -> sim/battle-actions.ts:616-686, with the inherited
    data/mods/gen4/scripts.ts:112-178 invulnerability and accuracy steps).

    `roll` is the hit-time accuracy draw in [0,100) for the target side (the `delayed_accuracy` stream).
    Required inputs (the wire must supply each; there is no silent default):
    - `invulnerable` [B] bool: the occupant's semi-invulnerability RESULT after the stored source's Lock-On bypass
      (data/moves.ts:10420-10423); Invulnerability runs before accuracy and a True lane is missed even at roll 0.
    - `target_foresight` [B] bool: the occupant has the foresight volatile; a positive evasion stage then counts as 0.
    - `held_table` (held_extra.from_metadata) and `target_item` [B] item ids: the occupant's Bright Powder (x0.9) or
      Lax Incense (x0.95) in ModifyAccuracy, through held_extra.accuracy_hit (equal to mechanics.accuracy_hit on rows
      holding neither).
    `source_accuracy_stage` is the stored source's CURRENT accuracy stage (0 once it has left the field: clearVolatile
    resets boosts) and `target_evasion_stage` the slot occupant's stored evasion stage. `compound_eyes` is the source's
    ability, `sand_veil` the occupant's Sand Veil under an effective sandstorm. Hustle is never applied (Gen 3 keys it
    on the type and '???' is not listed, data/mods/gen3/abilities.ts:91-95). `sure_hit` skips the roll (the Accuracy
    event returning true: Lock-On's onSourceAccuracy, data/moves.ts:10424-10426).
    """
    due = jnp.asarray(due, bool)
    alive = jnp.asarray(target_hp, jnp.int32) > 0
    shape = jnp.shape(due)
    evasion = foresight_evasion_stage(jnp.broadcast_to(jnp.asarray(target_evasion_stage, jnp.int32), shape),
                                      jnp.broadcast_to(jnp.asarray(target_foresight, bool), shape))
    accuracy_ok = held_extra.accuracy_hit(
        held_table, jnp.broadcast_to(jnp.asarray(target_item, jnp.int32), shape),
        table.accuracy[stored_move], source_accuracy_stage, evasion, roll,
        always_hit=jnp.broadcast_to(jnp.asarray(sure_hit, bool), shape),
        hustle=jnp.zeros(shape, bool),
        compound_eyes=jnp.broadcast_to(jnp.asarray(compound_eyes, bool), shape),
        sand_veil=jnp.broadcast_to(jnp.asarray(sand_veil, bool), shape))
    reached = due & alive & ~jnp.asarray(invulnerable, bool)
    lands = reached & accuracy_ok
    return FutureHit(lands, due & alive & ~lands, due & ~alive)


def impact(stored_damage, *, lands, target_substitute_hp):
    """The landed fixed damage, split at the Damage event; NOT an HP writer.

    A Substitute up takes it in the gen4 condition's onTryPrimaryHit (data/mods/gen4/moves.ts:1309-1340: capped at its
    HP, no Damage event, so no Focus Band); this function applies that. Otherwise `mon_damage` is the stored damage as
    the Damage event receives it (already an integer >= 1 from getDamage) on the `hits_mon` lanes, and the caller runs
    Focus Band's independent delayed roll (held_extra.focus_band_activates(..., damage=mon_damage,
    enduring=False, eligible=hits_mon)) and then the HP write (held_extra.capacity(hp, focus_band=...)). Endure does not
    apply (data/mods/gen4/moves.ts:435 `!effect.flags['futuremove']`).
    """
    lands = jnp.asarray(lands, bool)
    sub = jnp.asarray(target_substitute_hp, jnp.int32)
    damage = jnp.asarray(stored_damage, jnp.int32)
    hits_sub = lands & (sub > 0)
    hits_mon = lands & (sub <= 0)
    sub_dealt = jnp.where(hits_sub, jnp.minimum(sub, damage), 0)
    return FutureImpact(sub - sub_dealt, sub_dealt, hits_sub, jnp.where(hits_mon, damage, 0), hits_mon)


def apply_damage_no_item(stored_damage, *, lands, target_hp, target_substitute_hp):
    """No-item convenience for tests and item-free comparisons ONLY: `impact` followed by the HP write with no Focus
    Band, i.e. the Pokemon loses min(hp, damage). The wire batch must use `impact` plus the Focus Band step instead."""
    i = impact(stored_damage, lands=lands, target_substitute_hp=target_substitute_hp)
    hp = jnp.asarray(target_hp, jnp.int32)
    mon_dealt = jnp.minimum(hp, i.mon_damage)
    return FutureDamage(hp - mon_dealt, i.substitute_hp, i.sub_dealt + mon_dealt, i.hits_sub)


def residual(table, roll, *, counter, stored_move, stored_damage, stored_source, target_hp, target_substitute_hp,
             eligible, invulnerable, target_foresight, held_table, target_item, source_accuracy_stage=0,
             target_evasion_stage=0, compound_eyes=False, sand_veil=False, sure_hit=False):
    """One side's order-11 visit: tick, then on `due` the hit test, the Substitute part of the damage and the removal
    of the condition. The Pokemon's HP is NOT written: `mon_damage` / `hits_mon` go to the caller's Focus Band step and
    HP write (see `impact`).

    The leaves are cleared whenever the condition ends, hit, miss or fainted slot alike (the slot condition is removed
    before onEnd runs, data/conditions.ts:398, sim/battle.ts:532-534). The caller runs the two sides in residual order
    (by the slot occupants' Speed, a tie from `residual_ties`), and stops after a hit that ends the battle (checkWin,
    data/conditions.ts:425).
    """
    t = tick(counter, eligible=eligible)
    h = hit(table, stored_move, roll, due=t.due, target_hp=target_hp, invulnerable=invulnerable,
            target_foresight=target_foresight, held_table=held_table, target_item=target_item,
            source_accuracy_stage=source_accuracy_stage, target_evasion_stage=target_evasion_stage,
            compound_eyes=compound_eyes, sand_veil=sand_veil, sure_hit=sure_hit)
    i = impact(stored_damage, lands=h.lands, target_substitute_hp=target_substitute_hp)
    return FutureResidual(
        t.counter,
        jnp.where(t.due, 0, jnp.asarray(stored_move, jnp.int32)),
        jnp.where(t.due, 0, jnp.asarray(stored_damage, jnp.int32)),
        jnp.where(t.due, NO_SOURCE, jnp.asarray(stored_source, jnp.int32)),
        i.substitute_hp, i.sub_dealt, i.mon_damage, i.hits_mon, t.due, h.lands, h.missed, h.wasted, i.hits_sub)
