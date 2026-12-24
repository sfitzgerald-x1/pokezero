"""Vectorized Gen 3 arithmetic/status components for the lockstep transition.

Inputs are arrays or broadcastable scalars. Chance draws are supplied by the
per-battle stream, not drawn conditionally here. These components are not a full
battle step: move effects, event ordering, switching and ability/item resolution
must be integrated before any move or game-fidelity coverage is claimed.
"""
from __future__ import annotations

from typing import NamedTuple
import math

import jax
import jax.numpy as jnp

NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)


def modify(value, numerator=1, denominator=1):
    """Pinned Showdown Q12 multiply, including unsigned-32 product truncation.

    Nonnegative values and positive denominators are required. Split the wrapped
    product's quotient/remainder so rounding does not introduce another wrap.
    """
    value = jnp.asarray(value, jnp.uint32)
    factor = (jnp.asarray(numerator, jnp.uint32) * 4096
              // jnp.asarray(denominator, jnp.uint32))
    product = value * factor
    return ((product >> 12) + (((product & 4095) + 2047) >> 12)).astype(jnp.int32)


def boosted_stat(stat, stage):
    stage = jnp.clip(jnp.asarray(stage, jnp.int32), -6, 6)
    numerator = jnp.where(stage >= 0, 2 + stage, 2)
    denominator = jnp.where(stage >= 0, 2, 2 - stage)
    return modify(jnp.asarray(stat, jnp.int32) * numerator // denominator)


def gen3_damage(*, level, power, attack, defense, attack_stage=0, defense_stage=0,
                physical=True, critical=False, stab=False, typeless=False, burned=False, guts=False,
                hustle=False,
                attack_num=1, attack_den=1, defense_num=1, defense_den=1,
                halve_defense=False,
                weather_num=1, weather_den=1, phase1_num=1, phase1_den=1, screen=False,
                effectiveness_num=1, effectiveness_den=1, immune=False, roll=100,
                final_num=1, final_den=1):
    """Singles damage with resolved stat/weather/type modifiers and roll 85..100.

    Caller resolves move category (by type in Gen 3), item/ability stat modifiers,
    type immunity and special move rules. Fixed-damage moves do not use this
    function. Crits ignore only adverse offense and favorable defense stages.
    Mirrors gen3/scripts.ts: burn/screens/weather BEFORE +2, then crit, STAB,
    net type effectiveness and finally the random roll.

    `final_num` / `final_den` (Gen 3 batch W07, WIRE-RULINGS X9; appended last, default 1/1): the ONE final-stage
    multiplier pair, the Gen 3 final `ModifyDamage` event (data/mods/gen3/scripts.ts:126-127), applied after type
    effectiveness and before the random factor (:130). With the default the call is the identity modify(base) this
    function always ran there (modify(value, 1, 1) == modify(value)), so every existing caller is unchanged.
    Contract for every user of the pair (W07 now, W11 next):
    - W07 passes two_turn.damage_modifier (2/1 for Fly vs Gust / Twister, Dig vs Earthquake / Magnitude, Dive vs Surf /
      Whirlpool; 1/1 otherwise). Bounce's doubling is a BasePower change (two_turn.base_power), never this pair.
    - W11 (Minimize, data/moves.ts:11940-11944) MULTIPLIES its factor into the same pair at the caller:
      final_num = w07_num * w11_num, final_den = w07_den * w11_den. Every Gen 3 factor here is an integer x2, so the
      product is exactly Showdown's chained modifier (chainModify keeps (4096*2*4096*2 + 2048) >> 12 = 4096*4 exact).
      No batch adds a second final-stage keyword, a second scaling of the result or a second randomization.
    The pair is one Q12 modify (numerator * 4096 // denominator) like every other stage of this function.
    """
    atk_stage = jnp.where(critical & (jnp.asarray(attack_stage) < 0), 0, attack_stage)
    def_stage = jnp.where(critical & (jnp.asarray(defense_stage) > 0), 0, defense_stage)
    atk = boosted_stat(attack, atk_stage)
    # Hustle modifies the staged stat directly, BEFORE the held-item event
    # chain. Combining it with Choice Band loses the intermediate rounding.
    atk = jnp.where(jnp.asarray(hustle) & physical, modify(atk, 3, 2), atk)
    atk = modify(atk, attack_num, attack_den)
    defe = jnp.maximum(1, modify(boosted_stat(defense, def_stage), defense_num, defense_den))
    # Explosion/Selfdestruct floor AFTER defensive stat events, not Q12-round
    # a half modifier or double base power (the odd-defense boundary differs).
    defe = jnp.where(jnp.asarray(halve_defense),jnp.maximum(1,defe//2),defe)
    base = (((jnp.asarray(level, jnp.uint32) * 2 // 5 + 2)
             * jnp.asarray(power, jnp.uint32) * atk.astype(jnp.uint32))
            // defe.astype(jnp.uint32) // 50).astype(jnp.int32)
    base = jnp.where(physical & burned & ~jnp.asarray(guts), modify(base, 1, 2), base)
    # Screen and Flash Fire share ONE ModifyDamagePhase1 event. Compose the
    # Q12 chain first; rounding each handler's damage separately is incorrect.
    screen_active = screen & ~jnp.asarray(critical)
    phase_factor = (jnp.asarray(phase1_num,jnp.uint32)*4096
                    // jnp.asarray(phase1_den,jnp.uint32))
    screen_factor = jnp.where(screen_active,jnp.uint32(2048),jnp.uint32(4096))
    phase_factor = (screen_factor*phase_factor + jnp.uint32(2048)) >> 12
    # runEvent applies its Q12 modifier even when the chain stays identity.
    # That unsigned wrap is observable on deliberately large authored inputs.
    base = modify(base,phase_factor,4096)
    base = modify(base, weather_num, weather_den)
    base = jnp.where(physical, jnp.maximum(1, base), base) + 2
    base = jnp.where(critical, modify(base, 2), base)
    base = modify(base)  # ModifyDamagePhase2 integer event, including identity
    # Typed moves run the Q12 STAB event even when its multiplier is identity.
    # Confusion/Struggle's ??? type skips that event altogether.
    base = jnp.where(typeless, base, modify(base, jnp.where(stab, 3, 1), jnp.where(stab, 2, 1)))
    base = base * effectiveness_num // effectiveness_den
    # Final ModifyDamage event before randomization: the one X9 pair (default 1/1 = the former identity modify).
    base = modify(base, final_num, final_den)
    damage = jnp.maximum(1, (base.astype(jnp.uint32)
                            * jnp.asarray(roll, jnp.uint32) // 100).astype(jnp.int32))
    return jnp.where(immune | (jnp.asarray(power) <= 0), 0, damage)


def accuracy_count(accuracy, accuracy_stage, evasion_stage, *, hustle=False,
                   compound_eyes=False, sand_veil=False):
    """Pinned numeric ModifyAccuracy event, projected onto rolls 0..99.

    Gen3 applies stages using JavaScript binary64 arithmetic BEFORE modifiers.
    runEvent applies its Q12 chain only to integer relay values. Even exact
    rational integers can be fractional in binary64 (50 at stages +1/+1).
    Evaluate this small finite domain on the host, without device float64 or
    float32 rounding. The chance planner uses the same integer-roll boundary.
    """
    if (type(accuracy) is not int or not 0 <= accuracy <= 100
            or any(type(v) is not int or not -6 <= v <= 6
                   for v in (accuracy_stage, evasion_stage))):
        raise ValueError('ACCURACY_DOMAIN: integer accuracy0..100 and stages-6..6 required')
    boosts = (1, 4/3, 5/3, 2, 7/3, 8/3, 3)
    value = float(accuracy)
    a, e = accuracy_stage, evasion_stage
    value = value * boosts[a] if a > 0 else value / boosts[-a]
    value = value / boosts[e] if e > 0 else value * boosts[-e]
    # Compound Eyes and Sand Veil inherit gen4 scalar chainModify(1.3/.8),
    # truncating to5324/3276. Hustle explicitly supplies3277/4096 instead.
    factor = 5324 if compound_eyes else 3277 if hustle else 4096
    factor = (factor * (3276 if sand_veil else 4096) + 2048) >> 12
    if value.is_integer():
        value = (int(value) * factor + 2047) // 4096
    return max(0, min(100, math.ceil(value)))


def hustle_accuracy_count(accuracy, accuracy_stage, evasion_stage):
    return accuracy_count(accuracy, accuracy_stage, evasion_stage, hustle=True)


_ACCURACY_MODIFIERS = ((False,False,False),(True,False,False),(True,False,True),
    (False,True,False),(False,True,True),(False,False,True))
_ACCURACY_COUNTS = tuple(tuple(tuple(tuple(accuracy_count(base, a, e,
    hustle=h,compound_eyes=c,sand_veil=s) for e in range(-6,7))
    for a in range(-6,7)) for base in range(101)) for h,c,s in _ACCURACY_MODIFIERS)


def accuracy_hit(accuracy, accuracy_stage, evasion_stage, roll, *, always_hit=False,
                 hustle=False,compound_eyes=False,sand_veil=False):
    """Ordinary Gen 3 accuracy: supplied integer roll 0..99, no OHKO rules.

    Stages are applied independently, not netted and clamped as a single stage.
    Binary64 event counts avoid device float32 threshold drift. The finite event
    table requires integer base accuracy0..100, validated by metadata loading
    and complete-law admission. Other ability/item and semi-invulnerability
    rules are resolved by the caller.
    """
    a = jnp.clip(jnp.asarray(accuracy_stage, jnp.int32), -6, 6)
    e = jnp.clip(jnp.asarray(evasion_stage, jnp.int32), -6, 6)
    modifier = jnp.where(compound_eyes,3+jnp.asarray(sand_veil,jnp.int32),
        jnp.where(hustle,jnp.where(sand_veil,2,1),jnp.where(sand_veil,5,0)))
    count = jnp.asarray(_ACCURACY_COUNTS, jnp.int32)[modifier,
        jnp.clip(jnp.asarray(accuracy,jnp.int32),0,100),a+6,e+6]
    return jnp.asarray(always_hit) | (jnp.asarray(roll) < count)


def paralyzed_speed(speed, paralyzed):
    return jnp.where(paralyzed, modify(speed, 1, 4), speed)


class BeforeMove(NamedTuple):
    status: jax.Array
    counter: jax.Array
    confusion_counter: jax.Array
    can_act: jax.Array
    confusion_self_hit: jax.Array
    infatuation_cant: jax.Array


def before_move(status, counter, confusion_counter=0, *, thaw_roll=99,
                paralysis_roll=99, confusion_roll=0, flinched=False,
                sleep_usable=False, defrost_move=False, early_bird=False, loafing=False,
                infatuated=False, attract_roll=1):
    """Sleep/freeze -> Truant -> flinch -> confusion -> Attract -> paralysis.

    Sleep starts at 2..5 (Rest: 3) and decrements before testing whether it ends.
    Confusion similarly starts at 2..5. A defrost move may pass freeze without
    curing it here: the move's later ModifyMove event performs that cure.
    The transition owns Sleep Talk's skipped-time and switch-in bookkeeping.
    Confusion self-damage (40 BP physical, typeless) is returned as an event flag.
    """
    status, counter = jnp.asarray(status), jnp.asarray(counter)
    sleep = status == SLP
    remaining = jnp.maximum(0, counter - 1 - jnp.asarray(early_bird, jnp.int32))
    wake = sleep & (remaining == 0)
    thaw = (status == FRZ) & (jnp.asarray(thaw_roll) < 20)
    new_status = jnp.where(wake | thaw, NONE, status)
    new_counter = jnp.where(wake | thaw, 0, jnp.where(sleep, remaining, counter))
    blocked = ((sleep & ~wake & ~jnp.asarray(sleep_usable))
               | ((status == FRZ) & ~thaw & ~jnp.asarray(defrost_move))
               | jnp.asarray(loafing) | jnp.asarray(flinched))
    confusion = jnp.asarray(confusion_counter)
    confusion = jnp.where(~blocked, jnp.maximum(0, confusion - 1), confusion)
    self_hit = ~blocked & (confusion > 0) & (jnp.asarray(confusion_roll) >= 50)
    attracted = ~blocked & ~self_hit & jnp.asarray(infatuated) & (jnp.asarray(attract_roll) < 1)
    paralyzed = ~blocked & ~self_hit & ~attracted & (new_status == PAR) & (jnp.asarray(paralysis_roll) < 25)
    return BeforeMove(new_status, new_counter, confusion,
        ~(blocked | self_hit | attracted | paralyzed), self_hit, attracted)


class Residual(NamedTuple):
    hp: jax.Array
    counter: jax.Array
    damage: jax.Array


def major_status_residual(hp, max_hp, status, counter, *, active=True):
    """One eligible end-of-turn event, not a complete residual event scheduler.

    Burn/poison: floor(max HP/8), minimum 1. Toxic: floor(max HP/16), minimum 1,
    THEN multiply by stage (capped at 15). The order differs from flooring the
    final product. Switch-in resets toxic stage outside this component.
    """
    hp, max_hp, status, counter = map(jnp.asarray, (hp, max_hp, status, counter))
    eligible = jnp.asarray(active) & (hp > 0)
    toxic = (status == TOX) & eligible
    stage = jnp.minimum(15, counter + 1)
    regular = jnp.maximum(1, max_hp // 8)
    poison = jnp.maximum(1, max_hp // 16) * stage
    raw = jnp.where(status == TOX, poison, jnp.where((status == BRN) | (status == PSN), regular, 0))
    damage = jnp.where(eligible, jnp.minimum(hp, raw), 0)
    return Residual(hp - damage, jnp.where(toxic, stage, counter), damage)
