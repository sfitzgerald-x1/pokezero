"""Selected Gen3 Solar Beam charge and weather rules, extended with Gen 3 two-turn moves.

Gen 3 two-turn moves share BattleState.charge_move and BattleState.charge_counter:
- Solar Beam: skips charge in effective Sun; halves power in Rain/Sand/Hail.
- Dig: semi-invulnerable (Earthquake/Magnitude hit at 2x ModifyDamage; Sandstorm/Hail immune).
- Dive: semi-invulnerable (Surf/Whirlpool hit at 2x ModifyDamage; Sandstorm/Hail immune).
- Fly: semi-invulnerable (Gust/Twister 2x ModifyDamage; Sky Uppercut/Thunder 1x).
- Bounce: semi-invulnerable (Gust/Twister 2x BasePower; Sky Uppercut/Thunder 1x; 30% par).
- Skull Bash: +1 Defense on the charge turn.
- Sky Attack: high-crit (critical.py) + 30% flinch on release.
- Razor Wind: high-crit (critical.py).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m
from . import secondary as secondaries
from . import weather
from .state import FLINCH


CHARGE_MOVES = frozenset({
    'solarbeam', 'dig', 'dive', 'fly', 'bounce', 'skyattack', 'razorwind', 'skullbash',
})
# Moves whose target is 'all' or 'foeSide' (skip Invulnerability in data/mods/gen3/scripts.ts:273)
# that are not already excluded by pressure.NON_FOE_MOVES.
FIELD_OR_SIDE_MOVES = frozenset({
    'hail', 'haze', 'mudsport', 'perishsong', 'raindance', 'sandstorm', 'spikes', 'sunnyday', 'watersport',
})


class SolarTable(NamedTuple):
    move: jax.Array            # [M] bool: solarbeam only (unchanged leaf)
    # Two-turn batch (appended; existing field keeps its position and value).
    charge: jax.Array          # [M] bool: all 8 Gen 3 flags.charge moves
    dig: jax.Array             # [M] bool: dig
    dive: jax.Array            # [M] bool: dive
    fly_like: jax.Array        # [M] bool: fly, bounce (airborne semi-invulnerability)
    bounce: jax.Array          # [M] bool: bounce (2x BasePower on Gust/Twister; 30% par)
    skull_bash: jax.Array      # [M] bool: skullbash (+1 Def on charge turn)
    sky_attack: jax.Array      # [M] bool: skyattack (30% flinch on release)
    hits_dig: jax.Array        # [M] bool: earthquake, magnitude
    hits_dive: jax.Array       # [M] bool: surf, whirlpool
    hits_fly_1x: jax.Array     # [M] bool: skyuppercut, thunder
    hits_fly_2x: jax.Array     # [M] bool: gust, twister
    field_or_side: jax.Array   # [M] bool: target in ('all', 'foeSide') not in pressure.NON_FOE_MOVES


def from_metadata(metadata):
    names = metadata['vocabulary']['moves']
    flag = lambda s: jnp.asarray([name in s for name in names])
    return SolarTable(
        jnp.asarray([name == 'solarbeam' for name in names]),
        flag(CHARGE_MOVES),
        flag({'dig'}),
        flag({'dive'}),
        flag({'fly', 'bounce'}),
        flag({'bounce'}),
        flag({'skullbash'}),
        flag({'skyattack'}),
        flag({'earthquake', 'magnitude'}),
        flag({'surf', 'whirlpool'}),
        flag({'skyuppercut', 'thunder'}),
        flag({'gust', 'twister'}),
        flag(FIELD_OR_SIDE_MOVES),
    )


def clear(state, side, *, eligible):
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows, side]
    return state._replace(**{name: getattr(state, name).at[rows, side, active].set(
        jnp.where(eligible, 0, getattr(state, name)[rows, side, active]))
        for name in ('charge_move', 'charge_counter')})


def try_move(state, side, move, table, effective_weather, *, eligible, _device_public=None):
    """TryMove follows the caller's PP/Choice bookkeeping, before target gates."""
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows, side]
    is_charge = eligible & table.charge[move]
    release = is_charge & (state.charge_move[rows, side, active] == move)
    sun_skip = table.move[move] & (effective_weather == weather.SUN)
    starts = is_charge & ~release & ~sun_skip
    state = clear(state, side, eligible=release)
    # Skull Bash (data/moves.ts onTryMove): +1 Defense on the charge turn.
    bash_boost = starts & table.skull_bash[move]
    old_def = state.boosts[rows, side, active, 1]
    new_def = jnp.minimum(6, old_def + 1)
    state = state._replace(
        boosts=state.boosts.at[rows, side, active, 1].set(jnp.where(bash_boost, new_def, old_def)),
        charge_move=state.charge_move.at[rows, side, active].set(
            jnp.where(starts, move, state.charge_move[rows, side, active])),
        charge_counter=state.charge_counter.at[rows, side, active].set(
            jnp.where(starts, 2, state.charge_counter[rows, side, active])),
    )
    if _device_public is not None:
        from . import engine_device_public as device_public
        device_public.observe(_device_public, state, bash_boost, record_damage=False)
    return state, starts


def base_power(table, move, power, effective_weather, *, foe_charge_move=None, foe_charge_counter=None):
    weak = (effective_weather == weather.RAIN) | (effective_weather == weather.SAND) | (effective_weather == weather.HAIL)
    power = jnp.where(table.move[move] & weak, power // 2, power)
    if foe_charge_move is not None and foe_charge_counter is not None:
        # Bounce condition.onSourceBasePower (data/moves.ts): Gust and Twister double base power.
        bounce_2x = (foe_charge_counter > 0) & table.bounce[foe_charge_move] & table.hits_fly_2x[move]
        power = jnp.where(bounce_2x, power * 2, power)
    return power


def invulnerable(table, move, foe_charge_move, foe_charge_counter, *, targets_foe_mon):
    """Gen 3 tryMoveHit Invulnerability (data/mods/gen3/scripts.ts:289): True when move misses a
    semi-invulnerable target (Dig, Dive, Fly, Bounce)."""
    active = (foe_charge_counter > 0) & jnp.asarray(targets_foe_mon) & ~table.field_or_side[move]
    in_dig = table.dig[foe_charge_move] & ~table.hits_dig[move]
    in_dive = table.dive[foe_charge_move] & ~table.hits_dive[move]
    in_fly = table.fly_like[foe_charge_move] & ~(table.hits_fly_1x[move] | table.hits_fly_2x[move])
    return active & (in_dig | in_dive | in_fly)


def modify_damage_double(table, move, foe_charge_move, foe_charge_counter):
    """Dig (Earthquake/Magnitude), Dive (Surf/Whirlpool), Fly (Gust/Twister) onSourceModifyDamage 2x."""
    active = foe_charge_counter > 0
    dig_2x = table.dig[foe_charge_move] & table.hits_dig[move]
    dive_2x = table.dive[foe_charge_move] & table.hits_dive[move]
    fly_2x = table.fly_like[foe_charge_move] & ~table.bounce[foe_charge_move] & table.hits_fly_2x[move]
    return active & (dig_2x | dive_2x | fly_2x)


def weather_immune(table, charge_move, charge_counter):
    """Dig and Dive condition.onImmunity (data/moves.ts): immune to Sandstorm and Hail chip."""
    return (charge_counter > 0) & (table.dig[charge_move] | table.dive[charge_move])


def apply_secondaries(state, side, move, roll, table, sec_table, *, eligible, substitute_hit=False,
                      item_table=None, _device_public=None):
    """Gen 3 secondaries on two-turn release: Sky Attack (30% flinch) and Bounce (30% par)."""
    rows = jnp.arange(state.hp.shape[0])
    target = 1 - side
    own = state.active[rows, side]
    foe = state.active[rows, target]
    foe_hp = state.hp[rows, target, foe]
    foe_ability = state.ability[rows, target, foe]
    foe_types = state.types[rows, target, foe]
    foe_status = state.status[rows, target, foe]
    actor_ability = state.ability[rows, side, own]
    active = (jnp.asarray(eligible) & ~jnp.asarray(substitute_hit) & (foe_hp > 0)
              & ~sec_table.shield_dust[foe_ability])
    chance = jnp.where(sec_table.serene_grace[actor_ability], 60, 30)
    rolled = jnp.asarray(roll) < chance

    # Sky Attack: 30% flinch (blocked by Inner Focus).
    flinches = active & table.sky_attack[move] & rolled & ~sec_table.inner_focus[foe_ability]
    old_vol = state.volatile[rows, target, foe]
    state = state._replace(volatile=state.volatile.at[rows, target, foe].set(
        jnp.where(flinches, old_vol | jnp.uint32(FLINCH), old_vol)))

    # Bounce: 30% paralysis (Limber/type/existing status block; Synchronize + Lum Berry follow).
    par = jnp.full_like(move, m.PAR)
    inflicts = (active & table.bounce[move] & rolled & (foe_status == m.NONE)
                & secondaries.status_allowed(sec_table, par, foe_types, foe_ability))
    updates = {}
    for name, value in (('status', par), ('status_counter', 0), ('sleep_skipped', 0), ('rest_origin', False)):
        old = getattr(state, name)
        updates[name] = old.at[rows, target, foe].set(jnp.where(inflicts, value, old[rows, target, foe]))
    state = state._replace(**updates)
    state = secondaries.after_status_event(state, side, target, par, sec_table, applied=inflicts,
                                           item_table=item_table, _device_public=_device_public)
    return state


def residual(state, *, eligible):
    """Duration2 includes the charge turn; deferred replacements do not tick."""
    counter = jnp.where(eligible[:, None, None], jnp.maximum(0, state.charge_counter - 1), state.charge_counter)
    return state._replace(charge_counter=counter, charge_move=jnp.where(counter > 0, state.charge_move, 0))
