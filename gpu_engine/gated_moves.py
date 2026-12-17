"""Gen 3 gated moves: Dream Eater, Snore, Fake Out, Smelling Salts, Revenge, Weather Ball.

Module only (Gen 3 batch M11b-mod): a pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch (W12) connects them to gpu_engine/transition.py. Every function works on explicit arrays, so the wire
batch passes the state it already has.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/). Gen 3 sets every
non-Status move's category from its type (data/mods/gen3/scripts.ts:4-15). Gen 3 runs its own useMoveInner
(data/mods/gen3/scripts.ts:138-286: ModifyMove at :163-170, no ModifyType event) and tryMoveHit (:287-500: the Try
event at :302, before Invulnerability :322, immunity and TryImmunity :333-340, the accuracy roll :386 and TryHit :391);
in getDamage the basePowerCallback runs at sim/battle-actions.ts:1675-1677, before the BasePower event (:1708).

- Dream Eater, data/moves.ts:4256-4272 (100 BP Psychic, drain [1, 2] :4265) + data/mods/gen5/moves.ts:202-205 (flags,
  no heal) + data/mods/gen4/moves.ts:375-380: `onTryImmunity: target.status === 'slp' && !target.volatiles['substitute']`.
  A false TryImmunity is a natural immunity (data/mods/gen3/scripts.ts:336-339): `-immune`, no damage, no drain.
- Snore, data/moves.ts:17156-17176 (sleepUsable :17165, onTry `source.status === 'slp' || comatose` :17166-17168,
  secondary 30% flinch :17169-17172) + data/mods/gen5/moves.ts:811-815 (basePower 40) + data/mods/gen4/moves.ts:1259-1262
  (flags protect, mirror, sound, metronome: no bypasssub in Gen 3). Gen 3's sleep counts a sleepUsable move's turn in
  skippedTime, as Sleep Talk's (data/mods/gen3/conditions.ts:35-38).
- Fake Out, data/moves.ts:5093-5115 (onTry `source.activeMoveActions > 1` fails :5102-5107, secondary 100% flinch
  :5108-5111) + data/mods/gen4/moves.ts:446-449 (priority 1) + data/mods/gen3/moves.ts:265-268 (flags without contact).
  activeMoveActions is reset at switch-in (sim/battle-actions.ts:158) and incremented at the start of every runMove
  (sim/battle-actions.ts:274), before sleep, paralysis or flinch can stop the move. Pursuit's switch-time run is NOT a
  runMove in Gen 3: the gen3 override deducts PP, records moveUsed and calls useMove (data/mods/gen3/moves.ts:513-519),
  replacing the base runMove (data/moves.ts:14436), and cancels the user's queued move (:494), so an intercepted Pursuit
  adds nothing. Gen 3 singles cancels the remaining moves after a faint (sim/battle.ts:2655-2664),
  so a cancelled turn adds nothing: the count is NOT the active-turn count (see fake_out_fails).
- Smelling Salts, data/moves.ts:17017-17040 (basePowerCallback x2 on a paralysed target :17021-17027, onHit cures par
  :17034-17036) + data/mods/gen5/moves.ts:799-802 (basePower 60) + data/mods/gen7/moves.ts:883-886 (isNonstandard).
  onHit runs only for a target the hit reached (a Substitute hit nulls the target, sim/battle-actions.ts:1123-1125,
  :1255, :1337-1339); cureStatus needs hp > 0 (sim/pokemon.ts:1697-1705).
- Revenge, data/moves.ts:15058-15081 (basePower 60, basePowerCallback x2 when `pokemon.attackedBy.some(p => p.source ===
  target && p.damage > 0 && p.thisTurn)` :15062-15071, priority -4 :15076) + data/mods/gen8/moves.ts:585-588.
  attackedBy gets one entry per tryMoveHit (data/mods/gen3/scripts.ts:486) whose damage is the number the last hit
  returned (:470, :478), else 0 (sim/pokemon.ts:938-949); a Substitute hit returns undefined (sim/battle-actions.ts:
  1123-1125, :1436), and a hit on the Pokemon returns the HP it lost (sim/battle.ts:2171, sim/pokemon.ts:1618-1628).
  thisTurn is cleared at the next turn start (sim/battle.ts:1737-1744); switch-in clears the list (sim/pokemon.ts:491).
- Weather Ball, data/moves.ts:20699-20750 (basePower 50, Normal) + data/mods/gen3/moves.ts:664-686: onModifyMove sets
  Fire/Special in sun, Water/Special in rain, Rock in sand (category unchanged: Physical from the Gen 3 type rule), Ice/
  Special in hail, and doubles basePower in any effective weather (:684). field.effectiveWeather() is '' under a living
  Cloud Nine / Air Lock (gpu_engine/weather.effective). The Gen 3 freeze thaw ignores Weather Ball's changed type
  (data/mods/gen3/conditions.ts:45-49), which the step's catalog-typed `absorption.fire_thaws` already does.

- Liquid Ooze and Dream Eater: the Gen 3 Liquid Ooze handler is the gen4 mod's (data/mods/gen4/abilities.ts:274-283,
  which replaces the onSourceTryHeal of the gen6 entry it inherits over). It reverses a 'drain' or 'leechseed' heal
  only when `this.activeMove?.id !== 'dreameater'` (:279): Dream Eater's drain is NEVER reversed and heals its user
  normally against a (necessarily sleeping) Liquid Ooze target. The step's present drain path (transition.py, the
  `_ooze` mask) reverses every qualifying drain; the wire batch must AND it with `~liquid_ooze_exempt` (or use
  `ooze_reverses` / `drain_hp` below). Every other drain keeps the Ooze reversal.

Not represented here: nothing is approximated. Two members need state the step does not hold yet: Fake Out needs a
per-side activeMoveActions count and Revenge needs a step-local "damaged by the foe's move this turn" record (no leaf:
it lives and dies inside one ordinary turn, like the step's Counter record `_taken_amount`). Both are explicit
arguments below.

Wiring contract for the activeMoveActions count (reviewer-ruled; registered before W12): a NEW BattleState leaf
`active_move_actions`, int32 [B,2] by active position. It is incremented exactly ONCE per runMove
(sim/battle-actions.ts:274), at the start of the move action and before any BeforeMove check, so an immobilised turn
(full paralysis, sleep, freeze, flinch, recharge, confusion self-hit) counts. Pursuit's switch-time (intercepting)
run does NOT count: the Gen 3 override runs it through useMove, not runMove (data/mods/gen3/moves.ts:513-519; the base
runMove at data/moves.ts:14436 is overridden), and its cancelled queued move never runs (:494). An inner useMove (the
move Sleep Talk, Metronome, Mirror Move or Assist calls; a Magic Coat bounce; a Snatch steal; an intercepted Pursuit)
is NOT a runMove and adds nothing. A turn whose move is cancelled by a Gen 3 faint
(sim/battle.ts:2655-2664) adds nothing. It is reset to 0 on EVERY entrant (switchIn, sim/battle-actions.ts:158:
voluntary switch, faint replacement, phazing, Baton Pass) and is never copied by Baton Pass. The step's `active_turns`
must NEVER be substituted for it (see fake_out_fails).

Wiring contract for Snore: Snore's sleep eligibility (`sleep_usable`: the user may act while asleep, and Gen 3's sleep
condition counts the turn in skippedTime, data/mods/gen3/conditions.ts:35-38) is a SEPARATE mask from the Sleep Talk
dispatch mask (transition.py's Sleep Talk call branch, keyed on Sleep Talk only). ORing Snore into the dispatch mask
would make Snore call a random move. Snore keeps its own 30% flinch secondary, and King's Rock adds a separate 10%
flinch secondary to Snore (data/mods/gen3/items.ts:138-150 lists 'snore'; not 'fakeout'), rolled independently.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .mechanics import NONE, PAR, SLP
from .weather import NONE as NO_WEATHER, RAIN, SUN, SAND, HAIL


DREAM_EATER = "dreameater"        # data/mods/gen4/moves.ts:375-380 onTryImmunity
SNORE = "snore"                   # data/moves.ts:17165-17168 sleepUsable, onTry
FAKE_OUT = "fakeout"              # data/moves.ts:5102-5107 onTry
SMELLING_SALTS = "smellingsalts"  # data/moves.ts:17021-17027 basePowerCallback, :17034-17036 onHit
REVENGE = "revenge"               # data/moves.ts:15062-15071 basePowerCallback
WEATHER_BALL = "weatherball"      # data/mods/gen3/moves.ts:664-686 onModifyMove
# data/moves.ts:4265 drain: [1, 2] (no gen3-gen8 override of drain).
DREAM_EATER_DRAIN = (1, 2)
# Secondary {chance, volatileStatus: 'flinch'}: Fake Out data/moves.ts:5108-5111, Snore data/moves.ts:17169-17172.
FLINCH_CHANCE = {FAKE_OUT: 100, SNORE: 30}
# data/mods/gen3/moves.ts:667-683: the type per effective weather (gpu_engine/weather.py ids).
WEATHER_BALL_TYPE = {RAIN: "water", SUN: "fire", SAND: "rock", HAIL: "ice"}
# data/mods/gen3/moves.ts:684 `if (this.field.effectiveWeather()) move.basePower *= 2`.
WEATHER_BALL_FACTOR = 2
# data/moves.ts:17024 (Smelling Salts) and :15068 (Revenge): `move.basePower * 2`.
DOUBLED_FACTOR = 2
# data/mods/gen3/scripts.ts:5: the Special types; every other type is Physical (:10).
SPECIAL_TYPES = frozenset({"fire", "water", "grass", "ice", "electric", "dark", "psychic", "dragon"})


class GatedMoveTable(NamedTuple):
    dream_eater: jax.Array     # [M] bool, Dream Eater's sleep / Substitute TryImmunity and drain
    snore: jax.Array           # [M] bool, Snore's sleepUsable and awake Try failure
    fake_out: jax.Array        # [M] bool, Fake Out's activeMoveActions Try failure
    smelling_salts: jax.Array  # [M] bool, x2 on a paralysed target, cures it on hit
    revenge: jax.Array         # [M] bool, x2 when the target damaged the user this turn
    weather_ball: jax.Array    # [M] bool, weather type, category and x2 power
    flinch_chance: jax.Array   # [M] int32, the members' flinch secondary chance (Fake Out 100, Snore 30), else 0
    weather_type: jax.Array    # [5] int32 by weather id: the type id Weather Ball takes (0 under no weather)
    special_type: jax.Array    # [T] bool, Gen 3 Special types (category after a type change)


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no callback fields): vocabulary moves and types only."""
    vocab = metadata["vocabulary"]
    names = vocab["moves"]
    types = vocab["types"]
    row = lambda name: jnp.asarray([n == name for n in names], bool)
    weather_type = [0] * 5
    for weather, name in WEATHER_BALL_TYPE.items():
        weather_type[weather] = types.index(name)
    return GatedMoveTable(
        row(DREAM_EATER), row(SNORE), row(FAKE_OUT), row(SMELLING_SALTS), row(REVENGE), row(WEATHER_BALL),
        jnp.asarray([FLINCH_CHANCE.get(n, 0) for n in names], jnp.int32),
        jnp.asarray(weather_type, jnp.int32),
        jnp.asarray([t in SPECIAL_TYPES for t in types], bool))


# ------------------------------------------------------------------------------------------------ host-side tables

def with_flinch_rows(secondary_table, table):
    """The secondary table (gpu_engine/secondary.SecondaryTable, or any NamedTuple with `chance` [M] int32 and
    `flinch` [M] bool) with Fake Out's and Snore's flinch secondaries added, for the step's existing flinch path
    (secondary.apply: one [0,100) roll, Serene Grace doubling, Shield Dust, Substitute, Inner Focus, Focus Punch).

    Refuses (ValueError) if either member already has a secondary row there, so a row is never defined twice."""
    chance = np.asarray(secondary_table.chance)
    flinch = np.asarray(secondary_table.flinch)
    rows = np.asarray(table.flinch_chance)
    added = rows > 0
    if np.any(added & ((chance != 0) | flinch)):
        raise ValueError("gated_moves: a flinch member already has a secondary row")
    return secondary_table._replace(chance=jnp.asarray(np.where(added, rows, chance), jnp.int32),
                                    flinch=jnp.asarray(flinch | added, bool))


# ------------------------------------------------------------------------------------------------ lane functions

def sleep_usable(table, move):
    """[B] bool: Snore is sleepUsable (data/moves.ts:17165). The step ORs this into the `sleep_usable` it passes to
    mechanics.before_move and sleep_talk.before_move (the user acts while asleep; Gen 3's skippedTime counts the turn,
    data/mods/gen3/conditions.ts:35-38), but NOT into the Sleep Talk call branch, which stays keyed on Sleep Talk.

    Contract: this is Snore's sleep ELIGIBILITY only. It must stay a separate mask from the Sleep Talk DISPATCH mask
    (the branch that picks and calls a random move); a lane where this is True must never dispatch Sleep Talk. The
    skippedTime bookkeeping it implies is the same as Sleep Talk's, and King's Rock's separate 10% flinch secondary on
    Snore (data/mods/gen3/items.ts:138-150) is independent of Snore's own 30% (FLINCH_CHANCE)."""
    return table.snore[move]


def snore_fails(table, move, user_status):
    """[B] bool: Snore's onTry (data/moves.ts:17166-17168) fails unless the user is asleep when it moves (after its
    own sleep check, which may have woken it). Try runs before accuracy, Protect and immunity
    (data/mods/gen3/scripts.ts:302-304): a silent failure after PP."""
    return table.snore[move] & (jnp.asarray(user_status, jnp.int32) != SLP)


def count_move_action(move_actions, ran):
    """[B,...] int32: activeMoveActions after a runMove (sim/battle-actions.ts:274). `ran` is the actor's move action
    running at all (a recharge, sleep, paralysis or flinch turn included); a cancelled, paused or switching actor adds
    nothing, and neither does an intercepted (switch-time) Pursuit (a useMove, data/mods/gen3/moves.ts:513-519, whose
    queued move is cancelled at :494).

    Contract: `move_actions` is the registered BattleState leaf `active_move_actions` [B,2]. Call this exactly once
    per runMove, including immobilisation; never for an inner useMove (a move called by Sleep Talk or another caller,
    a Magic Coat bounce, a Snatch steal, an intercepted switch-time Pursuit). Reset with reset_move_actions on every
    entrant. The step's `active_turns` is never a substitute for this count."""
    return jnp.asarray(move_actions, jnp.int32) + jnp.asarray(ran, bool).astype(jnp.int32)


def reset_move_actions(move_actions, entered):
    """[B,...] int32: switchIn sets activeMoveActions to 0 (sim/battle-actions.ts:158) for the entrant. `entered` is
    True for EVERY entrant: voluntary switch, faint replacement, phazing and Baton Pass (no Baton copy)."""
    return jnp.where(jnp.asarray(entered, bool), 0, jnp.asarray(move_actions, jnp.int32))


def fake_out_fails(table, move, move_actions):
    """[B] bool: Fake Out's onTry (data/moves.ts:5103) fails when `source.activeMoveActions > 1`.

    `move_actions` is the user's count AFTER this action's increment (count_move_action), as the simulator reads it.
    The step's `active_turns` is not this value: a Gen 3 faint cancels the survivor's queued move (sim/battle.ts:
    2655-2664) without a runMove, so after such a turn active_turns is 2 while activeMoveActions is still 0, and Fake
    Out then works. Try runs before accuracy and Protect (data/mods/gen3/scripts.ts:302-304)."""
    return table.fake_out[move] & (jnp.asarray(move_actions, jnp.int32) > 1)


def try_fails(table, move, *, user_status, move_actions):
    """[B] bool: the members' Try-step failures (Snore awake, Fake Out after the first move action), the gate the step
    applies beside Counter's onTry: after PP, before the accuracy roll."""
    return snore_fails(table, move, user_status) | fake_out_fails(table, move, move_actions)


def dream_eater_immune(table, move, target_status, target_substitute_hp):
    """[B] bool: Dream Eater's TryImmunity (data/mods/gen4/moves.ts:377-379) is false unless the target sleeps and has
    no Substitute; a false TryImmunity is a natural immunity (data/mods/gen3/scripts.ts:336-339, :398-409). The step
    ORs it into `immune`, which already zeroes damage, drain, Counter's record, secondaries and contact."""
    return table.dream_eater[move] & ((jnp.asarray(target_status, jnp.int32) != SLP)
                                      | (jnp.asarray(target_substitute_hp, jnp.int32) > 0))


def drain_den(table, move, drain_den):
    """[B] int32: the move's drain denominator with Dream Eater's drain [1, 2] (data/moves.ts:4265); other rows keep
    the step's `damage_moves.drain_den`. The step's drain AMOUNT (damage_moves.drain_amount) is exact for [1, 2], but
    its Liquid Ooze reversal is NOT exact for Dream Eater: Dream Eater is exempt (liquid_ooze_exempt), which the wire
    batch must honour."""
    return jnp.where(table.dream_eater[move], DREAM_EATER_DRAIN[1], jnp.asarray(drain_den, jnp.int32))


def liquid_ooze_exempt(table, move):
    """[B] bool: this move's drain is NOT reversed by Liquid Ooze. The gen4 Liquid Ooze onSourceTryHeal
    (data/mods/gen4/abilities.ts:276-282, used by Gen 3) reverses a drain only when `this.activeMove?.id !==
    'dreameater'` (:279), so Dream Eater heals its user normally against a Liquid Ooze target.

    Wiring contract: the step's Liquid Ooze mask (transition.py `_ooze`) must be ANDed with `~liquid_ooze_exempt`;
    Leech Seed and every other drain keep the reversal."""
    return table.dream_eater[move]


def ooze_reverses(table, move, drained, target_liquid_ooze):
    """[B] bool: the lanes where Liquid Ooze reverses this drain into damage to the drainer: a drain happened
    (`drained`), the target's active ability is Liquid Ooze, and the move is not exempt (liquid_ooze_exempt)."""
    return (jnp.asarray(drained, bool) & jnp.asarray(target_liquid_ooze, bool)
            & ~liquid_ooze_exempt(table, move))


def drain_hp(table, move, user_hp, user_max_hp, drain, *, drained, target_liquid_ooze):
    """(user_hp, reversed): the drainer's HP after a drain of `drain` HP (damage_moves.drain_amount of the damage
    dealt), the same arithmetic as the step's drain path but with Dream Eater's Liquid Ooze exemption: a reversed drain
    subtracts `drain` floored at 0 (even at full HP); an ordinary drain adds it capped at max HP. Lanes where
    `drained` is False keep their HP."""
    hp = jnp.asarray(user_hp, jnp.int32)
    amount = jnp.asarray(drain, jnp.int32)
    reversed_ = ooze_reverses(table, move, drained, target_liquid_ooze)
    new = jnp.where(reversed_, jnp.maximum(0, hp - amount),
                    jnp.minimum(jnp.asarray(user_max_hp, jnp.int32), hp + amount))
    return jnp.where(jnp.asarray(drained, bool), new, hp), reversed_


def power(table, move, base_power, *, target_status, damaged_by_target):
    """[B] int32: the base power after Smelling Salts' and Revenge's basePowerCallback, before the BasePower event.

    Smelling Salts doubles on a paralysed target (data/moves.ts:17022-17025; target.status, also behind a Substitute).
    Revenge doubles when `damaged_by_target` holds: the target's move this turn took HP from the user (record_damage).
    The step calls this where `variable.resolve` runs, before `combat.base_power` (sim/battle-actions.ts:1675-1708)."""
    base = jnp.asarray(base_power, jnp.int32)
    doubled = ((table.smelling_salts[move] & (jnp.asarray(target_status, jnp.int32) == PAR))
               | (table.revenge[move] & jnp.asarray(damaged_by_target, bool)))
    return jnp.where(doubled, base * DOUBLED_FACTOR, base)


def damaged_by_move(landed, hits_sub, dealt):
    """[B] bool: a move's attackedBy entry has damage > 0. `landed` is the hit landing (acts & hit & ~immune), and
    `hits_sub` / `dealt` describe the LAST hit (a multi-hit move's entry holds the last hit's value,
    data/mods/gen3/scripts.ts:470): a Substitute hit records 0, as does a hit that took no HP (Endure at 1 HP)."""
    return jnp.asarray(landed, bool) & ~jnp.asarray(hits_sub, bool) & (jnp.asarray(dealt, jnp.int32) > 0)


def record_damage(record, target_side, damaged):
    """[B,2] bool: the step-local Revenge record with `target_side`'s Pokemon marked as damaged by the other side's
    active this turn. `record` starts all False at each ordinary turn (thisTurn, sim/battle.ts:1737-1744)."""
    rows = jnp.arange(record.shape[0])
    side = jnp.broadcast_to(jnp.asarray(target_side, jnp.int32), (record.shape[0],))
    return record.at[rows, side].set(record[rows, side] | jnp.asarray(damaged, bool))


def smelling_salts_cure(table, move, status, status_counter, *, landed, hits_sub, target_hp):
    """(status, status_counter, cured): Smelling Salts' onHit (data/moves.ts:17034-17036) cures a paralysed target the
    hit reached (not a Substitute: sim/battle-actions.ts:1123-1125, :1255) and that still has HP (sim/pokemon.ts:1698).
    A 0-damage hit on the Pokemon (Endure at 1 HP) still reaches it. `target_hp` is the target's HP after the hit."""
    status = jnp.asarray(status, jnp.int32)
    cured = (table.smelling_salts[move] & jnp.asarray(landed, bool) & ~jnp.asarray(hits_sub, bool)
             & (jnp.asarray(target_hp, jnp.int32) > 0) & (status == PAR))
    return (jnp.where(cured, NONE, status), jnp.where(cured, 0, jnp.asarray(status_counter, jnp.int32)), cured)


def weather_ball(table, move, base_power, move_type, physical, effective_weather):
    """(power, type, physical): Weather Ball's Gen 3 onModifyMove (data/mods/gen3/moves.ts:666-685).

    Under an effective weather (gpu_engine/weather.effective: NONE under a living Cloud Nine / Air Lock) the type
    becomes Water / Fire / Rock / Ice, the category follows the Gen 3 type rule (Special for Fire, Water and Ice; Rock
    keeps Physical, :676-678), and the base power doubles (:684). Under no weather the move is unchanged (Normal 50,
    Physical). The step calls this before every type- or power-dependent modifier (items, STAB, effectiveness,
    Thick Fat, Flash Fire, Wonder Guard, weather damage), where `variable.resolve` runs."""
    weather = jnp.asarray(effective_weather, jnp.int32)
    active = table.weather_ball[move] & (weather != NO_WEATHER)
    new_type = table.weather_type[jnp.clip(weather, 0, table.weather_type.shape[0] - 1)]
    base = jnp.asarray(base_power, jnp.int32)
    return (jnp.where(active, base * WEATHER_BALL_FACTOR, base),
            jnp.where(active, new_type, jnp.asarray(move_type, jnp.int32)),
            jnp.where(active, ~table.special_type[new_type], jnp.asarray(physical, bool)))
