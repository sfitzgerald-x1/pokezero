"""Gen 3 power-marker volatiles: Charge, Mud Sport, Water Sport and Rage.

A pure table builder and lane functions (Gen 3 batch M09c-mod) over explicit [B] arrays (the acting or defending active's
volatile mask, Atk stage and HP). Only Rage is wired (gpu_engine/transition.py: set_rage, clear_before_move, rage_hit and
clear_all; gpu_engine/ported/rage_leppa.json). Charge, Mud Sport and Water Sport are not: their wire batch (W14) calls the
other functions at the move's effect site, the BasePower chain, the holder's BeforeMove, the end of runMove
(AfterMove / MoveAborted) and the defender's Hit event, and adds the bits to the Baton Pass copy mask and the
comparator. Design note: docs/gen3/g07_volatile_bits.md (bits 14-17, section 1.1; behaviour, section 2 "M09c").

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/; an `inherit: true`
entry's `condition` is merged field by field over the parent's, sim/dex.ts:732-747; a `condition` without `inherit`
replaces the parent's whole condition):
- Charge: data/moves.ts:2267-2320 (Status, accuracy true, pp 20, flags snatch+metronome, volatileStatus 'charge',
  target self, Electric). data/mods/gen3/moves.ts:116-119 deletes the SpD boost (`boosts: undefined`).
  Condition onBasePowerPriority 9, onBasePower: `move.type === 'Electric'` -> chainModify(2) (data/moves.ts:2292-2298).
  data/mods/gen8/moves.ts:59-73 (the nearest override; gen4-gen7 do not touch Charge) replaces the removal rule:
  onMoveAborted and onAfterMove remove the volatile when `move.id !== 'charge'`, whatever its type. onRestart exists
  (data/moves.ts:2285-2291), so re-using Charge while charged succeeds (`-start`) and keeps the volatile
  (sim/pokemon.ts:2006-2008). No duration.
- Mud Sport: base data/moves.ts:12465-12498 is a 5-turn pseudoWeather; data/mods/gen5/moves.ts:579-596 removes it
  (`pseudoWeather: undefined`) and REPLACES the condition (no `inherit`) with volatileStatus 'mudsport',
  onAnyBasePower; data/mods/gen4/moves.ts:966-979 merges noCopy false, onAnyBasePowerPriority 3 and chainModify(0.5)
  for `move.type === 'Electric'`. Ground, pp 15, accuracy true, target 'all' (the user receives the volatile:
  getRandomTarget returns the user for 'all', sim/battle.ts:2535-2536). No duration, no onRestart, so a second
  use while it is up fails (sim/pokemon.ts:2006-2007).
- Water Sport: the same for Fire (data/moves.ts:20634-20667, data/mods/gen5/moves.ts:967-984,
  data/mods/gen4/moves.ts:1495-1508). Water, pp 15.
  onAny handlers are collected from every living active on both sides (sim/battle.ts:1080-1087; sim/side.ts:392-396
  keeps only hp > 0), so a holder halves its own and its foe's moves, and two holders (one per side) chain to x0.25.
- Rage: data/moves.ts:14556-14587 (Physical, BP 20, accuracy 100, pp 20, flags contact+protect+mirror+metronome,
  self.volatileStatus 'rage', target normal, Normal; data/mods/gen7/moves.ts:768-771 only clears isNonstandard).
  Condition onHit: `target !== source && move.category !== 'Status'` -> boost atk +1 (:14573-14577);
  onBeforeMovePriority 100 removes it (:14578-14582).
  The self volatile is applied in step 4 of spreadMoveHit (sim/battle-actions.ts:1157, :1381-1392) for every target
  that is not `false`: a hit absorbed by a Substitute (target null, :1123-1126) still sets it; a miss, Protect or an
  immunity does not (data/mods/gen3/scripts.ts:322-410 return before moveHit).
  The holder's Hit event is runEvent('Hit') in runMoveEffects (sim/battle-actions.ts:1341-1343): it runs per hit
  (moveHit per hit, data/mods/gen3/scripts.ts:465), never for a Substitute-absorbed hit (target null, skipped at
  :1255), and after the hit's damage, so a hit that KOs the holder raises nothing (boost: `if (!target?.hp) return 0`,
  sim/battle.ts:2063). The boost is capped at +6 (getCappedBoost, sim/battle.ts:2067).
- BeforeMove / AfterMove: runMove runs BeforeMove; if it fails, MoveAborted (sim/battle-actions.ts:312-321). A move
  that passes BeforeMove and PP runs useMove, then AfterMove with the then-active move (:365-369). The no-PP return
  (:339-344) and a beforeMoveCallback stop (:328-334) run neither. Focus Punch is NOT such a stop in Gen 3: the gen4
  mod (inherited by Gen 3) sets `beforeMoveCallback: undefined` and moves lost focus to `onTry` returning null
  (data/mods/gen4/moves.ts:521-534), which fails inside useMove (the Try event, data/mods/gen3/scripts.ts:302); runMove
  then reaches AfterMove (sim/battle-actions.ts:365-369), so a Focus Punch that lost its focus DOES clear Charge.
- Baton Pass: copyVolatileFrom copies every volatile without noCopy (sim/pokemon.ts:1270-1272). None of the four sets
  noCopy in Gen 3 (Mud/Water Sport: gen4 `noCopy: false`), so all four are copyable.
- BasePower: the event's handlers chain in Q12, ((prev*next + 2048) >> 12) (sim/battle.ts:2354-2363), and runEvent
  applies the chain once (sim/battle.ts:946-950, modify :2365-2376) after crit (sim/battle-actions.ts:1708). Every
  factor here is 2 or 1/2 (Q12 8192 / 2048), so with the engine's other BasePower factors (pinch 6144, Thick Fat 2048,
  gpu_engine/combat.py:106-121) every product is exact and order does not change the result; the chain is still
  built in handler priority order (Charge 9, the Sports 3).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m


# Volatile bits, docs/gen3/g07_volatile_bits.md section 1.1 (binding allocation).
CHARGE = 1 << 14       # 16384, volatiles.charge
MUD_SPORT = 1 << 15    # 32768, volatiles.mudsport
WATER_SPORT = 1 << 16  # 65536, volatiles.watersport
RAGE = 1 << 17         # 131072, volatiles.rage
ALL_BITS = CHARGE | MUD_SPORT | WATER_SPORT | RAGE
# Showdown copies all four on Baton Pass (sim/pokemon.ts:1270-1272; none has noCopy in Gen 3). Charge and Rage are,
# INFERRED, already gone when Baton Pass switches (Baton Pass's own BeforeMove removes Rage; its AfterMove, which runMove
# runs before the queued switch, removes Charge), so only the Sports should ever be observed to pass.
BATON_COPY = ALL_BITS

# Q12 BasePower factors: chainModify(2) (data/moves.ts:2296) and chainModify(0.5) (data/mods/gen4/moves.ts:975,
# :1504): trunc(x * 4096) (sim/battle.ts:2361).
CHARGE_Q = 8192
SPORT_Q = 2048
IDENTITY_Q = 4096

# BattleState.boosts order is Atk, Def, SpA, SpD, Spe, Acc, Eva (gpu_engine/state.py:62).
ATK = 0
MAX_STAGE = 6

# The volatileStatus each move gives its user (Charge: target self; the Sports: target 'all', which is the user).
USER_VOLATILE_MOVES = {"charge": CHARGE, "mudsport": MUD_SPORT, "watersport": WATER_SPORT}
# Moves whose `self.volatileStatus` is 'rage' (data/moves.ts:14566-14568).
RAGE_MOVES = frozenset({"rage"})
# The move id the Gen 8 removal rule exempts (data/mods/gen8/moves.ts:64, :69). It is also the only one of the three
# user-volatile moves whose condition has onRestart (re-use succeeds; the Sports fail).
CHARGE_MOVE = "charge"


class PowerMarkerTable(NamedTuple):
    sets: jax.Array          # [M] uint32, the bit the move's volatileStatus gives its user (0 otherwise)
    rage: jax.Array          # [M] bool, the move's self.volatileStatus is 'rage'
    is_charge: jax.Array     # [M] bool, the move id is 'charge' (exempt from Charge's removal)
    electric_type: jax.Array  # [] int32, the vocabulary's Electric type id
    fire_type: jax.Array     # [] int32, the vocabulary's Fire type id


class SetResult(NamedTuple):
    volatile: jax.Array   # [B] uint32, the user's new mask
    started: jax.Array    # [B] bool, the volatile started (-start)
    restarted: jax.Array  # [B] bool, Charge re-used while charged: onRestart prints -start again, mask unchanged
    failed: jax.Array     # [B] bool, a Sport re-used while up: addVolatile returned false (-fail)


class Cleared(NamedTuple):
    volatile: jax.Array  # [B] uint32
    ended: jax.Array     # [B] bool, the bit was set and is now cleared


class RageHit(NamedTuple):
    atk_stage: jax.Array  # [B] int32, the holder's new Atk stage
    raised: jax.Array     # [B] bool, the stage rose (-boost|HOLDER|atk|1)
    triggered: jax.Array  # [B] bool, the Hit handler ran its boost on a living holder (raised, or already +6)


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no volatileStatus field): vocabulary moves and types only."""
    moves = metadata["vocabulary"]["moves"]
    types = metadata["vocabulary"]["types"]
    return PowerMarkerTable(
        jnp.asarray([USER_VOLATILE_MOVES.get(name, 0) for name in moves], jnp.uint32),
        jnp.asarray([name in RAGE_MOVES for name in moves], bool),
        jnp.asarray([name == CHARGE_MOVE for name in moves], bool),
        jnp.asarray(types.index("electric"), jnp.int32),
        jnp.asarray(types.index("fire"), jnp.int32))


def _has(volatile, bit):
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(bit)) != 0


def _clear(volatile, bit, where):
    v = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(where, v & jnp.uint32(~bit & 0xffffffff), v)


def set_user_volatile(table, volatile, move, *, eligible):
    """Charge / Mud Sport / Water Sport give their user its volatile.

    `volatile` [B] uint32: the user's mask. `eligible` [B] bool: the move executes and reaches its effect (the step's
    `acts` for the user's own move; the three have accuracy true and no protect flag, and target the user, so nothing
    else can stop them in singles). Charge already up: onRestart, success, mask unchanged. A Sport already up: fails.
    """
    bit = table.sets[move]
    mine = jnp.asarray(eligible, bool) & (bit != 0)
    v = jnp.asarray(volatile, jnp.uint32)
    present = (v & bit) != 0
    restartable = table.is_charge[move]
    started = mine & ~present
    return SetResult(jnp.where(started, v | bit, v), started, mine & present & restartable,
                     mine & present & ~restartable)


def set_rage(table, volatile, move, *, landed):
    """Rage's self.volatileStatus: the user gets RAGE.

    `landed` [B] bool: the Rage hit reached spreadMoveHit's self step with its target not `false`: it passed accuracy,
    Protect and the immunity checks (a Substitute-absorbed hit and a KO'ing hit included) and the user is alive. Rage
    was cleared at this move's BeforeMove (clear_before_move), so the volatile is always absent here.
    """
    on = jnp.asarray(landed, bool) & table.rage[move]
    v = jnp.asarray(volatile, jnp.uint32)
    return SetResult(jnp.where(on, v | jnp.uint32(RAGE), v), on & ~_has(v, RAGE), jnp.zeros_like(on),
                     jnp.zeros_like(on))


def clear_before_move(volatile, *, attempted):
    """Rage's onBeforeMove (priority 100, before every other BeforeMove handler) removes it.

    `attempted` [B] bool: the holder's runMove reached BeforeMove this action, whatever follows (sleep, freeze,
    paralysis, flinch, confusion, Truant, recharge included). That is the mask at which the step already ends Destiny
    Bond (gpu_engine/transition.py:1098, `eligible` before the recharge turn is removed).
    """
    on = jnp.asarray(attempted, bool) & _has(volatile, RAGE)
    return Cleared(_clear(volatile, RAGE, on), on)


def clear_after_move(table, volatile, move, *, after_move, aborted):
    """Charge's onAfterMove / onMoveAborted (Gen 8 rule, inherited by Gen 3): removed unless the move is Charge.

    `after_move` [B] bool: runMove reached AfterMove (passed BeforeMove and PP: a miss, a failure or a Solar Beam
    charge turn included; the step's `caller_acts`). `aborted` [B] bool: BeforeMove stopped the move (MoveAborted:
    full paralysis, sleep, freeze, flinch, a confusion self-hit, Truant, a recharge turn). `move` [B]: the move the
    event names: the active move at AfterMove (for a called move, INFERRED the called move: runMove reads
    battle.activeMove, sim/battle-actions.ts:367), the chosen move at MoveAborted. Neither flag is set for the no-PP
    return, which runs neither event, so Charge survives it. A Focus Punch that lost its focus fails at onTry inside
    useMove (data/mods/gen4/moves.ts:527-533), so `after_move` IS set for it and Charge is cleared.

    Contract (W14): `move` is the move ACTUALLY executed (reaching useMove / AfterMove), never the engine's selected
    candidate of a Sleep Talk that failed to call anything (transition.py assigns the selected move even when it cannot
    execute): a failed Sleep Talk names Sleep Talk itself. An intercepted (switch-time) Pursuit is NOT a runMove in
    Gen 3: the gen3 override runs it through useMove (data/mods/gen3/moves.ts:513-519) and cancels the queued move
    (:494), so it runs neither AfterMove nor MoveAborted; both flags are False for it and it does NOT clear Charge.
    """
    on = ((jnp.asarray(after_move, bool) | jnp.asarray(aborted, bool)) & ~table.is_charge[move]
          & _has(volatile, CHARGE))
    return Cleared(_clear(volatile, CHARGE, on), on)


def chain(previous_q, next_q):
    """sim/battle.ts:2362: one chainModify step on Q12 factors."""
    return (jnp.asarray(previous_q, jnp.int32) * jnp.asarray(next_q, jnp.int32) + 2048) >> 12


def base_power_q(table, move_type, *, attacker_volatile, foe_volatile, foe_hp, previous_q=IDENTITY_Q):
    """[B] int32 Q12: these volatiles' BasePower handlers chained onto `previous_q`.

    `move_type` [B]: the resolved move type (Hidden Power's own, Struggle's ??? as 0). The attacker's Charge doubles
    Electric (its own onBasePower). Mud Sport / Water Sport on ANY living active halve Electric / Fire: the attacker
    (alive, it is moving) and the foe active when `foe_hp` > 0. Handler order: Charge (priority 9), then the Sports
    (priority 3; attacker's then foe's, an exact product either way). Fixed-damage, OHKO and typeless moves never reach
    BasePower with a matching type, so they are unaffected.
    """
    typ = jnp.asarray(move_type, jnp.int32)
    electric = typ == table.electric_type
    fire = typ == table.fire_type
    foe_alive = jnp.asarray(foe_hp) > 0
    q = jnp.broadcast_to(jnp.asarray(previous_q, jnp.int32), typ.shape)
    q = jnp.where(electric & _has(attacker_volatile, CHARGE), chain(q, CHARGE_Q), q)
    for holder, alive in ((attacker_volatile, jnp.ones_like(foe_alive)), (foe_volatile, foe_alive)):
        halves = alive & ((electric & _has(holder, MUD_SPORT)) | (fire & _has(holder, WATER_SPORT)))
        q = jnp.where(halves, chain(q, SPORT_Q), q)
    return q


def apply_base_power(power, q):
    """runEvent's single modify of the chained factor (sim/battle.ts:949), as mechanics.modify(power, q, 4096).

    The step must instead fold `q` into the existing BasePower chain (combat.base_power) so the event is applied once;
    this helper is the stand-alone form (and the value when no other handler applies).

    Contract (W14): where the engine's BasePower chain exists (pinch abilities, Thick Fat: gpu_engine/combat.py), pass
    that chain's factor as `previous_q` to base_power_q (or chain these factors into it) and apply ONE combined
    rounding there. Never call apply_base_power in addition to that chain: two roundings can differ on odd base
    powers.
    """
    return m.modify(power, q, 4096)


def rage_hit(volatile, atk_stage, *, hit, holder_hp):
    """The Rage holder's Hit handler for ONE hit of another mon's non-Status move.

    `hit` [B] bool: that hit reached runMoveEffects on the holder: source is the other active, the move's Gen 3
    category is not Status, and no Substitute absorbed it. `holder_hp` [B]: the holder's HP after that hit's damage
    (boost returns 0 for a fainted holder). Call once per hit (multi-hit moves raise once per hit). Atk +1, capped at
    +6 (at +6 the handler runs but nothing rises).
    """
    stage = jnp.asarray(atk_stage, jnp.int32)
    triggered = jnp.asarray(hit, bool) & _has(volatile, RAGE) & (jnp.asarray(holder_hp) > 0)
    raised = triggered & (stage < MAX_STAGE)
    return RageHit(jnp.where(raised, stage + 1, stage), raised, triggered)


def clear_all(volatile, *, where):
    """Switch-out / faint: clearVolatile empties every volatile (docs/gen3/g07_volatile_bits.md 1.1 rule 2).
    entry.depart already zeroes the whole mask; this is the explicit form for the faint block."""
    return _clear(volatile, ALL_BITS, where)
