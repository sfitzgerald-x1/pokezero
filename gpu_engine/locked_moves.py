"""Gen 3 locked moves: the Thrash family (Thrash, Outrage, Petal Dance), the Rollout family (Rollout, Ice Ball),
Uproar and Bide, plus Defense Curl's volatile (which doubles Rollout and Ice Ball).

Module only (Gen 3 batch M03-mod): a table builder and pure lane functions. Nothing here is called by the step yet;
the wire batch (W06) adds the state leaves and calls these functions at the sites listed in each docstring.

State (docs/gen3/g02_locked_moves.md section 2; names fixed by docs/gen3/g07_volatile_bits.md 1.2). Every function
takes and returns the ACTIVE mon's values as [B] arrays (the step's `_active` / `_set_active` convention), bundled in
`Lock`:
- locked_move: move id under lockedmove, rollout, iceball, uproar or bide; 0 = none (one lock per mon);
- locked_counter: that volatile's `duration`;
- locked_aux: lockedmove `trueDuration`, or rollout/iceball `hitCount` (== `contactHitCount` in Gen 3); 0 otherwise;
- bide_damage: bide `totalDamage`;
- bide_source: bide `lastDamageSource` as an opposing party index, BIDE_SOURCE_SELF for the holder itself
  (a confusion self-hit, see `bide_accumulate`), or BIDE_SOURCE_NONE (-1).
Defense Curl is volatile bit 11 (DEFENSE_CURL, g07 1.1).

Simulator (Showdown 24c80eef; Gen 3 view = data/mods/gen3 over gen4..gen8 and data/):
- lockedmove condition data/conditions.ts:253-286 (gen4 removes onAfterMove, data/mods/gen4/conditions.ts:115-118):
  duration 2; onStart trueDuration = random(2,4); onRestart duration = 2 if trueDuration >= 2; onResidual: asleep ->
  delete (no onEnd), then trueDuration--; onEnd: confusion if trueDuration <= 1.
- Residual ticks (sim/battle.ts:530-538): the duration falls FIRST; at 0 the End callback runs and the handler's
  onResidual is skipped; otherwise onResidual runs.
- `self` volatiles apply only to targets that were not missed/blocked (sim/battle-actions.ts:1157, 1381-1392): a hit,
  a Substitute hit (targets[i] = null, not false, :1123-1125) and a KO all count.
- Locked turns deduct no PP (sim/battle-actions.ts:336-347). The request offers only the locked move and traps
  (sim/pokemon.ts:965-1006).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


KIND_NONE = 0
KIND_LOCKEDMOVE = 1  # data/conditions.ts:253 lockedmove (Thrash, Outrage, Petal Dance self.volatileStatus)
KIND_ROLLOUT = 2     # data/moves.ts:15414-15427 rollout / :9289-9302 iceball (move-own conditions, same code)
KIND_UPROAR = 3      # data/moves.ts:20238-20270 uproar
KIND_BIDE = 4        # data/moves.ts:1279-1332 bide

LOCK_KIND = {
    # self: {volatileStatus: 'lockedmove'}: data/moves.ts:19389-19391 (Thrash), :13096-13098 (Outrage),
    # :13305-13307 (Petal Dance); no Gen 3-8 mod entry changes `self`.
    "thrash": KIND_LOCKEDMOVE, "outrage": KIND_LOCKEDMOVE, "petaldance": KIND_LOCKEDMOVE,
    # onModifyMove addVolatile(own id), onLockMove own id: data/moves.ts:15396-15400,15416 / :9270-9274,9291.
    "rollout": KIND_ROLLOUT, "iceball": KIND_ROLLOUT,
    # self: {volatileStatus: 'uproar'}: data/moves.ts:20226-20228; onLockMove :20259.
    "uproar": KIND_UPROAR,
    # volatileStatus 'bide', onLockMove 'bide': data/moves.ts:1274,1281.
    "bide": KIND_BIDE,
}

# data/conditions.ts:256 `duration: 2`; :270 onRestart sets duration 2.
LOCKEDMOVE_DURATION = 2
# data/conditions.ts:265 `trueDuration = this.random(2, 4)`: 2 or 3.
TRUE_DURATION_MIN = 2
# data/moves.ts:15381-15383 / :9254-9256: duration = 2 while hitCount < 5.
ROLLOUT_MAX_HITS = 5
ROLLOUT_DURATION = 2
# data/moves.ts:15415 / :9290 condition `duration: 1` at onModifyMove.
ROLLOUT_START_DURATION = 1
# data/mods/gen3/moves.ts:647-649 durationCallback random(2, 6): 2..5.
UPROAR_DURATION_MIN = 2
# data/moves.ts:1280 `duration: 3`.
BIDE_DURATION = 3
# data/mods/gen3/moves.ts:88 `damage: this.effectState.totalDamage * 2`.
BIDE_MULTIPLIER = 2
BIDE_SOURCE_NONE = -1
BIDE_SOURCE_SELF = 6  # outside the opposing party indices 0..5; see bide_accumulate
# docs/gen3/g07_volatile_bits.md 1.1 bit 11 (defensecurl, noCopy data/moves.ts:3442).
DEFENSE_CURL = 2048
# data/moves.ts:3437-3439 boosts {def: 1}; stage order Atk,Def,SpA,SpD,Spe,Acc,Eva (gpu_engine/state.py:62).
DEFENSE_CURL_BOOSTS = (0, 1, 0, 0, 0, 0, 0)


class LockTable(NamedTuple):
    kind: jax.Array          # [M] int32, LOCK_KIND by move id (KIND_NONE for every other move)
    defense_curl: jax.Array  # [M] bool, the move sets volatile defensecurl (data/moves.ts:3440)


class Lock(NamedTuple):
    locked_move: jax.Array     # [B] int32
    locked_counter: jax.Array  # [B] int32
    locked_aux: jax.Array      # [B] int32
    bide_damage: jax.Array     # [B] int32
    bide_source: jax.Array     # [B] int32


class Residual(NamedTuple):
    ended: jax.Array    # [B] bool, the duration reached 0 and onEnd ran (-end lines; lockedmove fatigue check)
    removed: jax.Array  # [B] bool, the lock is gone after this pass (ended, or deleted without onEnd)
    fatigue: jax.Array  # [B] bool, lockedmove onEnd with trueDuration <= 1: addVolatile('confusion') is attempted
    upkeep: jax.Array   # [B] bool, Uproar's onResidual ran: -start|X|Uproar|[upkeep]


class BideTurn(NamedTuple):
    aborted: jax.Array   # [B] bool, BeforeMove stopped the holder: onMoveAborted removes Bide (data/moves.ts:1326-1328)
    charging: jax.Array  # [B] bool, -activate|X|move: Bide; the move ends before PP (beforeMoveCallback)
    fail: jax.Array      # [B] bool, release turn with no damage or no source: -end, -fail
    release: jax.Array   # [B] bool, release turn: tryMoveHit with fixed damage `damage`
    damage: jax.Array    # [B] int32, 2 x totalDamage on release lanes, else 0
    at_self: jax.Array   # [B] bool, the release targets the holder (lastDamageSource is itself)


def _i32(value):
    return jnp.asarray(value, jnp.int32)


def _b(value):
    return jnp.asarray(value, bool)


def from_metadata(metadata):
    """Name-keyed rows over the vocabulary's move list (index 0 is the empty move)."""
    names = metadata["vocabulary"]["moves"]
    return LockTable(jnp.asarray([LOCK_KIND.get(name, KIND_NONE) for name in names], jnp.int32),
                     jnp.asarray([name == "defensecurl" for name in names], bool))


def empty_lock(shape):
    """No lock: zeros, bide_source -1 (the defaults of g07 1.2)."""
    zero = jnp.zeros(shape, jnp.int32)
    return Lock(zero, zero, zero, zero, jnp.full(shape, BIDE_SOURCE_NONE, jnp.int32))


def clear(lock, mask):
    """Remove the lock on `mask` lanes (switch-out clearVolatile, faint, onEnd, delete)."""
    mask = _b(mask)
    zero = lambda v: jnp.where(mask, 0, _i32(v))
    return Lock(zero(lock.locked_move), zero(lock.locked_counter), zero(lock.locked_aux), zero(lock.bide_damage),
                jnp.where(mask, BIDE_SOURCE_NONE, _i32(lock.bide_source)))


def kind(table, lock):
    """[B] int32 kind of the current lock (KIND_NONE when unlocked: vocabulary row 0 is the empty move)."""
    return jnp.where(_i32(lock.locked_move) > 0, table.kind[_i32(lock.locked_move)], KIND_NONE)


# ------------------------------------------------------------------------------------------------- request and PP

def request_slots(locked_move, move_ids):
    """([..., 4] bool, [...] bool): the only usable slot(s) of a locked active, and whether it is locked.

    getLockedMove -> getMoves(lockedMove) offers only the slot whose id is the locked move, else the move by name
    (sim/pokemon.ts:994-1005); the side is trapped (:965-969). Like the Solar Beam lock (gpu_engine/state.py:194-199)
    this ignores PP, Disable, Choice and Encore, and falls back to slot 0 when the move is not in the moveset.
    """
    locked = _i32(locked_move)
    slots = _i32(move_ids) == locked[..., None]
    slots = slots.at[..., 0].set(slots[..., 0] | ~jnp.any(slots, axis=-1))
    held = locked > 0
    return slots & held[..., None], held


def pp_exempt(locked_move):
    """[B] bool: runMove deducts no PP while getLockedMove() is set (sim/battle-actions.ts:336-347). Evaluated after
    BeforeMove, before the deduction: the first Thrash/Rollout/Uproar/Bide turn pays, every locked turn does not, and
    a locked move at 0 PP still runs (the step's `old_pp > 0` gate must also accept these lanes)."""
    return _i32(locked_move) > 0


# ----------------------------------------------------------------------------------------- Rollout and Ice Ball

def modify_move(table, move, lock, *, acts, asleep, has_target):
    """Rollout / Ice Ball onModifyMove (data/moves.ts:15396-15400, :9270-9274): with no volatile, a user that is not
    asleep and a target, add the volatile (duration 1, hitCount 0). Runs in useMoveInner's ModifyMove
    (data/mods/gen3/scripts.ts:163), i.e. after BeforeMove and PP, before accuracy, so a miss still leaves the
    duration-1 volatile, which ends at this turn's residual.
    """
    start = (_b(acts) & (table.kind[move] == KIND_ROLLOUT) & (_i32(lock.locked_move) == 0) & ~_b(asleep)
             & _b(has_target))
    return lock._replace(locked_move=jnp.where(start, move, _i32(lock.locked_move)),
                         locked_counter=jnp.where(start, ROLLOUT_START_DURATION, _i32(lock.locked_counter)),
                         locked_aux=jnp.where(start, 0, _i32(lock.locked_aux)))


def rollout_base_power(table, move, lock, *, power, asleep, defense_curl, eligible):
    """(power [B] int32, lock): Rollout / Ice Ball basePowerCallback (data/moves.ts:15372-15390, :9245-9263).

    bp = basePower x 2^contactHitCount when hitCount > 0; then, with the volatile and the user not asleep,
    hitCount++ and duration = 2 while hitCount < 5; then x2 under defensecurl. `eligible` = getDamage runs for this
    move (the hit passed accuracy, Protect and immunity; a Substitute hit counts). Consecutive hits: 30, 60, 120,
    240, 480 (x2 after Defense Curl); after the 5th hit the duration stays 1 and the lock ends at the residual.
    Other moves keep `power`.
    """
    rollout = _b(eligible) & (table.kind[move] == KIND_ROLLOUT)
    has = _i32(lock.locked_move) == move
    aux = _i32(lock.locked_aux)
    base = _i32(power)
    bp = jnp.where(has & (aux > 0), base * jnp.left_shift(1, jnp.clip(aux, 0, 15)), base)
    step = rollout & has & ~_b(asleep)
    hits = aux + 1
    counter = jnp.where(step & (hits < ROLLOUT_MAX_HITS), ROLLOUT_DURATION, _i32(lock.locked_counter))
    bp = jnp.where(_b(defense_curl), bp * 2, bp)
    lock = lock._replace(locked_aux=jnp.where(step, hits, aux), locked_counter=counter)
    return jnp.where(rollout, bp, base), lock


# ---------------------------------------------------------------------------------- self volatiles after a hit

def after_hit(table, move, lock, *, landed, true_roll, uproar_roll):
    """The `self.volatileStatus` of the Thrash family and Uproar, on lanes where the move landed.

    `landed` = the move hit its target (a Substitute hit and a KO included; not a miss, Protect, an immunity or a
    `-notarget`): selfDrops skips targets that are `false` (sim/battle-actions.ts:1157, 1381-1392). This is the gate
    the step already uses for Hyper Beam's mustrecharge (`acts & hit & ~immune`).
    - lockedmove absent: onStart, duration 2, trueDuration = 2 + (true_roll & 1) (data/conditions.ts:256,264-267);
      true_roll is the user's draws[s][7], bound 4 (docs/gen3/g01_multi_hit.md 3.3).
    - lockedmove present: onRestart, duration = 2 when trueDuration >= 2 (data/conditions.ts:268-272).
    - Uproar absent: duration = 2 + uproar_roll (data/mods/gen3/moves.ts:647-649); uproar_roll is draws[s][7].
      Present: addVolatile without onRestart changes nothing.
    """
    move_kind = table.kind[move]
    landed = _b(landed)
    current = kind(table, lock)
    thrash = landed & (move_kind == KIND_LOCKEDMOVE)
    fresh = thrash & (_i32(lock.locked_move) == 0)
    restart = thrash & (current == KIND_LOCKEDMOVE) & (_i32(lock.locked_aux) >= TRUE_DURATION_MIN)
    uproar = landed & (move_kind == KIND_UPROAR) & (_i32(lock.locked_move) == 0)
    counter = jnp.where(fresh | restart, LOCKEDMOVE_DURATION, _i32(lock.locked_counter))
    counter = jnp.where(uproar, UPROAR_DURATION_MIN + _i32(uproar_roll), counter)
    aux = jnp.where(fresh, TRUE_DURATION_MIN + (_i32(true_roll) & 1), _i32(lock.locked_aux))
    aux = jnp.where(uproar, 0, aux)
    return lock._replace(locked_move=jnp.where(fresh | uproar, move, _i32(lock.locked_move)),
                         locked_counter=counter, locked_aux=aux)


def protect_blocked(table, lock, *, blocked):
    """Protect/Detect blocking a lockedmove user: duration = 2 when trueDuration >= 2, trueDuration unchanged
    (data/mods/gen4/moves.ts:1045-1056, inherited by Gen 3; Detect uses the same 'protect' volatile). The first
    Thrash turn has no lockedmove yet, so nothing changes there."""
    reset = _b(blocked) & (kind(table, lock) == KIND_LOCKEDMOVE) & (_i32(lock.locked_aux) >= TRUE_DURATION_MIN)
    return lock._replace(locked_counter=jnp.where(reset, LOCKEDMOVE_DURATION, _i32(lock.locked_counter)))


# ------------------------------------------------------------------------------------------------------ residual

def _tick(table, lock, kinds, eligible):
    current = kind(table, lock)
    held = _b(eligible) & (_i32(lock.locked_move) > 0) & jnp.isin(current, jnp.asarray(kinds, jnp.int32))
    counter = _i32(lock.locked_counter) - 1
    ended = held & (counter <= 0)
    return current, held, ended, held & ~ended, jnp.where(held, counter, _i32(lock.locked_counter))


def tail_residual(table, lock, *, eligible, asleep, used_struggle):
    """(lock, Residual) for lockedmove, rollout, iceball and bide: no onResidualOrder, so they run after every
    numbered handler, where the step ticks mustrecharge (gpu_engine/transition.py:3126-3132).

    `eligible` = the Residual event runs for this living holder. The duration falls first; at 0 onEnd runs
    (sim/battle.ts:530-538): lockedmove confusion when trueDuration <= 1 (data/conditions.ts:278-281; checked even if
    the holder is asleep, because onResidual is skipped); Bide and Rollout end silently. Otherwise onResidual:
    lockedmove deletes itself without onEnd when the holder is asleep, then trueDuration-- (data/conditions.ts:
    257-263); Rollout / Ice Ball delete themselves when the last move was Struggle (data/moves.ts:15421-15426,
    :9296-9301); Bide has no handler (its duration alone is ticked).
    """
    current, held, ended, alive, counter = _tick(table, lock, (KIND_LOCKEDMOVE, KIND_ROLLOUT, KIND_BIDE), eligible)
    thrash = current == KIND_LOCKEDMOVE
    fatigue = ended & thrash & (_i32(lock.locked_aux) <= 1)
    deleted = alive & ((thrash & _b(asleep)) | ((current == KIND_ROLLOUT) & _b(used_struggle)))
    aux = jnp.where(alive & thrash, _i32(lock.locked_aux) - 1, _i32(lock.locked_aux))
    removed = ended | deleted
    lock = clear(lock._replace(locked_counter=counter, locked_aux=aux), removed)
    return lock, Residual(ended, removed, fatigue, jnp.zeros_like(ended))


def uproar_residual(table, lock, *, eligible, used_struggle):
    """(lock, Residual) for Uproar at residual order 10, subOrder 11 (data/mods/gen4/moves.ts:1487-1488).

    The duration falls first; at 0 onEnd prints -end|X|Uproar. Otherwise onResidual: the volatile is deleted when
    the last move was Struggle, and -start|X|Uproar|[upkeep] is printed in either case (data/moves.ts:20243-20253:
    no return after the delete).
    """
    _, held, ended, alive, counter = _tick(table, lock, (KIND_UPROAR,), eligible)
    deleted = alive & _b(used_struggle)
    removed = ended | deleted
    lock = clear(lock._replace(locked_counter=counter), removed)
    return lock, Residual(ended, removed, jnp.zeros_like(ended), alive)


def fatigue_confusion(fatigue, confusion_counter, *, own_tempo, roll):
    """[B] int32 confusion counter after lockedmove's onEnd addVolatile('confusion') (data/conditions.ts:280).

    It fails on an already confused holder (confusion has no onRestart) and on Own Tempo (onTryAddVolatile returns
    null, data/abilities.ts:3151-3153). Duration random(2,6) = 2 + roll (data/conditions.ts:173-174), roll being the
    holder's draws[s][7] of its last locked turn (g02 2, "Chance").
    """
    counter = _i32(confusion_counter)
    starts = _b(fatigue) & ~_b(own_tempo) & (counter == 0)
    return jnp.where(starts, 2 + _i32(roll), counter)


# ---------------------------------------------------------------------------------------------------------- Uproar

def uproar_wakes(table, move, *, landed):
    """[B] bool: Uproar's onTryHit wakes every sleeping active, both sides (data/moves.ts:20229-20237). The move's
    own TryHit is a singleEvent inside moveHit (sim/battle-actions.ts:1104-1106), after the accuracy roll, Protect
    and the natural-immunity return (data/mods/gen3/scripts.ts:386-410), and before the Substitute check: so the
    gate is the same `landed` as `after_hit`. The caller cures SLP on both actives on these lanes."""
    return _b(landed) & (table.kind[move] == KIND_UPROAR)


def sleep_blocked(table, active_locked_moves):
    """[B] bool from [B,2]: some active holds uproar, so every sleep set fails (onAnySetStatus returns null for slp,
    data/moves.ts:20260-20269): sleep moves, Yawn's end, Rest, Effect Spore and the holder itself."""
    moves = _i32(active_locked_moves)
    return jnp.any((moves > 0) & (table.kind[moves] == KIND_UPROAR), axis=-1)


# ------------------------------------------------------------------------------------------------------------ Bide

def bide_start(table, move, lock, *, landed):
    """Bide's volatileStatus on lanes where it landed (target self; Gen 3 accuracy 100, data/mods/gen3/moves.ts:59):
    duration 3, totalDamage 0 (data/moves.ts:1280-1285)."""
    start = _b(landed) & (table.kind[move] == KIND_BIDE) & (_i32(lock.locked_move) == 0)
    return Lock(jnp.where(start, move, _i32(lock.locked_move)),
                jnp.where(start, BIDE_DURATION, _i32(lock.locked_counter)),
                jnp.where(start, 0, _i32(lock.locked_aux)),
                jnp.where(start, 0, _i32(lock.bide_damage)),
                jnp.where(start, BIDE_SOURCE_NONE, _i32(lock.bide_source)))


def bide_accumulate(table, lock, *, damage, source, landed):
    """Bide's onDamage (priority -101, data/moves.ts:1286-1291): every Damage event on the holder whose effect is a
    Move and that has a source adds the damage and records the source.

    `damage` is the amount the Damage event carries after higher-priority handlers (Endure) and before
    target.damage() clamps it to HP (sim/battle.ts:2155, 2171). `source` is the attacker's party index, or
    BIDE_SOURCE_SELF for a confusion self-hit: Gen 3 confusion calls this.damage(damage, pokemon, pokemon,
    {effectType: 'Move'}) (data/mods/gen4/conditions.ts:79-83), so it counts and makes the holder the source.
    Substitute damage, recoil (effect 'recoil'), weather, status and Struggle recoil do not reach this handler.
    """
    holder = _b(landed) & (kind(table, lock) == KIND_BIDE)
    return lock._replace(bide_damage=jnp.where(holder, _i32(lock.bide_damage) + _i32(damage), _i32(lock.bide_damage)),
                         bide_source=jnp.where(holder, _i32(source), _i32(lock.bide_source)))


def bide_before_move(table, lock, *, eligible, can_act):
    """(lock, BideTurn) at the holder's BeforeMove (`eligible` = its move action runs; `can_act` = sleep, freeze,
    paralysis, flinch, confusion, attraction and Truant all passed, as the step's m.before_move reports).

    - BeforeMove stopped it: onMoveAborted removes Bide (data/moves.ts:1326-1328; Gen 3 removes only
      onAfterSetStatus, data/mods/gen3/moves.ts:63, so sleep stops Bide through this path, not by itself).
    - duration != 1: -activate; beforeMoveCallback returns true, so the move ends before PP (data/moves.ts:1276-1278,
      sim/battle-actions.ts:328-334).
    - duration == 1 (data/mods/gen3/moves.ts:64-98): -end; fails with no totalDamage or no source; else tryMoveHit
      with a Physical Normal move, damage 2 x totalDamage, accuracy 100 (stages and ModifyAccuracy apply), no
      ignoreImmunity (a Ghost is immune), flags contact+protect. An inactive source is replaced by a random foe
      (singles: the foe active), so the target is the foe active unless the source is the holder itself. Bide is
      removed either way.
    """
    holder = _b(eligible) & (kind(table, lock) == KIND_BIDE)
    acting = holder & _b(can_act)
    aborted = holder & ~_b(can_act)
    final = acting & (_i32(lock.locked_counter) == 1)
    charging = acting & ~final
    fail = final & ((_i32(lock.bide_damage) == 0) | (_i32(lock.bide_source) == BIDE_SOURCE_NONE))
    release = final & ~fail
    damage = jnp.where(release, BIDE_MULTIPLIER * _i32(lock.bide_damage), 0)
    at_self = release & (_i32(lock.bide_source) == BIDE_SOURCE_SELF)
    return clear(lock, aborted | final), BideTurn(aborted, charging, fail, release, damage, at_self)


# ---------------------------------------------------------------------------------------------------- Defense Curl

def set_defense_curl(table, move, volatile, *, acts):
    """[B] uint32: Defense Curl adds volatile defensecurl whenever it executes (target self, accuracy true); a second
    use restarts it to no effect (onRestart returns null, data/moves.ts:3441-3444). Its Def +1 is the ordinary self
    boost row DEFENSE_CURL_BOOSTS (data/moves.ts:3437-3439), owned by gpu_engine/effects.py."""
    vol = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(_b(acts) & table.defense_curl[move], vol | jnp.uint32(DEFENSE_CURL), vol)


def defense_curl_active(volatile):
    """[B] bool: volatiles['defensecurl'] is set (Rollout / Ice Ball doubling, data/moves.ts:15385-15387)."""
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(DEFENSE_CURL)) != 0
