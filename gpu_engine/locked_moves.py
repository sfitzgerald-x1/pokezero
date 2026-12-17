"""Gen 3 locked moves: the Thrash family (Thrash, Outrage, Petal Dance), the Rollout family (Rollout, Ice Ball),
Uproar and Bide, plus Defense Curl's volatile (which doubles Rollout and Ice Ball).

Module only (Gen 3 batch M03-mod, amended by M03-amend and M03-amend2): a table builder and pure lane functions. Nothing here is
called by the step yet; the wire batch (W06) adds the state leaves and calls these functions at the sites listed in
each docstring.

Concurrent locks (M03-amend item 1). Showdown keys volatiles independently: lockedmove, rollout, iceball, uproar and
bide are five separate `pokemon.volatiles` entries, and more than one can be present at once. Reachable sequence:
Metronome calls Uproar (uproar volatile); a slower foe Encores Metronome (Gen 3 Metronome has no `failencore`,
data/mods/gen4/moves.ts:859-861, and lastMove is Metronome, sim/pokemon.ts:925-935); next turn the forced Uproar is
overridden back to Metronome by Encore's OverrideAction (sim/battle-actions.ts:284-292, data/moves.ts:4760-4762);
Metronome calls Rollout (onModifyMove adds 'rollout', data/moves.ts:15396-15398) or Thrash (self 'lockedmove',
data/moves.ts:19389-19391); the uproar volatile is untouched (addVolatile only writes its own key,
sim/pokemon.ts:2006-2031). So every lock kind has its own slot here (SLOT_*), never a single shared lock.

Which lock decides the forced move: getLockedMove() is priorityEvent('LockMove') (sim/pokemon.ts:970-973), i.e.
runEvent with fastExit (sim/battle.ts:960-965). Its handlers are sorted by compareRedirectOrder (sim/battle.ts:808-809,
428-434): priority (no onLockMovePriority exists in data/), then the holder's speed (the same holder for all of them);
the sort is stable, so they stay in findPokemonEventHandlers order, which walks `pokemon.volatiles` in key insertion
order (sim/battle.ts:1131-1140; addVolatile appends the key, sim/pokemon.ts:2022). The first handler that returns a
value ends the event (sim/battle.ts:929-937). So the OLDEST present LockMove volatile decides. twoturnmove
(data/conditions.ts:317-319) and mustrecharge (:377) answer LockMove too; they are existing engine state
(charge_move / recharge_counter) and enter `locked_choice` through `external` with stamps from `take_stamp`.
Insertion order is kept as a per-slot stamp from a per-mon clock (`locked_stamp`, `lock_clock`).

State (docs/gen3/g02_locked_moves.md section 2; NEEDS ALLOCATION IN g07: the g07 1.2 leaves become per-slot and two
leaves are added). Every function takes and returns the ACTIVE mon's values, bundled in `Lock`; per-slot leaves are
[B, N_SLOTS], the rest [B]:
- locked_move [B,5]: the volatile's move id (lockedmove: its effectState.move, the Thrash-family move that started
  it; rollout/iceball/uproar/bide: that move); 0 = the volatile is absent;
- locked_counter [B,5]: that volatile's `duration`;
- locked_aux [B,5]: lockedmove `trueDuration`, rollout/iceball `hitCount` (== `contactHitCount` in Gen 3); 0 otherwise;
- locked_stamp [B,5]: insertion stamp (lock_clock value when the volatile was added); 0 when absent;
- lock_clock [B]: per-mon insertion clock, +1 per LockMove volatile added (including charge/recharge via take_stamp);
- bide_damage [B]: bide `totalDamage`;
- bide_source [B] int32: bide `lastDamageSource` (M03-amend2 domain): BIDE_SOURCE_NONE (-1) = no source; 0..5 = an
  opposing party index; BIDE_SOURCE_SELF (6) = the holder itself, which is always active while it holds Bide
  (switching out clears every lock volatile). Same leaf, same int32 dtype; only the value 6 is new. Any other value
  is never written. A self source is persisted by a Jump Kick / High Jump Kick crash survived on a non-final Bide
  turn (see `bide_crash`): the crash is `this.damage(..., source, source, move)` (data/mods/gen3/moves.ts:357-365,
  372-380), a Move effect with a source, so Bide's onDamage (data/moves.ts:1286-1291) stores the holder; it happens
  after BeforeMove, so MoveAborted does not run. Reachable under an Encore-overridden Metronome (Bide's own
  beforeMoveCallback, data/moves.ts:1276-1278, does not run for Metronome). A confusion self-hit is the other
  self-sourced Move damage; it is kept separate: it always aborts and removes Bide in the same BeforeMove (see
  `bide_self_hit`), so it never persists.
Defense Curl is volatile bit 11 (DEFENSE_CURL, g07 1.1). Defense Curl is Snatchable (flags.snatch,
data/moves.ts:3436) and its volatile is noCopy (:3442), so Baton Pass does not copy it.

WIRE CONTRACTS (binding on W06; the reviewer's requirements, M03 items 3 and 4):
- C1 Locked choice. The request offers ONE locked choice carrying the actual locked move identity: `locked_choice`
  .move (sim/pokemon.ts:994-1005 returns the first matching slot only, or the move by name; sim/side.ts:683-698
  queues that id). `request_slots` gives the first matching slot as a transport index only; slot 0 is a transport
  fallback, never the move to execute. The locked id is used BEFORE priority, target and Focus Punch preparation
  are decided (it is the queued move). At runMove a later Encore OverrideAction is respected: if Encore is present
  and its move differs from the locked id, the Encore move executes with the locked move's priority and a random
  target (sim/battle-actions.ts:282-291). transition.py's charge_move-only substitution must be replaced by
  `locked_choice` over all answerers (charge and recharge passed as `external`).
- C2 PP. While any LockMove volatile is present at the PP point (after BeforeMove), no PP is deducted, whatever move
  actually executes (an Encore-overridden Metronome included): `pp_exempt` (sim/battle-actions.ts:336-347).
- C3 Bide release is a BeforeMove event, not a normal move run: it happens inside Bide's onBeforeMove, which runs
  for ANY move the holder is about to run (an Encore-overridden Metronome included); it pays no further PP, uses
  ordinary accuracy / Protect / Ghost immunity / Substitute through tryMoveHit (data/mods/gen3/moves.ts:84-95;
  data/mods/gen3/scripts.ts:330-410), targets the recorded source: an opposing source hits the CURRENT foe active
  (an inactive source retargets, singles getRandomTarget = foe.active[0], sim/battle.ts:2542); a SELF source
  (BIDE_SOURCE_SELF) is active, so it is NOT replaced: the release hits the holder itself (BideTurn.self_target;
  see `bide_before_move` for what that hit does), and emits no ordinary AfterMoveSecondarySelf, ModifyMove
  item effects or Shell Bell. BeforeMove then returns false, so MoveAborted runs (other volatiles' onMoveAborted,
  e.g. twoturnmove, fire too; sim/battle-actions.ts:312-320).
- C4 Uproar wake: after a successful TryHit event (Protect, Soundproof) and the natural-immunity return
  (data/mods/gen3/scripts.ts:390-401), at the move's own singleEvent TryHit (sim/battle-actions.ts:1104-1106), and
  BEFORE the Substitute check and damage (:1115-1133). The wire cures SLP on both actives and clears Nightmare and
  sleep bookkeeping on wake.
- C5 Uproar sleep block at EVERY sleep setter while any active holds uproar (onAnySetStatus, data/moves.ts:
  20260-20269): sleep moves, Rest (setStatus, :14989), Yawn's end (trySetStatus, :21168), Effect Spore
  (trySetStatus, data/mods/gen3/abilities.ts:48-49) and the holder itself.
- C6 Duration draws. With concurrent locks one turn can have two lock-duration consumers (e.g. a Metronome-called
  Uproar start and an expiring lockedmove's fatigue confusion), so the shared draws[s][7] reuse of
  g01_multi_hit.md 3.3 is not sufficient: see g02 section 2 "Chance" (NEEDS ALLOCATION IN g01).

DESIGN RULING FOR THE WIRE BATCH (the module reviewer's, recorded here; NOT implemented in this module):
- P1-P3: the per-volatile slots and the insertion stamps are sound.
- Oldest-answerer order is confirmed (same-holder equality under compareRedirectOrder, stable collection order and
  fast exit: sim/battle.ts:428-433, 808-809, 929-937, 960-965, 1131-1140).
- Baton Pass copies the live non-noCopy locks with their ordering (stamps) and payload; the departing holder is
  cleared; Defense Curl (noCopy) is not copied (sim/pokemon.ts:1267-1288).
- The actual external recharge answer is preserved, even though LockedChoice.move = 0 is its transport form.
- P4: the lockedmove fatigue coordinate is an independent draw: salt 4358898, bound 4, in a named saved leaf
  `lock_fatigue_draws` [B,2], with the same suspension rules as the residual block; registered before W06.
  Actual simulator comparison remains required.

Simulator (Showdown 24c80eef; Gen 3 view = data/mods/gen3 over gen4..gen8 and data/):
- lockedmove condition data/conditions.ts:253-286 (gen4 removes onAfterMove, data/mods/gen4/conditions.ts:115-118):
  duration 2; onStart trueDuration = random(2,4); onRestart duration = 2 if trueDuration >= 2; onResidual: asleep ->
  delete (no onEnd), then trueDuration--; onEnd: confusion if trueDuration <= 1.
- Residual ticks (sim/battle.ts:530-538): the duration falls FIRST; at 0 the End callback runs and the handler's
  onResidual is skipped; otherwise onResidual runs.
- `self` volatiles apply only to targets that were not missed/blocked (sim/battle-actions.ts:1157, 1381-1392): a hit,
  a Substitute hit (targets[i] = null, not false, :1123-1125) and a KO all count.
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

# One slot per independently keyed volatile id ('rollout' and 'iceball' are different keys).
SLOT_NONE = -1
SLOT_LOCKEDMOVE = 0
SLOT_ROLLOUT = 1
SLOT_ICEBALL = 2
SLOT_UPROAR = 3
SLOT_BIDE = 4
N_SLOTS = 5
LOCK_SLOT = {"thrash": SLOT_LOCKEDMOVE, "outrage": SLOT_LOCKEDMOVE, "petaldance": SLOT_LOCKEDMOVE,
             "rollout": SLOT_ROLLOUT, "iceball": SLOT_ICEBALL, "uproar": SLOT_UPROAR, "bide": SLOT_BIDE}
# No onResidualOrder: lockedmove (data/conditions.ts:253-286), rollout/iceball (data/moves.ts:15414-15427,
# :9289-9302); bide has no onResidual but a duration, so fieldEvent still ticks it (sim/battle.ts:502-504, 1135).
TAIL_SLOTS = (SLOT_LOCKEDMOVE, SLOT_ROLLOUT, SLOT_ICEBALL, SLOT_BIDE)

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
# M03-amend2: the holder itself as lastDamageSource (a surviving kick crash); 0..5 stay opposing party indices.
BIDE_SOURCE_SELF = 6
# docs/gen3/g07_volatile_bits.md 1.1 bit 11 (defensecurl, noCopy data/moves.ts:3442).
DEFENSE_CURL = 2048
# data/moves.ts:3437-3439 boosts {def: 1}; stage order Atk,Def,SpA,SpD,Spe,Acc,Eva (gpu_engine/state.py:62).
DEFENSE_CURL_BOOSTS = (0, 1, 0, 0, 0, 0, 0)

_STAMP_MAX = 2 ** 31 - 1


class LockTable(NamedTuple):
    kind: jax.Array          # [M] int32, LOCK_KIND by move id (KIND_NONE for every other move)
    slot: jax.Array          # [M] int32, LOCK_SLOT by move id (SLOT_NONE for every other move)
    defense_curl: jax.Array  # [M] bool, the move sets volatile defensecurl (data/moves.ts:3440)


class Lock(NamedTuple):
    locked_move: jax.Array     # [B,5] int32
    locked_counter: jax.Array  # [B,5] int32
    locked_aux: jax.Array      # [B,5] int32
    locked_stamp: jax.Array    # [B,5] int32
    lock_clock: jax.Array      # [B] int32
    bide_damage: jax.Array     # [B] int32
    bide_source: jax.Array     # [B] int32


class LockedChoice(NamedTuple):
    move: jax.Array    # [B] int32, the move getLockedMove() returns (0 when unlocked, and for a 'recharge' answerer)
    held: jax.Array    # [B] bool, getLockedMove() is non-null: the side is trapped and offered only this choice
    source: jax.Array  # [B] int32, deciding answerer: SLOT_* 0..4, N_SLOTS + e for external e, SLOT_NONE


class Residual(NamedTuple):
    ended: jax.Array    # [B,5] bool, the duration reached 0 and onEnd ran (-end lines; lockedmove fatigue check)
    removed: jax.Array  # [B,5] bool, the volatile is gone after this pass (ended, or deleted without onEnd)
    fatigue: jax.Array  # [B] bool, lockedmove onEnd with trueDuration <= 1: addVolatile('confusion') is attempted
    upkeep: jax.Array   # [B] bool, Uproar's onResidual ran: -start|X|Uproar|[upkeep]


class BideTurn(NamedTuple):
    aborted: jax.Array     # [B] bool, an earlier BeforeMove handler stopped the holder: onMoveAborted removes Bide
    activate: jax.Array    # [B] bool, duration != 1: -activate|X|move: Bide (onBeforeMove returns undefined)
    stops_move: jax.Array  # [B] bool, activate and the executing move is Bide: beforeMoveCallback ends it before PP
    fail: jax.Array        # [B] bool, duration 1 with no damage or no source: -end, -fail; BeforeMove false
    release: jax.Array     # [B] bool, duration 1: tryMoveHit with fixed damage `damage`; BeforeMove false
    damage: jax.Array      # [B] int32, 2 x totalDamage on release lanes, else 0
    target: jax.Array      # [B] int32, release target: the opposing party index (current foe active), or
    #                        BIDE_SOURCE_SELF (6) for a self-target release; else -1
    retargeted: jax.Array  # [B] bool, opposing-source release lanes whose recorded source is no longer the foe active
    self_target: jax.Array  # [B] bool, release lanes whose source is the holder: tryMoveHit(holder, holder, ...)


def _i32(value):
    return jnp.asarray(value, jnp.int32)


def _b(value):
    return jnp.asarray(value, bool)


def _put(arr, s, mask, value):
    """arr[..., s] = value on `mask` lanes (static slot s)."""
    arr = _i32(arr)
    return arr.at[..., s].set(jnp.where(_b(mask), _i32(value), arr[..., s]))


def from_metadata(metadata):
    """Name-keyed rows over the vocabulary's move list (index 0 is the empty move)."""
    names = metadata["vocabulary"]["moves"]
    return LockTable(jnp.asarray([LOCK_KIND.get(name, KIND_NONE) for name in names], jnp.int32),
                     jnp.asarray([LOCK_SLOT.get(name, SLOT_NONE) for name in names], jnp.int32),
                     jnp.asarray([name == "defensecurl" for name in names], bool))


def empty_lock(shape):
    """No lock volatile: zeros, bide_source -1."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    slots = jnp.zeros(shape + (N_SLOTS,), jnp.int32)
    zero = jnp.zeros(shape, jnp.int32)
    return Lock(slots, slots, slots, slots, zero, zero, jnp.full(shape, BIDE_SOURCE_NONE, jnp.int32))


def present(lock):
    """[B,5] bool: which lock volatiles exist."""
    return _i32(lock.locked_move) > 0


def _remove(lock, removed):
    """Delete the volatiles marked in `removed` [B,5]; Bide's payload goes with the bide slot."""
    removed = _b(removed)
    zero = lambda v: jnp.where(removed, 0, _i32(v))
    bide = removed[..., SLOT_BIDE]
    return lock._replace(locked_move=zero(lock.locked_move), locked_counter=zero(lock.locked_counter),
                         locked_aux=zero(lock.locked_aux), locked_stamp=zero(lock.locked_stamp),
                         bide_damage=jnp.where(bide, 0, _i32(lock.bide_damage)),
                         bide_source=jnp.where(bide, BIDE_SOURCE_NONE, _i32(lock.bide_source)))


def _add(lock, s, mask, move, counter, aux):
    """addVolatile for slot s on `mask` lanes where it is absent (present: no onRestart, nothing changes)."""
    mask = _b(mask) & ~present(lock)[..., s]
    clock = _i32(lock.lock_clock) + mask.astype(jnp.int32)
    return lock._replace(locked_move=_put(lock.locked_move, s, mask, move),
                         locked_counter=_put(lock.locked_counter, s, mask, counter),
                         locked_aux=_put(lock.locked_aux, s, mask, aux),
                         locked_stamp=_put(lock.locked_stamp, s, mask, clock),
                         lock_clock=clock)


def clear(lock, mask):
    """Remove every lock volatile on `mask` lanes (switch-out clearVolatile, faint) and reset the clock."""
    mask = _b(mask)
    lock = _remove(lock, jnp.broadcast_to(mask[..., None], _i32(lock.locked_move).shape))
    return lock._replace(lock_clock=jnp.where(mask, 0, _i32(lock.lock_clock)))


def take_stamp(lock, mask):
    """(lock, stamp [B]): advance the clock for a LockMove volatile this module does not own (twoturnmove,
    mustrecharge) added on `mask` lanes; stamp is 0 elsewhere. The wire stores it beside charge_move / recharge."""
    mask = _b(mask)
    clock = _i32(lock.lock_clock) + mask.astype(jnp.int32)
    return lock._replace(lock_clock=clock), jnp.where(mask, clock, 0)


# ------------------------------------------------------------------------------------------- request, choice, PP

def locked_choice(lock, *, external=()):
    """LockedChoice: getLockedMove() over every present answerer; the OLDEST (smallest stamp) decides.

    `external` is a sequence of (present [B] bool, move [B] int32, stamp [B] int32) for LockMove answerers kept
    outside this module: twoturnmove (move = charge move, data/conditions.ts:317-319) and mustrecharge (move 0, the
    engine's 'recharge' pseudo-move, :377). See the module docstring for the ordering proof and contract C1.
    """
    pres, moves, stamps = present(lock), _i32(lock.locked_move), _i32(lock.locked_stamp)
    if external:
        lanes = pres.shape[:-1]
        pres = jnp.concatenate([pres] + [jnp.broadcast_to(_b(p), lanes)[..., None] for p, _, _ in external], -1)
        moves = jnp.concatenate([moves] + [jnp.broadcast_to(_i32(m), lanes)[..., None] for _, m, _ in external], -1)
        stamps = jnp.concatenate([stamps] + [jnp.broadcast_to(_i32(t), lanes)[..., None] for _, _, t in external],
                                 -1)
    key = jnp.where(pres, stamps, _STAMP_MAX)
    idx = jnp.argmin(key, axis=-1).astype(jnp.int32)
    held = jnp.any(pres, axis=-1)
    move = jnp.take_along_axis(moves, idx[..., None], axis=-1)[..., 0]
    return LockedChoice(jnp.where(held, move, 0), held, jnp.where(held, idx, SLOT_NONE))


def request_slots(locked_move, move_ids):
    """([..., 4] bool, [...] bool): the ONE transport slot of a locked active, and whether it is locked.

    `locked_move` is LockedChoice.move. getMoves(lockedMove) returns the FIRST slot whose id is the locked move, else
    the move by name (sim/pokemon.ts:994-1005); the side is trapped (:965-969). A duplicate later slot is not
    offered. When the move is not in the moveset, slot 0 is returned as a transport index only: the executed move is
    LockedChoice.move (contract C1). Like the Solar Beam lock (gpu_engine/state.py:194-199) this ignores PP,
    Disable, Choice and Encore.
    """
    locked = _i32(locked_move)
    match = _i32(move_ids) == locked[..., None]
    first = match & (jnp.cumsum(match.astype(jnp.int32), axis=-1) == 1)
    slots = first.at[..., 0].set(first[..., 0] | ~jnp.any(match, axis=-1))
    held = locked > 0
    return slots & held[..., None], held


def pp_exempt(lock):
    """[B] bool: runMove deducts no PP while getLockedMove() is set (sim/battle-actions.ts:336-347). Evaluated after
    BeforeMove, before the deduction, for whatever move executes (contract C2): the first Thrash/Rollout/Uproar/Bide
    turn pays (the volatile is added later), every turn with a lock volatile present does not, and a locked move at
    0 PP still runs (the step's `old_pp > 0` gate must also accept these lanes). The wire ORs in the existing
    charge/recharge answerers."""
    return jnp.any(present(lock), axis=-1)


# ----------------------------------------------------------------------------------------- Rollout and Ice Ball

def modify_move(table, move, lock, *, acts, asleep, has_target):
    """Rollout / Ice Ball onModifyMove (data/moves.ts:15396-15400, :9270-9274): with no volatile OF ITS OWN id, a user
    that is not asleep and a target, add it (duration 1, hitCount 0). Other lock volatiles do not prevent it.
    Runs in useMoveInner's ModifyMove (data/mods/gen3/scripts.ts:163), i.e. after BeforeMove and PP, before accuracy,
    so a miss still leaves the duration-1 volatile, which ends at this turn's residual.
    """
    move = _i32(move)
    base = _b(acts) & (table.kind[move] == KIND_ROLLOUT) & ~_b(asleep) & _b(has_target)
    for s in (SLOT_ROLLOUT, SLOT_ICEBALL):
        lock = _add(lock, s, base & (table.slot[move] == s), move, ROLLOUT_START_DURATION, 0)
    return lock


def rollout_base_power(table, move, lock, *, power, asleep, defense_curl, eligible):
    """(power [B] int32, lock): Rollout / Ice Ball basePowerCallback (data/moves.ts:15372-15390, :9245-9263) on the
    move's own volatile.

    bp = basePower x 2^contactHitCount when hitCount > 0; then, with the volatile and the user not asleep,
    hitCount++ and duration = 2 while hitCount < 5; then x2 under defensecurl. `eligible` = getDamage runs for this
    move (the hit passed accuracy, Protect and immunity; a Substitute hit counts). Consecutive hits: 30, 60, 120,
    240, 480 (x2 after Defense Curl); after the 5th hit the duration stays 1 and the lock ends at the residual.
    Other moves keep `power`.
    """
    move = _i32(move)
    is_roll = table.kind[move] == KIND_ROLLOUT
    rollout = _b(eligible) & is_roll
    own = jnp.arange(N_SLOTS) == jnp.clip(table.slot[move], 0, N_SLOTS - 1)[..., None]
    has = is_roll & jnp.any(own & present(lock), axis=-1)
    aux = jnp.sum(jnp.where(own, _i32(lock.locked_aux), 0), axis=-1)
    counter = jnp.sum(jnp.where(own, _i32(lock.locked_counter), 0), axis=-1)
    base = _i32(power)
    bp = jnp.where(has & (aux > 0), base * jnp.left_shift(1, jnp.clip(aux, 0, 15)), base)
    step = rollout & has & ~_b(asleep)
    hits = aux + 1
    counter = jnp.where(step & (hits < ROLLOUT_MAX_HITS), ROLLOUT_DURATION, counter)
    write = own & step[..., None]
    lock = lock._replace(locked_aux=jnp.where(write, hits[..., None], _i32(lock.locked_aux)),
                         locked_counter=jnp.where(write, counter[..., None], _i32(lock.locked_counter)))
    bp = jnp.where(_b(defense_curl), bp * 2, bp)
    return jnp.where(rollout, bp, base), lock


# ---------------------------------------------------------------------------------- self volatiles after a hit

def after_hit(table, move, lock, *, landed, true_roll, uproar_roll):
    """The `self.volatileStatus` of the Thrash family and Uproar, on lanes where the move landed, each on its own slot
    whatever other lock volatiles are present.

    `landed` = the move hit its target (a Substitute hit and a KO included; not a miss, Protect, an immunity or a
    `-notarget`): selfDrops skips targets that are `false` (sim/battle-actions.ts:1157, 1381-1392).
    - lockedmove absent: onStart, duration 2, trueDuration = 2 + (true_roll & 1), move = this move
      (data/conditions.ts:256,264-267).
    - lockedmove present: onRestart, duration = 2 when trueDuration >= 2 (data/conditions.ts:268-272); its move is
      NOT changed (onRestart does not touch effectState.move).
    - Uproar absent: duration = 2 + uproar_roll (data/mods/gen3/moves.ts:647-649). Present: addVolatile without
      onRestart changes nothing (sim/pokemon.ts:2006-2007).
    """
    move = _i32(move)
    move_kind = table.kind[move]
    landed = _b(landed)
    pres = present(lock)
    thrash = landed & (move_kind == KIND_LOCKEDMOVE)
    restart = thrash & pres[..., SLOT_LOCKEDMOVE] & (_i32(lock.locked_aux)[..., SLOT_LOCKEDMOVE] >= TRUE_DURATION_MIN)
    lock = lock._replace(locked_counter=_put(lock.locked_counter, SLOT_LOCKEDMOVE, restart, LOCKEDMOVE_DURATION))
    lock = _add(lock, SLOT_LOCKEDMOVE, thrash, move, LOCKEDMOVE_DURATION, TRUE_DURATION_MIN + (_i32(true_roll) & 1))
    uproar = landed & (move_kind == KIND_UPROAR)
    return _add(lock, SLOT_UPROAR, uproar, move, UPROAR_DURATION_MIN + _i32(uproar_roll), 0)


def protect_blocked(table, lock, *, blocked):
    """Protect/Detect blocking a holder of lockedmove (whatever move it is using): duration = 2 when trueDuration
    >= 2, trueDuration unchanged (data/mods/gen4/moves.ts:1045-1056, inherited by Gen 3; it reads
    source.volatiles['lockedmove'] only). The first Thrash turn has no lockedmove yet, so nothing changes there."""
    reset = (_b(blocked) & present(lock)[..., SLOT_LOCKEDMOVE]
             & (_i32(lock.locked_aux)[..., SLOT_LOCKEDMOVE] >= TRUE_DURATION_MIN))
    return lock._replace(locked_counter=_put(lock.locked_counter, SLOT_LOCKEDMOVE, reset, LOCKEDMOVE_DURATION))


# ------------------------------------------------------------------------------------------------------ residual

def _tick(lock, slots, eligible):
    sel = jnp.isin(jnp.arange(N_SLOTS), jnp.asarray(slots, jnp.int32))
    held = _b(eligible)[..., None] & present(lock) & sel
    counter = jnp.where(held, _i32(lock.locked_counter) - 1, _i32(lock.locked_counter))
    ended = held & (counter <= 0)
    return held, ended, held & ~ended, counter


def tail_residual(table, lock, *, eligible, asleep, used_struggle):
    """(lock, Residual) for lockedmove, rollout, iceball and bide, each slot independently: no onResidualOrder, so
    they run after every numbered handler, where the step ticks mustrecharge (gpu_engine/transition.py:3126-3132).
    Several of them on one holder tie exactly (order, priority, speed, subOrder) and speedSort shuffles them
    (sim/battle.ts:444-472); each handler touches only its own volatile, so the state result is order-free (only
    the log order and the simulator's PRNG consumption depend on the shuffle).

    `eligible` = the Residual event runs for this living holder. The duration falls first; at 0 onEnd runs
    (sim/battle.ts:530-538): lockedmove confusion when trueDuration <= 1 (data/conditions.ts:278-281; checked even if
    the holder is asleep, because onResidual is skipped); Bide and Rollout end silently. Otherwise onResidual:
    lockedmove deletes itself without onEnd when the holder is asleep, then trueDuration-- (data/conditions.ts:
    257-263); Rollout / Ice Ball delete themselves when the last move was Struggle (data/moves.ts:15421-15426,
    :9296-9301); Bide has no handler (its duration alone is ticked).
    """
    held, ended, alive, counter = _tick(lock, TAIL_SLOTS, eligible)
    ids = jnp.arange(N_SLOTS)
    aux = _i32(lock.locked_aux)
    fatigue = ended[..., SLOT_LOCKEDMOVE] & (aux[..., SLOT_LOCKEDMOVE] <= 1)
    deleted = alive & (((ids == SLOT_LOCKEDMOVE) & _b(asleep)[..., None])
                       | (((ids == SLOT_ROLLOUT) | (ids == SLOT_ICEBALL)) & _b(used_struggle)[..., None]))
    aux = jnp.where(alive & (ids == SLOT_LOCKEDMOVE), aux - 1, aux)
    removed = ended | deleted
    lock = _remove(lock._replace(locked_counter=counter, locked_aux=aux), removed)
    return lock, Residual(ended, removed, fatigue, jnp.zeros_like(fatigue))


def uproar_residual(table, lock, *, eligible, used_struggle):
    """(lock, Residual) for the uproar slot at residual order 10, subOrder 11 (data/mods/gen4/moves.ts:1487-1488).

    The duration falls first; at 0 onEnd prints -end|X|Uproar. Otherwise onResidual: the volatile is deleted when
    the last move was Struggle, and -start|X|Uproar|[upkeep] is printed in either case (data/moves.ts:20243-20253:
    no return after the delete). Other slots are untouched.
    """
    held, ended, alive, counter = _tick(lock, (SLOT_UPROAR,), eligible)
    deleted = alive & _b(used_struggle)[..., None]
    removed = ended | deleted
    lock = _remove(lock._replace(locked_counter=counter), removed)
    upkeep = alive[..., SLOT_UPROAR]
    return lock, Residual(ended, removed, jnp.zeros_like(upkeep), upkeep)


def fatigue_confusion(fatigue, confusion_counter, *, own_tempo, roll):
    """[B] int32 confusion counter after lockedmove's onEnd addVolatile('confusion') (data/conditions.ts:280).

    It fails on an already confused holder (confusion has no onRestart) and on Own Tempo (onTryAddVolatile returns
    null, data/abilities.ts:3151-3153). Duration random(2,6) = 2 + roll (data/conditions.ts:173-174). `roll` is the
    holder's fatigue draw (g02 section 2 "Chance"; contract C6: not the draws[s][7] that a concurrent Uproar start
    or Thrash start on the same turn consumes).
    """
    counter = _i32(confusion_counter)
    starts = _b(fatigue) & ~_b(own_tempo) & (counter == 0)
    return jnp.where(starts, 2 + _i32(roll), counter)


# ---------------------------------------------------------------------------------------------------------- Uproar

def uproar_wakes(table, move, *, try_hit_passed):
    """[B] bool: Uproar's onTryHit wakes every sleeping active, both sides (data/moves.ts:20229-20237).

    `try_hit_passed` = the accuracy roll passed, the TryHit event (Protect, Soundproof) did not stop the move, and
    there was no natural immunity (a Ghost): data/mods/gen3/scripts.ts:386-410. The move's own TryHit is a
    singleEvent inside moveHit (sim/battle-actions.ts:1104-1106), BEFORE the Substitute check (:1115-1120) and
    damage, so a Substitute does not stop the wake (contract C4). Any executed Uproar counts, a called one included.
    The caller cures SLP on both actives and clears Nightmare and sleep bookkeeping on these lanes."""
    return _b(try_hit_passed) & (table.kind[_i32(move)] == KIND_UPROAR)


def holds_uproar(lock):
    """[B] bool: the uproar volatile is present (whatever lock decides the forced move)."""
    return present(lock)[..., SLOT_UPROAR]


def sleep_blocked(active_uproar):
    """[B] bool from [B,2] `holds_uproar` of both actives: every sleep set fails (onAnySetStatus returns null for slp,
    data/moves.ts:20260-20269). Contract C5: every setter consults this (sleep moves, Rest, Yawn's end, Effect Spore,
    and the holder itself)."""
    return jnp.any(_b(active_uproar), axis=-1)


# ------------------------------------------------------------------------------------------------------------ Bide

def bide_start(table, move, lock, *, landed):
    """Bide's volatileStatus on lanes where it landed (target self; Gen 3 accuracy 100, data/mods/gen3/moves.ts:59):
    duration 3, totalDamage 0 (data/moves.ts:1280-1285). An existing bide volatile is unchanged (no onRestart)."""
    start = _b(landed) & (table.kind[_i32(move)] == KIND_BIDE) & ~present(lock)[..., SLOT_BIDE]
    lock = _add(lock, SLOT_BIDE, start, move, BIDE_DURATION, 0)
    return lock._replace(bide_damage=jnp.where(start, 0, _i32(lock.bide_damage)),
                         bide_source=jnp.where(start, BIDE_SOURCE_NONE, _i32(lock.bide_source)))


def bide_accumulate(table, lock, *, damage, source, landed):
    """Bide's onDamage (priority -101, data/moves.ts:1286-1291): every Damage event on the holder whose effect is a
    Move and that has a source adds the damage and records the source; the last source wins.

    `damage` is the relay value the Damage event carries into this handler, i.e. AFTER every higher-priority handler
    (Endure -10, Focus Band -40: an activated one relays hp - 1, data/items.ts:2271-2277) and before target.damage()
    clamps it to HP (sim/battle.ts:2155, 2171). `landed` must be False where the event never reaches -101: a falsy
    relay stops runEvent (sim/battle.ts:929-937), e.g. Endure or Focus Band at a 1-HP holder relaying 0.
    `source` domain (M03-amend2): an opposing party index 0..5, or BIDE_SOURCE_SELF (6) for the holder itself (a
    surviving kick crash: use `bide_crash`). Any other value (BIDE_SOURCE_NONE, 7+, negatives) is ignored.
    A confusion self-hit must go through `bide_self_hit` (it aborts the turn and is never persisted).
    Substitute damage, recoil (effect 'recoil'), weather, status and Struggle recoil do not reach this handler.
    """
    src = _i32(source)
    holder = _b(landed) & present(lock)[..., SLOT_BIDE] & (src >= 0) & (src <= BIDE_SOURCE_SELF)
    return lock._replace(bide_damage=jnp.where(holder, _i32(lock.bide_damage) + _i32(damage), _i32(lock.bide_damage)),
                         bide_source=jnp.where(holder, src, _i32(lock.bide_source)))


def kick_crash_relay(crash, hp, *, focus_band):
    """([B] int32 relay, [B] bool reaches_bide) for a Jump Kick / High Jump Kick crash Damage event on its user.

    `crash` is the amount onMoveFail passes to this.damage (data/mods/gen3/moves.ts:364, :379; computed by the kick
    owner, special_damage.crash_damage, not here). spreadDamage clamps only a NONZERO amount to >= 1 and lets an
    initial 0 through (sim/battle.ts:2135, 2147), so the amount may be 0 (a cap floor(target.maxhp / 2) = 0, e.g.
    Foresight-negated Shedinja; special_damage.CrashEvent). `hp` the user's HP before it; `focus_band` =
    held_extra.focus_band_event(..., roll=focus_band_crash_roll(...)).activated for this event (priority -40, before
    Bide's -101).
    Two different zeroes (M03-amend3): an INITIAL relay of 0 is passed into runEvent('Damage') (sim/battle.ts:2155)
    and dispatch stops only when a handler RETURNS a defined falsy value (sim/battle.ts:929-937), so a zero-amount
    crash still reaches Bide, which adds 0 and records the source (data/moves.ts:1286-1291). An activated Focus Band
    RETURNS hp - 1; at hp 1 that is 0, which stops the event before Bide, so `reaches_bide` is False only there.
    The caller supplies the event mask separately (`crashed` in bide_crash). The holder cannot be under Endure at a
    crash (Endure's volatile only comes from using Endure, which is this turn's action)."""
    crash, hp, band = _i32(crash), _i32(hp), _b(focus_band)
    relay = jnp.where(band, hp - 1, crash)
    return relay, (hp > 0) & ~(band & (hp == 1))


def bide_crash(table, lock, *, crash, hp, focus_band, crashed):
    """Lock after a Jump Kick / High Jump Kick crash on a Bide holder (M03-amend2 counterexample).

    `crashed` = the kick's onMoveFail damaged the holder (it missed or was blocked, and the target passed
    runImmunity('Fighting'), data/mods/gen3/moves.ts:360-365, 375-381). The crash is Move damage with source = the
    holder (`this.damage(..., source, source, move)`), so Bide's onDamage adds the relay of `kick_crash_relay` and
    records BIDE_SOURCE_SELF. It runs after BeforeMove (onMoveFail is in the move's own execution), so MoveAborted
    does not run and the self source persists into the release, unless a later Move hit from the foe replaces it.
    A fainting crash also stores it, but the faint clears every lock volatile (`clear`). Both kicks share the same
    handler body, so this function is move-agnostic."""
    relay, reaches = kick_crash_relay(crash, hp, focus_band=focus_band)
    return bide_accumulate(table, lock, damage=relay, source=jnp.full_like(_i32(relay), BIDE_SOURCE_SELF),
                           landed=_b(crashed) & reaches)


def bide_self_hit(lock, *, damage, self_hit):
    """[B] int32: the transient totalDamage after a confusion self-hit on a Bide holder. Nothing is written.

    Gen 3 confusion damages the holder with effectType 'Move' and source = the holder (data/mods/gen4/conditions.ts:
    77-83), so Bide's onDamage does add it (data/moves.ts:1286-1291). But confusion's onBeforeMove (priority 3,
    data/conditions.ts:179) runs before Bide's (priority 0) and returns false, so BeforeMove is false, MoveAborted
    runs and Bide is REMOVED (sim/battle-actions.ts:312-320, data/moves.ts:1326-1328): the accumulation is never
    released. The wire passes the self-hit as `can_act=False` to `bide_before_move`, which clears the slot.
    This confusion-abort rule is separate from the persistent self source of a kick crash (`bide_crash`).
    """
    holder = _b(self_hit) & present(lock)[..., SLOT_BIDE]
    return jnp.where(holder, _i32(lock.bide_damage) + _i32(damage), _i32(lock.bide_damage))


def bide_before_move(table, lock, *, eligible, can_act, executing_bide, foe_active):
    """(lock, BideTurn) at Bide's onBeforeMove (priority 0, after sleep, freeze, flinch, confusion, paralysis,
    attraction and Truant). Contract C3.

    `eligible` = the holder's move action runs, WHATEVER move it is running (an Encore-overridden Metronome
    included: the handler is on the volatile); `can_act` = every earlier BeforeMove handler passed, as the step's
    m.before_move reports (a confusion self-hit is can_act False); `executing_bide` = the move being run after
    OverrideAction is Bide (only then does beforeMoveCallback end it, data/moves.ts:1276-1278); `foe_active` = the
    opposing active's party index.

    - BeforeMove stopped it: onMoveAborted removes Bide (data/moves.ts:1326-1328; Gen 3 removes only
      onAfterSetStatus, data/mods/gen3/moves.ts:63, so sleep stops Bide through this path, not by itself).
    - duration != 1: -activate (data/mods/gen3/moves.ts:99); the handler returns undefined, so the move goes on; a
      Bide move then ends before PP (beforeMoveCallback, sim/battle-actions.ts:328-334); another move runs normally.
    - duration == 1 (data/mods/gen3/moves.ts:64-98): -end; fails with no totalDamage or no source; else tryMoveHit
      with a Physical Normal move, damage 2 x totalDamage, accuracy 100 (stages and ModifyAccuracy apply), no
      ignoreImmunity (a Ghost is immune), flags contact+protect, at the current foe active (an inactive source is
      replaced by getRandomTarget, singles foe.active[0], sim/battle.ts:2542). BeforeMove returns false either way,
      so MoveAborted runs and Bide is removed.
    - Self source (BIDE_SOURCE_SELF, M03-amend2): `target = lastDamageSource` is the holder, which is active, so it is
      NOT replaced (data/mods/gen3/moves.ts:71-83): `self_target`, target = BIDE_SOURCE_SELF, retargeted False. The
      release is tryMoveHit(holder, holder, bide) (:95): 2 x totalDamage of fixed damage dealt TO THE HOLDER, after
      the holder's own Invulnerability, Normal-type immunity (a Ghost holder is immune: ignoreImmunity is set false
      for a Physical move, data/mods/gen3/scripts.ts:329-340), accuracy 100 against the holder's own accuracy AND
      evasion stages with ModifyAccuracy/Accuracy (one accuracy roll, :342-389) and TryHit (:390-401). The holder's
      own Substitute does not block it (target === source, data/mods/gen4/moves.ts:1309-1312); Focus Band can
      activate on that Move damage; the holder can faint. No gotAttacked record (pokemon === target,
      data/mods/gen3/scripts.ts:486). The damage application is the wire's (the same fixed-damage path as an opposing
      release, with the holder as defender).
    """
    holder = _b(eligible) & present(lock)[..., SLOT_BIDE]
    acting = holder & _b(can_act)
    aborted = holder & ~_b(can_act)
    final = acting & (_i32(lock.locked_counter)[..., SLOT_BIDE] == 1)
    activate = acting & ~final
    stops = activate & _b(executing_bide)
    total, source = _i32(lock.bide_damage), _i32(lock.bide_source)
    valid = (source >= 0) & (source <= BIDE_SOURCE_SELF)
    fail = final & ((total == 0) | ~valid)
    release = final & ~fail
    damage = jnp.where(release, BIDE_MULTIPLIER * total, 0)
    self_target = release & (source == BIDE_SOURCE_SELF)
    foe = _i32(foe_active)
    target = jnp.where(self_target, BIDE_SOURCE_SELF, jnp.where(release, foe, -1))
    retargeted = release & ~self_target & (source != foe)
    removed = (jnp.arange(N_SLOTS) == SLOT_BIDE) & (aborted | final)[..., None]
    return _remove(lock, removed), BideTurn(aborted, activate, stops, fail, release, damage, target, retargeted,
                                            self_target)


# ---------------------------------------------------------------------------------------------------- Defense Curl

def set_defense_curl(table, move, volatile, *, acts):
    """[B] uint32: Defense Curl adds volatile defensecurl whenever it executes (target self, accuracy true); a second
    use restarts it to no effect (onRestart returns null, data/moves.ts:3441-3444). Its Def +1 is the ordinary self
    boost row DEFENSE_CURL_BOOSTS (data/moves.ts:3437-3439), owned by gpu_engine/effects.py. Snatchable
    (data/moves.ts:3436): a Snatch thief gets the volatile instead; noCopy (:3442): Baton Pass leaves it."""
    vol = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(_b(acts) & table.defense_curl[_i32(move)], vol | jnp.uint32(DEFENSE_CURL), vol)


def defense_curl_active(volatile):
    """[B] bool: volatiles['defensecurl'] is set (Rollout / Ice Ball doubling, data/moves.ts:15385-15387)."""
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(DEFENSE_CURL)) != 0
