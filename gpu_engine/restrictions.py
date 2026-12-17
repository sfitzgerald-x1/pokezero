"""Gen 3 move restriction (Taunt, Torment, Disable, Imprison, Spite, Grudge): request-mask terms, BeforeMove blocks,
set sites, residual clocks and the Grudge faint hook.

Module only (Gen 3 batch M08-mod, amended by M08 fix 3): a pure table builder and lane functions. Nothing here is
called by the step yet; the wire batch adds the state leaves (`taunt_counter`, `disable_counter`, and the proposed
`disable_move`, see below) and connects these functions to `state.usable_moves`, the BeforeMove site, the move-hit
site, the residual and the faint block. Design note: docs/gen3/g06_move_restriction.md; bits and counters from
docs/gen3/g07_volatile_bits.md section 1.

Every function broadcasts over leading dimensions: pass one side's active as [B] / [B,4], or both sides as [B,2] /
[B,2,4] (the shape `state.usable_moves` works in). Move ids are vocabulary indices; 0 is "no move".

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over gen4 ... gen8 and data/; condition objects merge field by
field under `inherit: true`, sim/dex.ts:732-742):
- Taunt, data/mods/gen3/moves.ts:622-634 over data/mods/gen4/moves.ts:1401-1430 over data/moves.ts:18981-19023.
  Condition `duration: 2` with durationCallback removed (gen3 :627-628); onStart prints only, no extension (gen4
  :1410-1412); residual order 10 / subOrder 15 (gen4 :1413-1414); onEnd silent (gen3 :629-631); onDisableMove disables
  every Status slot (gen4 :1415-1421); onBeforeMove fails a Status move (gen4 :1423-1428) at the DEFAULT priority 0,
  because gen3 :632 sets onBeforeMovePriority undefined and sim/battle.ts:970 resolves a missing priority to 0.
- Torment, data/mods/gen4/moves.ts:1436-1439 (flags) over data/moves.ts:19708-19739: volatile, noCopy (:19719), no
  duration; onDisableMove disables lastMove unless it is Struggle (:19731-19733); no onBeforeMove.
- Disable, data/mods/gen3/moves.ts:201-213 over data/mods/gen4/moves.ts:297-330 over data/moves.ts:3651-3722: accuracy
  55 (gen3 :203); onTryHit fails on no lastMove or Struggle (base :3661-3668); duration random(2,6) = 2..5 (gen3
  :207-209; gen4 :303 drops the base 5); gen4 onStart (:307-326): +1 when the target will not move again this turn
  (:308-310), fails with no lastMove (:311-313), and the FIRST slot whose id is lastMove decides: 0 PP fails, else the
  volatile starts with effectState.move = lastMove.id; no such slot fails (:325); residual order/subOrder removed
  (gen3 :210-211), so it ticks in the unnumbered tail; onBeforeMove priority 7 fails a move whose id is the recorded
  one (base :3703-3709); onDisableMove disables every slot with that id (base :3710-3716).
- Imprison, data/mods/gen4/moves.ts:687-698 over data/moves.ts:9494-9528: gen4 onTryHit fails unless some foe knows a
  move the user knows (:690-697); condition noCopy (:9505); onFoeDisableMove disables, for the foe, every id in the
  user's move slots except Struggle, HIDDEN (:9509-9515); onFoeBeforeMove priority 4 fails a foe move (not Struggle)
  that the user hasMove (:9516-9522).
- Spite, data/mods/gen3/moves.ts:580-590 (flags data/mods/gen4/moves.ts:1277-1280): `roll = random(2,6)` is drawn
  FIRST (:583), then `target.lastMove && target.deductPP(lastMove.id, roll)` (:584); on success the message reports
  `roll` (:585), not the clamped amount. deductPP (sim/pokemon.ts:909-923) takes the FIRST slot with that id
  (getMoveData), returns 0 with no slot or at 0 PP, and clamps at 0 (returning the clamped amount).
- Grudge, data/mods/gen8/moves.ts:328-331 (isNonstandard null only) over data/moves.ts:7889-7928: volatile; onFaint
  (:7904-7917): `if (!source?.hp || !effect) return`, then if the effect is a Move without flags.futuremove and the
  source has a lastMove, every source slot with that id goes to 0 PP; onBeforeMove priority 100 removes it
  (:7918-7922). The Faint event runs when the faint queue is processed (sim/battle.ts:2611-2615, Gen <= 4 before the
  `faint` message), with the faint's recorded source and effect.
- Request: each request clears every slot's `disabled` and reruns DisableMove (sim/battle.ts:1719-1732), so these masks
  are derived from state at request time.
- Imprison has TWO masks (reviewer M08 item 1). Its onFoeDisableMove calls disableMove(id, true) (data/moves.ts:9512),
  which marks the slot `'hidden'` (sim/pokemon.ts:1648-1660), and sets maybeDisabled (data/moves.ts:9514). The request
  is built with getMoves(lockedMove, isLastActive) (sim/pokemon.ts:1113-1116); a `'hidden'` slot is reported enabled
  when restrictData is true (:1046-1048), and isLastActive is true for the singles active (:1213-1220). The request then
  carries only `maybeDisabled` (and maybeLocked) unless the mon is hard-locked (:1133-1147). The validator, chooseMove,
  calls getMoves() WITHOUT restrictData (sim/side.ts:629), so a hidden slot counts as disabled there: choosing it is a
  choice error ("Can't move: ... is disabled", :741-756), and if no slot is left enabled the choice becomes Struggle
  (:709-720). `mask_terms` therefore returns `legal_private` (what the validator enforces; drive dispatch and the
  legality of the chosen action with it) and `observed_request` (what the request shows the player).
  CONTRACT: feeding `legal_private` (or `imprison`) to anything the model or a player observes LEAKS the imprisoner's
  moves; observation features and the public request use `observed_request` / `maybe_disabled` only.
- Move identity: every Hidden Power slot has id 'hiddenpower' (sim/pokemon.ts:378-380) and hasMove folds
  'hiddenpower<type>' to it (:1637-1646). The engine vocabulary carries typed aliases (gpu_engine/generate_teams.cjs:61),
  so every comparison here goes through `canon`, which maps all Hidden Power ids to one id.
- Disabled move identity (reviewer M08 item 3). Disable records `effectState.move` (gen4 :320) and both its BeforeMove
  (base :3705) and its request term (base :3711-3713) compare move ids, not slots. In Gen 3 that id can outlive every
  matching slot and come back: Transform replaces moveSlots and keeps volatiles (sim/pokemon.ts:1326-1347), and a
  transformed user may Transform again, because transformInto refuses `this.transformed` only for gen >= 5
  (sim/pokemon.ts:1295; Transform is base data/moves.ts:19844-19846, Gen 4 changes flags only, gen4 :1466-1469). So a
  mon disabled on X can Transform into a foe without X (no slot has X) and, while Disable lasts, Transform into a
  replacement foe that knows X (X is disabled again). The `disabled` slot mask alone cannot reconstruct X after the
  first step, so this module carries the recorded id as `disable_move` (canonical id, 0 = none); its state leaf is
  proposed in g06 section 2 as NEEDS ALLOCATION IN g07.
- lastMove: Gen 3 uses the base runMove (no override in data/mods/gen3..gen8 scripts), which sets lastMove by moveUsed
  after BeforeMove and the PP charge (sim/battle-actions.ts:312-348); clearVolatile resets it (sim/pokemon.ts:1564).
  `BattleState.last_move` is written at exactly that point with the caller move (gpu_engine/transition.py:1217-1228),
  zeroed on departure (gpu_engine/entry.py:113-117), at a faint (transition.py:3137-3138) and for a Baton recipient
  (gpu_engine/baton.py:43-44). These functions take it as `last_move`.

WIRE CONTRACTS (binding on the wire batch; collected in docs/gen3/WIRE-RULINGS.md, not implemented here; reviewer M08
items 1, 2 and 4 as given):
1. Imprison: do not use the same Imprison mask for public request and actual dispatch. Keep a private legal mask
   (`MaskTerms.legal_private`) and a distinct observed request (`MaskTerms.observed_request`, `maybe_disabled`).
   Directly exposing the private mask leaks the imprisoner's moves.
2. Grudge: move Grudge from end-of-turn cleanup to each actual faint event, including the Pursuit intercept before the
   target departs. `grudge_on_faint` needs the actual faint cause, living source and its then-current `lastMove`
   (sim/battle.ts:2611-2629, data/moves.ts:7904-7916). A source dying subsequently to residual damage must not undo
   the PP loss.
3. BeforeMove: install Disable/Imprison inside BeforeMove after flinch and before confusion; Taunt after paralysis,
   Grudge clear before recharge. Do not bypass MoveAborted cleanup. Reuse bits 20-22 and the two specified counters,
   reset disabled slots on departure/faint; copy only Taunt and Grudge.
   Priorities behind that order (READ): Grudge 100 (data/moves.ts:7918) > mustrecharge 11 (data/conditions.ts:367) >
   slp 10 (data/mods/gen3/conditions.ts:24) / frz 10 (data/conditions.ts:96) > flinch 8 (data/conditions.ts:201) >
   Disable 7 (data/moves.ts:3703) > Imprison 4 (data/moves.ts:9516) > confusion 3 (data/conditions.ts:179) > par 1
   (data/conditions.ts:39) > Taunt 0 (gen3 :632, sim/battle.ts:970). A BeforeMove `false` from Disable, Imprison or
   Taunt is followed by runEvent('MoveAborted') (sim/battle-actions.ts:312-321), whose handlers remove twoturnmove
   (data/conditions.ts:320-322), Destiny Bond (data/moves.ts:3520-3522), Charge for an Electric move
   (data/moves.ts:2299-2303) and Bide (data/moves.ts:1326-1328); no PP is deducted and lastMove is not set (the
   blocks return before :339-348). Baton Pass copies every volatile without noCopy (sim/pokemon.ts:1267-1274): Taunt
   (no noCopy in data/moves.ts:18981-19023) and Grudge (none in :7889-7928) are copied (`BATON_COPY_BITS`,
   `BATON_COPY_LEAVES`); Torment (:19719), Imprison (:9505) and Disable (:3671, so `disable_counter`,
   `disable_move` and the `disabled` slots too) are not.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# docs/gen3/g07_volatile_bits.md section 1.1 (binding allocation): bits 20, 21, 22.
TORMENT = 1 << 20   # 1048576, volatiles.torment (noCopy)
IMPRISON = 1 << 21  # 2097152, volatiles.imprison on the user (noCopy)
GRUDGE = 1 << 22    # 4194304, volatiles.grudge (no noCopy: Baton Pass copies it)

# Move kinds (the `kind` column).
NONE, TAUNT, TORMENT_MOVE, DISABLE, IMPRISON_MOVE, SPITE, GRUDGE_MOVE = range(7)
KINDS = {"taunt": TAUNT, "torment": TORMENT_MOVE, "disable": DISABLE, "imprison": IMPRISON_MOVE,
         "spite": SPITE, "grudge": GRUDGE_MOVE}

# data/mods/gen3/moves.ts:627 duration 2 (durationCallback removed at :628).
TAUNT_DURATION = 2
# data/mods/gen4/moves.ts:1413-1414 (inherited by Gen 3).
TAUNT_RESIDUAL_ORDER = 10
TAUNT_RESIDUAL_SUBORDER = 15
# data/mods/gen3/moves.ts:208 random(2,6) -> 2 + draw, draw in [0,4) (the attacker's draws[s][7] column).
DISABLE_MIN = 2
# data/mods/gen3/moves.ts:583 random(2,6) -> 2 + draw, draw in [0,4).
SPITE_MIN = 2
DRAW_BOUND = 4
# BeforeMove priorities (higher runs first): Grudge data/moves.ts:7918, Disable :3703, Imprison (onFoeBeforeMove)
# :9516, Taunt 0 (data/mods/gen3/moves.ts:632 + sim/battle.ts:970). For placement against the existing gates: Gen 3
# mustrecharge 11 (data/conditions.ts:367), slp 10 (data/mods/gen3/conditions.ts:24), frz 10 (data/conditions.ts:96),
# Truant 9 (data/abilities.ts:5199), flinch 8 (data/conditions.ts:201), confusion 3 (:179), attract 2
# (data/moves.ts:742), par 1 (data/conditions.ts:39), Destiny Bond -1 (data/moves.ts:3514).
BEFORE_MOVE_PRIORITY = {"grudge": 100, "disable": 7, "imprison": 4, "taunt": 0}
# Baton Pass (copyVolatileFrom skips noCopy conditions, sim/pokemon.ts:1272): Grudge and Taunt are copied; Torment
# (data/moves.ts:19719), Imprison (:9505) and Disable (:3671) are not.
BATON_COPY_BITS = GRUDGE
BATON_COPY_LEAVES = ("taunt_counter",)

# Grudge faint causes (the `cause` input of grudge_on_faint): what the faint queue entry records as its effect and
# source (sim/battle.ts:2609-2614). Only a Move effect by a living source without flags.futuremove triggers Grudge
# (data/moves.ts:7905-7906).
FAINT_OTHER = 0              # no effect / not a Move: Destiny Bond's source.faint() (data/moves.ts:3511), items
FAINT_DIRECT_MOVE = 1        # an opposing move's hit (damage, OHKO, Counter, ...): effect = that Move
FAINT_PURSUIT_INTERCEPT = 2  # Pursuit hitting the switching holder before it departs: effect = the Pursuit Move
FAINT_FUTURE_ATTACK = 3      # Future Sight / Doom Desire impact: a Move WITH flags.futuremove
FAINT_RESIDUAL = 4           # weather, status, Leech Seed, Curse, Nightmare, trapping: effect is a condition
FAINT_SELF = 5               # the holder's own recoil / confusion self-hit / Explosion (source is the holder, 0 HP)
GRUDGE_CAUSES = (FAINT_DIRECT_MOVE, FAINT_PURSUIT_INTERCEPT)


class RestrictionTable(NamedTuple):
    kind: jax.Array       # [M] int32, NONE or the member's kind
    is_status: jax.Array  # [M] bool, metadata category == "Status" (Taunt's mask and BeforeMove)
    canon: jax.Array      # [M] int32, move identity for comparisons (all Hidden Power ids share one value)
    struggle: jax.Array   # [] int32, the Struggle id (-1 when the vocabulary has none)


class MaskTerms(NamedTuple):
    taunt: jax.Array             # [...,4] bool, slot removed by Taunt (visible)
    torment: jax.Array           # [...,4] bool, slot removed by Torment (visible)
    imprison: jax.Array          # [...,4] bool, slot removed by a foe's Imprison (PRIVATE: hidden from the request)
    legal_private: jax.Array     # [...,4] bool, what the validator accepts (sim/side.ts:629,741-756). PRIVATE.
    observed_request: jax.Array  # [...,4] bool, slots the request shows enabled (sim/pokemon.ts:1046-1048,1116)
    maybe_disabled: jax.Array    # [...] bool, request.maybeDisabled (and maybeLocked) (sim/pokemon.ts:1142-1147)
    rejected_choice: jax.Array   # [...,4] bool, shown enabled but rejected with a choice error (side.ts:753-756)
    forced_struggle: jax.Array   # [...] bool, no legal slot left: any move choice becomes Struggle (side.ts:709-720)


class BeforeMoveBlock(NamedTuple):
    disable: jax.Array   # [...] bool, `cant|X|Disable|move` (priority 7)
    imprison: jax.Array  # [...] bool, `cant|X|move: Imprison|move` (priority 4)
    taunt: jax.Array     # [...] bool, `cant|X|move: Taunt|move` (priority 0)
    blocked: jax.Array   # [...] bool, any of the three


class Started(NamedTuple):
    value: jax.Array    # the leaf after the attempt (counter or volatile)
    started: jax.Array  # [...] bool, the condition was added
    failed: jax.Array   # [...] bool, the move reached its effect but failed


class Tick(NamedTuple):
    counter: jax.Array  # [...] int32 after this residual's decrement
    ended: jax.Array    # [...] bool, the duration reached 0 now


class DisableStart(NamedTuple):
    counter: jax.Array        # [...] int32, disable_counter
    move: jax.Array           # [...] int32, disable_move: the recorded canonical id (0 = none)
    disabled: jax.Array       # [...,4] bool, the `disabled` slot mask for the current slots
    draw_consumed: jax.Array  # [...] bool, durationCallback ran: the user's draws[s][7] is spent
    succeeded: jax.Array      # [...] bool, the volatile started
    failed: jax.Array         # [...] bool, the move reached its effect but Disable did not start


class DisableTick(NamedTuple):
    counter: jax.Array
    move: jax.Array     # disable_move after the tick (0 once ended)
    ended: jax.Array


class Spite(NamedTuple):
    pp: jax.Array             # [...,4] int32, the target's PP after the deduction
    pp_removed: jax.Array     # [...] int32, PP actually removed (clamped at the slot's PP), 0 on failure
    reported: jax.Array       # [...] int32, the `-activate|...|move: Spite|move|N` amount: the ORIGINAL roll, 0 on failure
    draw_consumed: jax.Array  # [...] bool, random(2,6) ran (always, once onHit runs)
    succeeded: jax.Array      # [...] bool
    failed: jax.Array         # [...] bool, onHit ran and returned false


class GrudgeFaint(NamedTuple):
    pp: jax.Array         # [...,4] int32, the source's PP after the hook
    activated: jax.Array  # [...] bool, at least one slot went to 0 (-activate|SOURCE|move: Grudge|move)


def from_metadata(metadata):
    """Name-keyed rows (generate_teams.cjs emits no restriction field); `is_status` from each row's category."""
    names = metadata["vocabulary"]["moves"]
    rows = metadata["moves"]
    if len(names) != len(rows):
        raise ValueError("move metadata/vocabulary mismatch")
    hidden = [i for i, name in enumerate(names) if name.startswith("hiddenpower")]
    hp = names.index("hiddenpower") if "hiddenpower" in names else (hidden[0] if hidden else 0)
    canon = [hp if name.startswith("hiddenpower") else i for i, name in enumerate(names)]
    return RestrictionTable(
        jnp.asarray([KINDS.get(name, NONE) for name in names], jnp.int32),
        jnp.asarray([row is not None and row.get("category") == "Status" for row in rows], bool),
        jnp.asarray(canon, jnp.int32),
        jnp.asarray(names.index("struggle") if "struggle" in names else -1, jnp.int32))


def _i(x):
    return jnp.asarray(x, jnp.int32)


def _b(x):
    return jnp.asarray(x, bool)


def _has(volatile, bit):
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(bit)) != 0


def _matches(table, move_ids, move):
    """[...,4] slot ids equal to `move` [...] by move identity; empty slots never match."""
    move_ids, move = _i(move_ids), _i(move)
    return (table.canon[move_ids] == table.canon[move][..., None]) & (move_ids > 0) & (move[..., None] > 0)


def _known_by(table, move, foe_moves):
    """[...] `move` is in `foe_moves` (hasMove): Struggle and empty slots excluded."""
    move, foe_moves = _i(move), _i(foe_moves)
    return jnp.any(_matches(table, foe_moves, move), axis=-1) & (move != table.struggle)


def mask_terms(table, move_ids, *, taunt_counter, volatile, last_move, foe_volatile, foe_moves, foe_alive=True,
               base_usable=True, last_active=True, hard_locked=False):
    """The request-mask terms of Taunt, Torment and Imprison for the active's four slots, split into the PRIVATE legal
    mask and the OBSERVED request.

    `move_ids` [...,4] are the active's slots; `taunt_counter`, `volatile`, `last_move` the active's leaves;
    `foe_volatile`, `foe_moves` [...,4] and `foe_alive` the opposing active's. `base_usable` [...,4] is the existing
    usable_moves mask before these terms (PP, Disable, Choice, Encore; all visible restrictions); `last_active` is
    pokemon.isLastActive() (True for the singles active, sim/pokemon.ts:1213-1220); `hard_locked` is getLockedMove()
    being set (sim/pokemon.ts:1105-1106), which clears maybeDisabled (:1133-1135).

    - `legal_private` = base & ~(taunt | torment | imprison): the validator's set (getMoves() without restrictData,
      sim/side.ts:629). Use it for dispatch and to decide which chosen action is accepted. PRIVATE: it reveals which
      of the active's moves the imprisoner knows; never put it into an observation, a public request or the model's
      action mask presented as public information.
    - `observed_request` = base & ~(taunt | torment | (imprison & ~last_active)): what getMoveRequestData shows
      (sim/pokemon.ts:1046-1048, 1116). Taunt and Torment disable with `true` and stay visible.
    - `maybe_disabled`: Imprison's onFoeDisableMove sets maybeDisabled whenever a living imprisoner is active, whether
      or not any move is shared (data/moves.ts:9509-9515); the request shows it (and maybeLocked) for the last active
      when not hard-locked (sim/pokemon.ts:1133-1147).
    - `rejected_choice`: offered by the request, refused by the validator with a choice error (sim/side.ts:741-756),
      which then marks that move disabled in the player's request (:756-771). Only while some legal slot remains.
    - `forced_struggle`: no slot is legal; getMoves() returns [] (sim/pokemon.ts:1062) and any move choice becomes
      Struggle (sim/side.ts:709-720), even though the request may still show moves.

    The wire batch applies the charge and recharge hard-lock overrides after this, so a hard lock still wins.
    """
    move_ids = _i(move_ids)
    present = move_ids > 0
    taunt = (_i(taunt_counter) > 0)[..., None] & table.is_status[move_ids] & present
    last = _i(last_move)
    tormented = _has(volatile, TORMENT) & (last > 0) & (last != table.struggle)
    torment = tormented[..., None] & _matches(table, move_ids, last)
    imprisoner = _has(foe_volatile, IMPRISON) & _b(foe_alive)
    foe_moves = _i(foe_moves)
    foe_listed = (foe_moves > 0) & (foe_moves != table.struggle)
    shared = jnp.any((table.canon[move_ids][..., :, None] == table.canon[foe_moves][..., None, :])
                     & foe_listed[..., None, :], axis=-1) & present
    imprison = imprisoner[..., None] & shared
    base = _b(base_usable) & present
    last_active = _b(last_active)
    legal = base & ~(taunt | torment | imprison)
    observed = base & ~(taunt | torment | (imprison & ~last_active[..., None]))
    maybe_disabled = imprisoner & last_active & ~_b(hard_locked)
    forced = ~jnp.any(legal, axis=-1)
    rejected = observed & ~legal & ~forced[..., None]
    return MaskTerms(taunt, torment, imprison, legal, observed, maybe_disabled, rejected, forced)


def disable_mask(table, move_ids, *, disable_move, counter):
    """The `disabled` slot mask Disable's onDisableMove produces at a request (base :3710-3716): every current slot
    whose id is the recorded `disable_move`, while the volatile lasts. Recomputed from the id, so it is right after any
    slot change (Transform, including Transform again while transformed) and replaces gpu_engine/transform.py:101's
    all-False write at wire time."""
    move_ids, disable_move = _i(move_ids), _i(disable_move)
    live = (_i(counter) > 0) & (disable_move > 0)
    return live[..., None] & (table.canon[move_ids] == disable_move[..., None]) & (move_ids > 0)


def before_move_block(table, move, *, taunt_counter, disable_move, disable_counter, foe_volatile, foe_moves,
                      foe_alive=True):
    """The three BeforeMove failures for the move about to run (`move`: the queued move after Encore's override, i.e.
    the caller; a Sleep Talk call is not re-checked, useMove runs no BeforeMove).

    Each is computed independently; the wire batch applies them in BEFORE_MOVE_PRIORITY order against the existing
    gates (WIRE CONTRACT 3: Disable 7 and Imprison 4 after flinch 8 and before confusion 3; Taunt 0 after paralysis 1).
    Disable compares the move id with the recorded `disable_move` (base :3705), not with slots.
    """
    move = _i(move)
    real = (move > 0) & (move != table.struggle)
    taunt = (_i(taunt_counter) > 0) & table.is_status[move] & (move > 0)
    disable = (_i(disable_counter) > 0) & (_i(disable_move) > 0) & (table.canon[move] == _i(disable_move)) & real
    imprison = _has(foe_volatile, IMPRISON) & _b(foe_alive) & _known_by(table, move, foe_moves) & real
    return BeforeMoveBlock(disable, imprison, taunt, disable | imprison | taunt)


def taunt_start(*, hit, counter):
    """Taunt's volatile on the target (`hit`: the move reached its effect: it executed, the 100 accuracy roll passed and
    Protect did not stop it; bypasssub). Duration 2; an active Taunt makes it fail (no onRestart, sim/pokemon.ts
    addVolatile)."""
    hit, counter = _b(hit), _i(counter)
    started = hit & (counter == 0)
    return Started(jnp.where(started, TAUNT_DURATION, counter), started, hit & ~started)


def taunt_tick(counter, *, eligible):
    """The order-10 / subOrder-15 Residual visit: duration - 1, ending silently at 0 (sim/battle.ts:530-537)."""
    c = _i(counter)
    ticking = _b(eligible) & (c > 0)
    return Tick(jnp.where(ticking, c - 1, c), ticking & (c == 1))


def torment_start(volatile, *, hit):
    """Torment's volatile on the target; an active Torment makes it fail."""
    v = jnp.asarray(volatile, jnp.uint32)
    hit = _b(hit)
    started = hit & ~_has(v, TORMENT)
    return Started(jnp.where(started, v | jnp.uint32(TORMENT), v), started, hit & ~started)


def disable_start(table, roll, *, hit, last_move, move_ids, pp, counter, disable_move, will_move):
    """Disable on the target. `hit`: the move passed its 55 accuracy roll and Protect. `roll` is the user's
    draws[s][7] in [0,4). `last_move`, `move_ids` [...,4], `pp` [...,4], `counter` and `disable_move` are the
    target's; `will_move` is queue.willMove(target): its move action is still pending this turn.

    Order (sim/pokemon.ts:2006-2035): onTryHit first (no lastMove or Struggle: fail, NO draw); addVolatile then returns
    false on an existing Disable before anything else (:2006-2007, no onRestart: NO draw); durationCallback draws
    random(2,6) (:2029-2030; gen3 :207-209: draw CONSUMED); only then does onStart run (:2032) and fail on a missing
    slot or a first matching slot at 0 PP (gen4 :311-325: draw consumed, Disable not started). No TryAddVolatile
    handler for 'disable' exists in Gen 3 (the only one, Aroma Veil data/abilities.ts:235, is Gen 6).
    On success: duration = 2 + roll, +1 when the target will not move again this turn; `move` records the canonical
    lastMove id and every slot with it is disabled.
    """
    hit, last, move_ids, counter = _b(hit), _i(last_move), _i(move_ids), _i(counter)
    match = _matches(table, move_ids, last)
    first = jnp.argmax(match, axis=-1)
    first_pp = jnp.take_along_axis(_i(pp), first[..., None], axis=-1)[..., 0]
    try_hit = hit & (last > 0) & (last != table.struggle)
    drawn = try_hit & (counter == 0)
    succeeded = drawn & jnp.any(match, axis=-1) & (first_pp > 0)
    duration = DISABLE_MIN + _i(roll) + jnp.where(_b(will_move), 0, 1)
    new_counter = jnp.where(succeeded, duration, counter)
    new_move = jnp.where(succeeded, table.canon[last], _i(disable_move))
    return DisableStart(new_counter, new_move, disable_mask(table, move_ids, disable_move=new_move, counter=new_counter),
                        drawn, succeeded, hit & ~succeeded)


def disable_tick(counter, disable_move, *, eligible):
    """The unnumbered-tail Residual visit (order removed by gen3 :210-211): duration - 1; at 0 Disable ends
    (-end|X|Disable) and the recorded id clears (so `disable_mask` is all False)."""
    c = _i(counter)
    ticking = _b(eligible) & (c > 0)
    ended = ticking & (c == 1)
    return DisableTick(jnp.where(ticking, c - 1, c), jnp.where(ended | (c == 0), 0, _i(disable_move)), ended)


def imprison_start(table, volatile, *, acts, user_moves, foe_moves, foe_alive=True):
    """Imprison on the user (accuracy true, target self). `acts`: the move executes. Fails if Imprison is already
    active or no living foe knows a move the user knows (gen4 onTryHit; Struggle cannot be in a move slot)."""
    v = jnp.asarray(volatile, jnp.uint32)
    acts = _b(acts)
    user_moves, foe_moves = _i(user_moves), _i(foe_moves)
    shared = jnp.any((table.canon[user_moves][..., :, None] == table.canon[foe_moves][..., None, :])
                     & (user_moves > 0)[..., :, None] & (foe_moves > 0)[..., None, :], axis=(-2, -1))
    started = acts & ~_has(v, IMPRISON) & _b(foe_alive) & shared
    return Started(jnp.where(started, v | jnp.uint32(IMPRISON), v), started, acts & ~started)


def spite(table, roll, *, hit, last_move, move_ids, pp):
    """Spite on the target. `hit`: the move passed its 100 accuracy roll and Protect, so onHit runs. `roll` is the
    user's draws[s][7] in [0,4). The draw is consumed whenever onHit runs (gen3 :583 precedes the lastMove check at
    :584). Amount 2 + roll off the FIRST slot whose id is the target's lastMove, clamped at 0 (`pp_removed`); the
    message reports the original 2 + roll (`reported`, gen3 :585). Fails with no lastMove, no such slot, or that slot at
    0 PP (deductPP returns 0)."""
    hit, last, move_ids, pp = _b(hit), _i(last_move), _i(move_ids), _i(pp)
    match = _matches(table, move_ids, last)
    first = jnp.argmax(match, axis=-1)
    first_pp = jnp.take_along_axis(pp, first[..., None], axis=-1)[..., 0]
    ok = hit & jnp.any(match, axis=-1) & (first_pp > 0)
    amount = SPITE_MIN + _i(roll)
    removed = jnp.where(ok, jnp.minimum(amount, first_pp), 0)
    slot = jnp.arange(pp.shape[-1]) == first[..., None]
    return Spite(jnp.where(slot & ok[..., None], pp - removed[..., None], pp), removed, jnp.where(ok, amount, 0),
                 hit, ok, hit & ~ok)


def grudge_start(volatile, *, acts):
    """Grudge on the user (accuracy true, target self). Never fails in practice: the holder's own BeforeMove removed any
    earlier Grudge first (grudge_clear), so addVolatile always succeeds."""
    v = jnp.asarray(volatile, jnp.uint32)
    acts = _b(acts)
    return Started(jnp.where(acts, v | jnp.uint32(GRUDGE), v), acts, jnp.zeros_like(acts))


def grudge_clear(volatile, *, attempt):
    """Grudge's onBeforeMove (priority 100, before every other gate): removed at each move attempt of its holder,
    a recharge turn included (the 'recharge' action runs BeforeMove through runMove, sim/battle-actions.ts:312)."""
    v = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(_b(attempt), v & jnp.uint32(~GRUDGE & 0xffffffff), v)


def grudge_on_faint(table, *, holder_volatile, cause, source_hp, source_last_move, source_moves, source_pp):
    """Grudge's onFaint, evaluated once PER FAINT EVENT of a holder, when that faint is processed (sim/battle.ts:
    2609-2615), not at end-of-turn cleanup.

    `cause` is the faint's actual cause, one of the FAINT_* constants: only FAINT_DIRECT_MOVE (an opposing move's
    hit) and FAINT_PURSUIT_INTERCEPT (Pursuit hitting the holder as it switches, before it departs) can trigger;
    FAINT_RESIDUAL, FAINT_FUTURE_ATTACK (flags.futuremove), FAINT_SELF and FAINT_OTHER never do (data/moves.ts:
    7905-7906). `source_hp` is the source's HP when the faint is processed (`!source?.hp` returns, :7905: so a source
    that is already at 0 HP, e.g. after Explosion, does not trigger); `source_last_move` is the source's THEN-CURRENT
    lastMove; `source_moves` / `source_pp` [...,4] are the source's slots. Every source slot with that id goes to 0 PP.
    The returned PP is final: the step writes it into the source's PP immediately, and a later faint of the source
    (residual damage, recoil, ...) does not restore it (nothing in the simulator restores moveSlot.pp)."""
    cause = _i(cause)
    by_cause = (cause == FAINT_DIRECT_MOVE) | (cause == FAINT_PURSUIT_INTERCEPT)
    armed = (_has(holder_volatile, GRUDGE) & by_cause & (_i(source_hp) > 0) & (_i(source_last_move) > 0))
    match = _matches(table, source_moves, source_last_move) & armed[..., None]
    return GrudgeFaint(jnp.where(match, 0, _i(source_pp)), jnp.any(match, axis=-1))
