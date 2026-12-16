"""Gen 3 move restriction (Taunt, Torment, Disable, Imprison, Spite, Grudge): request-mask terms, BeforeMove blocks,
set sites, residual clocks and the Grudge faint hook.

Module only (Gen 3 batch M08-mod): a pure table builder and lane functions. Nothing here is called by the step yet; the
wire batch adds the state leaves (`taunt_counter`, `disable_counter`) and connects these functions to
`state.usable_moves`, the BeforeMove site, the move-hit site, the residual and the faint block. Design note:
docs/gen3/g06_move_restriction.md; bits and counters from docs/gen3/g07_volatile_bits.md section 1.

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
  user's move slots except Struggle (:9509-9515); onFoeBeforeMove priority 4 fails a foe move (not Struggle) that the
  user hasMove (:9516-9522).
- Spite, data/mods/gen3/moves.ts:580-590 (flags data/mods/gen4/moves.ts:1277-1280): random(2,6) = 2..5 PP off the
  target's lastMove through deductPP; fails if no lastMove or deductPP returns 0. deductPP (sim/pokemon.ts:909-923)
  takes the FIRST slot with that id (getMoveData, :711-719), returns 0 at 0 PP, and clamps at 0.
- Grudge, data/mods/gen8/moves.ts:328-331 (isNonstandard null only) over data/moves.ts:7889-7928: volatile; onFaint
  (:7904-7917): if the source is alive, the effect is a Move without flags.futuremove and the source has a lastMove,
  every source slot with that id goes to 0 PP; onBeforeMove priority 100 removes it (:7918-7922).
- Request: each request clears every slot's `disabled` and reruns DisableMove (sim/battle.ts:1719-1732), so these masks
  are derived from state at request time. Imprison's slots are disabled `'hidden'` (data/moves.ts:9512), which the
  request shows as enabled for the last active (sim/pokemon.ts:1046-1048 with restrictData), but chooseMove calls
  getMoves() without restrictData (sim/side.ts:629), so a hidden-disabled move is rejected (:740-756) and, when none is
  left, the choice becomes Struggle (:709-720). The legal set therefore excludes imprisoned moves.
- Move identity: every Hidden Power slot has id 'hiddenpower' (sim/pokemon.ts:378-380) and hasMove folds
  'hiddenpower<type>' to it (:1637-1646). The engine vocabulary carries typed aliases (gpu_engine/generate_teams.cjs:61),
  so every comparison here goes through `canon`, which maps all Hidden Power ids to one id.
- lastMove: Gen 3 uses the base runMove (no override in data/mods/gen3..gen8 scripts), which sets lastMove by moveUsed
  after BeforeMove and the PP charge (sim/battle-actions.ts:312-348); clearVolatile resets it (sim/pokemon.ts:1564).
  `BattleState.last_move` is written at exactly that point with the caller move (gpu_engine/transition.py:1217-1228),
  zeroed on departure (gpu_engine/entry.py:113-117), at a faint (transition.py:3137-3138) and for a Baton recipient
  (gpu_engine/baton.py:43-44). These functions take it as `last_move`.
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
# mustrecharge 11 (data/conditions.ts:367), slp 10 (data/mods/gen4/conditions.ts:38), frz 10 (data/conditions.ts:96),
# Truant 9 (data/abilities.ts:5199), flinch 8 (data/conditions.ts:201), confusion 3 (:179), attract 2
# (data/moves.ts:742), par 1 (data/conditions.ts:39), Destiny Bond -1 (data/moves.ts:3514).
BEFORE_MOVE_PRIORITY = {"grudge": 100, "disable": 7, "imprison": 4, "taunt": 0}
# Baton Pass (copyVolatileFrom skips noCopy conditions, sim/pokemon.ts:1272): Grudge and Taunt are copied; Torment
# (data/moves.ts:19719), Imprison (:9505) and Disable (:3671) are not.
BATON_COPY_BITS = GRUDGE
BATON_COPY_LEAVES = ("taunt_counter",)


class RestrictionTable(NamedTuple):
    kind: jax.Array       # [M] int32, NONE or the member's kind
    is_status: jax.Array  # [M] bool, metadata category == "Status" (Taunt's mask and BeforeMove)
    canon: jax.Array      # [M] int32, move identity for comparisons (all Hidden Power ids share one value)
    struggle: jax.Array   # [] int32, the Struggle id (-1 when the vocabulary has none)


class MaskTerms(NamedTuple):
    taunt: jax.Array     # [...,4] bool, slot removed by Taunt
    torment: jax.Array   # [...,4] bool, slot removed by Torment
    imprison: jax.Array  # [...,4] bool, slot removed by a foe's Imprison
    allowed: jax.Array   # [...,4] bool, ~(taunt | torment | imprison): AND this into usable_moves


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
    counter: jax.Array   # [...] int32, disable_counter
    disabled: jax.Array  # [...,4] bool, the `disabled` slot mask
    started: jax.Array
    failed: jax.Array


class DisableTick(NamedTuple):
    counter: jax.Array
    disabled: jax.Array
    ended: jax.Array


class Spite(NamedTuple):
    pp: jax.Array        # [...,4] int32, the target's PP after the deduction
    deducted: jax.Array  # [...] int32, PP removed (the -activate amount), 0 on failure
    failed: jax.Array    # [...] bool


class GrudgeFaint(NamedTuple):
    pp: jax.Array         # [...,4] int32, the attacker's PP after the hook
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


def mask_terms(table, move_ids, *, taunt_counter, volatile, last_move, foe_volatile, foe_moves, foe_alive=True):
    """The request-mask terms of Taunt, Torment and Imprison for the active's four slots.

    `move_ids` [...,4] are the active's slots; `taunt_counter`, `volatile`, `last_move` the active's leaves;
    `foe_volatile`, `foe_moves` [...,4] and `foe_alive` the opposing active's. Disable is not here: its slots are the
    existing `disabled` leaf, which usable_moves already removes. The wire batch ANDs `allowed` into usable_moves after
    the PP / Disable / Choice / Encore terms and before the charge and recharge hard-lock overrides, so a hard lock still
    wins; when nothing is left, legal_actions already offers Struggle (gpu_engine/state.py:240), as Showdown does.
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
    return MaskTerms(taunt, torment, imprison, ~(taunt | torment | imprison))


def before_move_block(table, move, *, taunt_counter, move_ids, disabled, foe_volatile, foe_moves, foe_alive=True):
    """The three BeforeMove failures for the move about to run (`move`: the queued move after Encore's override, i.e.
    the caller; a Sleep Talk call is not re-checked, useMove runs no BeforeMove).

    Each is computed independently; the wire batch applies them in BEFORE_MOVE_PRIORITY order against the existing
    gates (Disable 7 after flinch 8, Imprison 4 before confusion 3, Taunt 0 after paralysis 1). `disabled` [...,4] is
    the active's existing leaf: the disabled id is the id of any disabled slot (onDisableMove disables every slot with
    it, so the slots and the recorded id agree while the volatile lasts).
    """
    move = _i(move)
    real = (move > 0) & (move != table.struggle)
    taunt = (_i(taunt_counter) > 0) & table.is_status[move] & (move > 0)
    disable = jnp.any(_b(disabled) & _matches(table, move_ids, move), axis=-1) & real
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


def disable_start(table, roll, *, hit, last_move, move_ids, pp, counter, disabled, will_move):
    """Disable on the target. `hit`: the move passed its 55 accuracy roll and Protect. `roll` is the user's
    draws[s][7] in [0,4). `last_move`, `move_ids` [...,4], `pp` [...,4], `counter` and `disabled` [...,4] are the
    target's; `will_move` is queue.willMove(target): its move action is still pending this turn.

    Fails (no state change): no lastMove or Struggle (onTryHit); Disable already active (no onRestart); no slot with
    the lastMove id; that first slot at 0 PP. Else duration = 2 + roll, +1 when the target will not move again this turn,
    and every slot with the id is disabled.
    """
    hit, last, move_ids, counter = _b(hit), _i(last_move), _i(move_ids), _i(counter)
    match = _matches(table, move_ids, last)
    first = jnp.argmax(match, axis=-1)
    first_pp = jnp.take_along_axis(_i(pp), first[..., None], axis=-1)[..., 0]
    started = (hit & (last > 0) & (last != table.struggle) & (counter == 0) & jnp.any(match, axis=-1)
               & (first_pp > 0))
    duration = DISABLE_MIN + _i(roll) + jnp.where(_b(will_move), 0, 1)
    return DisableStart(jnp.where(started, duration, counter), jnp.where(started[..., None], match, _b(disabled)),
                        started, hit & ~started)


def disable_tick(counter, disabled, *, eligible):
    """The unnumbered-tail Residual visit (order removed by gen3 :210-211): duration - 1; at 0 Disable ends
    (-end|X|Disable) and the slot mask clears."""
    c = _i(counter)
    ticking = _b(eligible) & (c > 0)
    ended = ticking & (c == 1)
    return DisableTick(jnp.where(ticking, c - 1, c), jnp.where(ended[..., None], False, _b(disabled)), ended)


def remap_disabled(table, *, old_moves, old_disabled, new_moves, counter):
    """The `disabled` mask after the holder's move slots change while Disable lasts (Transform).

    Showdown keeps the disable volatile with its recorded id and re-disables, at every request, the slots of the new
    move set with that id (sim/battle.ts:1719-1732, data/moves.ts:3710-3716). gpu_engine/transform.py:101 writes all
    False today; the wire batch replaces that with this. The recorded id is the id of any old disabled slot.
    """
    old_moves, new_moves = _i(old_moves), _i(new_moves)
    old_disabled = _b(old_disabled)
    has = jnp.any(old_disabled, axis=-1) & (_i(counter) > 0)
    recorded = jnp.take_along_axis(old_moves, jnp.argmax(old_disabled, axis=-1)[..., None], axis=-1)[..., 0]
    return has[..., None] & _matches(table, new_moves, recorded)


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
    """Spite on the target. `hit`: the move passed its 100 accuracy roll and Protect. `roll` is the user's draws[s][7]
    in [0,4): amount 2 + roll off the FIRST slot whose id is the target's lastMove, clamped at 0. Fails with no lastMove,
    no such slot, or that slot at 0 PP (deductPP returns 0)."""
    hit, last, move_ids, pp = _b(hit), _i(last_move), _i(move_ids), _i(pp)
    match = _matches(table, move_ids, last)
    first = jnp.argmax(match, axis=-1)
    first_pp = jnp.take_along_axis(pp, first[..., None], axis=-1)[..., 0]
    ok = hit & jnp.any(match, axis=-1) & (first_pp > 0)
    deducted = jnp.where(ok, jnp.minimum(SPITE_MIN + _i(roll), first_pp), 0)
    slot = jnp.arange(pp.shape[-1]) == first[..., None]
    return Spite(jnp.where(slot & ok[..., None], pp - deducted[..., None], pp), deducted, hit & ~ok)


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


def grudge_on_faint(table, *, holder_volatile, by_move, source_hp, source_last_move, source_moves, source_pp,
                    future_move=False):
    """Grudge's onFaint for a fainting holder. `by_move`: the faint's effect is a Move (an attacker's hit; not
    residual, recoil, a confusion self-hit, Destiny Bond or an item); `future_move` excludes a Future Sight / Doom Desire
    hit; `source_hp` is the attacker's HP when the faint is processed; `source_last_move`, `source_moves` [...,4] and
    `source_pp` [...,4] are the attacker's. Every slot with the lastMove id goes to 0 PP."""
    armed = (_has(holder_volatile, GRUDGE) & _b(by_move) & ~_b(future_move) & (_i(source_hp) > 0)
             & (_i(source_last_move) > 0))
    match = _matches(table, source_moves, source_last_move) & armed[..., None]
    return GrudgeFaint(jnp.where(match, 0, _i(source_pp)), jnp.any(match, axis=-1))
