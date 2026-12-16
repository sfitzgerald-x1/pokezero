"""Gen 3 residual volatiles: Ingrain, Nightmare, Curse (the Ghost form) and Memento.

Module only (Gen 3 batch M09b-mod): a pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch (W13) connects the functions to the move-use site, to three new order-10 residual kinds, to the
sleep-cure sites, the faint clear, departure and Baton Pass. Design note: docs/gen3/g07_volatile_bits.md (bits 3, 18
and 19 of `BattleState.volatile`; this group adds no counter leaf).

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Ingrain, data/moves.ts:9614-9645 with data/mods/gen4/moves.ts:699-706 (residual order 10, subOrder 1). Accuracy
  true, target self (:9616, :9641). volatileStatus 'ingrain' (:9623); addVolatile fails on an existing one (no
  onRestart, sim/pokemon.ts:2006-2008). onResidual heals `baseMaxhp / 16` (:9629-9631) through battle.heal: a value
  in (0, 1] becomes 1, then trunc (sim/battle.ts:2301-2302); nothing at full HP (:2308, sim/pokemon.ts:1668); capped
  at max HP (sim/pokemon.ts:1670-1673). onTrapPokemon traps (:9632-9634) and onDragOut returns null (:9636-9639):
  both are already the engine's ROOTED gates (gpu_engine/state.py:244-252, gpu_engine/phazing.py:59). Gen 3 Ingrain
  does not ground its holder (sim/pokemon.ts:2173, `gen >= 4`). Baton Pass copies it (no noCopy;
  sim/pokemon.ts:1267-1274 skips only noCopy conditions).
- Nightmare, data/moves.ts:12706-12734 with data/mods/gen3/moves.ts:458-461 (accuracy true) and
  data/mods/gen4/moves.ts:987-994 (residual order 10, subOrder 7). flags protect, mirror, metronome (:12715): Protect
  blocks it and there is no bypasssub, so a Substitute fails it (data/mods/gen4/moves.ts:1309-1318: a Status move
  has no damage, TryPrimaryHit returns null). onStart returns false unless the target's status is slp (:12719-12722;
  Comatose does not exist in Gen 3). onResidual deals `baseMaxhp / 4` (:12725-12728) through battle.damage, clamped
  to at least 1 (sim/battle.ts:2147, :2162) and to the HP (sim/pokemon.ts:1621-1626). noCopy (:12718). It ends when
  the sleep ends: cureStatus and clearStatus remove it (sim/pokemon.ts:1700, :1780), and a new sleep's onStart
  removes it (data/mods/gen3/conditions.ts:16-18). The residual itself does not re-check sleep.
- Curse, data/moves.ts:3269-3311 with data/mods/gen4/moves.ts:268-288 (gen4's onModifyMove replaces data/moves.ts
  and data/mods/gen8/moves.ts:98's; target "normal" from data/mods/gen7/moves.ts:117-120 and data/moves.ts:3307).
  Accuracy true (:3271); gen4 flags `{metronome: 1}` only (:270): no protect flag (Protect does not block it) and no
  bypasssub. A non-Ghost user takes self boosts atk +1, def +1, spe -1 (:272-276): that is the existing effects.py row
  (effects.CURSE_BOOSTS) and stays there. A Ghost user (source.hasType('Ghost')): against a Substitute onModifyMove
  deletes volatileStatus and onHit (:277-280) and the Substitute then fails the Status move (data/mods/gen4/moves.ts:
  1309-1318), so nothing happens and no HP is paid; onTryHit fails against an already cursed target (data/moves.ts:
  3291-3293), again with no HP cost; otherwise runMoveEffects adds the volatile to the target first
  (sim/battle-actions.ts:1295-1298), then onHit pays `directDamage(source.maxhp / 2)` (data/moves.ts:3295-3297):
  clamped to at least 1 (sim/battle.ts:2249) and to the HP (sim/pokemon.ts:1621-1626), so the user can faint.
  Residual: `baseMaxhp / 4` (data/moves.ts:3303-3305) at order 10, subOrder 8 (data/mods/gen4/moves.ts:283-286).
  Baton Pass copies it (no noCopy).
- Memento, data/moves.ts:11630-11648 with data/mods/gen3/moves.ts:395-398 (accuracy true). flags protect, mirror,
  metronome (:11638): Protect blocks it; no bypasssub, so a Substitute fails it (TryPrimaryHit null; the target is
  then `false` and runMoveEffects skips it, selfdestruct included, sim/battle-actions.ts:1250-1251). boosts atk -2,
  spa -2 (:11639-11642) applied by battle.boost (sim/battle-actions.ts:1256-1259), then `selfdestruct: "ifHit"`
  (:11643) faints the user whenever damage[i] is not false (sim/battle-actions.ts:1346-1348), whatever the boost
  result: a target at -6, a Clear Body / White Smoke / Hyper Cutter holder or a Mist side still costs the user.
  Damp does not block Memento (it lists only Explosion / Self-Destruct, gpu_engine/self_destruct.py:16).

Not represented here (no engine state yet, inputs default to "absent"): semi-invulnerability (M04) arrives through
the step's own `hit` lane; Snatch on Ingrain (M15); Mist (M05) is the `mist` input of memento_use.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m
from .state import ROOTED  # volatile bit 3 (g07 table 1.1): defined once, in state.py; not redefined here

# g07_volatile_bits.md section 1.1 (binding allocation): bit 18 nightmare, bit 19 curse. Defined here, once; the wire
# batch keeps them here or moves them to state.py (g07 rule 5), never both.
NIGHTMARE = 1 << 18  # 262144
CURSED = 1 << 19     # 524288

INGRAIN_MOVES = ("ingrain",)
NIGHTMARE_MOVES = ("nightmare",)
CURSE_MOVES = ("curse",)
MEMENTO_MOVES = ("memento",)
MEMBERS = INGRAIN_MOVES + NIGHTMARE_MOVES + CURSE_MOVES + MEMENTO_MOVES
# data/moves.ts:11639-11642 Memento boosts {atk: -2, spa: -2}, in the engine's stage order Atk,Def,SpA,SpD,Spe,Acc,Eva.
MEMENTO_BOOSTS = (-2, 0, -2, 0, 0, 0, 0)

# Residual placement: Showdown order 10 (the engine's order-10 list, gpu_engine/residual_order.py) and subOrder.
RESIDUAL_ORDER = 10
RESIDUAL_SUBORDER = {
    "ingrain": 1,    # data/mods/gen4/moves.ts:703-704
    "nightmare": 7,  # data/mods/gen4/moves.ts:991-992
    "curse": 8,      # data/mods/gen4/moves.ts:284-285
}
# Residual fractions of baseMaxhp (the engine's max_hp): Ingrain heals 1/16, Nightmare and Curse deal 1/4.
INGRAIN_HEAL_DEN = 16  # data/moves.ts:9630
NIGHTMARE_DEN = 4      # data/moves.ts:12727
CURSE_DEN = 4          # data/moves.ts:3304
CURSE_COST_DEN = 2     # data/moves.ts:3296, source.maxhp / 2

# Bits Baton Pass carries (copyVolatileFrom skips noCopy only, sim/pokemon.ts:1267-1274): ingrain and curse have no
# noCopy, nightmare has (data/moves.ts:12718). The wire batch ORs BATON_COPY into gpu_engine/baton.py:42's mask.
BATON_COPY = ROOTED | CURSED
# clearVolatile at a faint or departure empties all three (sim/pokemon.ts clearVolatile; entry.depart already zeroes
# the whole mask). The wire batch adds FAINT_CLEAR to the faint block's mask (gpu_engine/transition.py:3147-3148).
FAINT_CLEAR = ROOTED | NIGHTMARE | CURSED


class ResidualVolatileTable(NamedTuple):
    ingrain: jax.Array         # [M] bool, volatileStatus ingrain on the user
    nightmare: jax.Array       # [M] bool, volatileStatus nightmare on a sleeping target
    curse: jax.Array           # [M] bool, Curse: the Ghost form here (the non-Ghost form is effects.curse / self_boosts)
    memento: jax.Array         # [M] bool, target drop then selfdestruct ifHit
    memento_boosts: jax.Array  # [M,7] int32, Memento's target stage changes (zero on other rows)
    ghost_type: jax.Array      # [] int32, the Ghost type index (-1 when the vocabulary has no Ghost type)


class VolatileUse(NamedTuple):
    """One move's effect on a holder's volatile mask."""
    volatile: jax.Array  # [B] uint32, the holder's mask after the use
    started: jax.Array   # [B] bool, the volatile was added (-start line)
    failed: jax.Array    # [B] bool, the move executed and reached its effect but failed (-fail, no state change)


class CurseUse(NamedTuple):
    ghost: jax.Array            # [B] bool, the executing Curse is the Ghost form (the step keeps the user's stages)
    target_volatile: jax.Array  # [B] uint32
    user_hp: jax.Array          # [B] int32, after the maxhp/2 cost
    started: jax.Array          # [B] bool, the target was cursed and the user paid
    failed: jax.Array           # [B] bool, Ghost form reached its effect but failed (cursed target or Substitute)
    cost: jax.Array             # [B] int32, HP the user lost


class MementoUse(NamedTuple):
    target_boosts: jax.Array  # [B,7] int32
    user_hp: jax.Array        # [B] int32, 0 where Memento landed
    lands: jax.Array          # [B] bool, the move hit its target: drop attempted and the user faints
    blocked: jax.Array        # [B] bool, an ability blocked a nonzero capped drop (-fail [from] ability: reveal)


class ResidualHp(NamedTuple):
    hp: jax.Array      # [B] int32
    amount: jax.Array  # [B] int32, HP healed (Ingrain) or lost (Nightmare, Curse)


def from_metadata(metadata):
    """Name-keyed rows from the vocabulary (generate_teams.cjs emits no volatileStatus column)."""
    names = metadata["vocabulary"]["moves"]
    types = metadata["vocabulary"]["types"]
    member = lambda chosen: jnp.asarray([name in chosen for name in names], bool)
    boosts = jnp.asarray([MEMENTO_BOOSTS if name in MEMENTO_MOVES else (0,) * 7 for name in names],
                         jnp.int32).reshape(len(names), 7)
    return ResidualVolatileTable(
        member(INGRAIN_MOVES), member(NIGHTMARE_MOVES), member(CURSE_MOVES), member(MEMENTO_MOVES), boosts,
        jnp.asarray(types.index("ghost") if "ghost" in types else -1, jnp.int32))


def _bit(volatile, bit):
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(bit)) != 0


def _with_bit(volatile, bit, where):
    v = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(jnp.asarray(where, bool), v | jnp.uint32(bit), v)


def _without_bit(volatile, bit, where):
    v = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(jnp.asarray(where, bool), v & jnp.uint32(~bit & 0xffffffff), v)


def _unblocked(target_substitute_hp):
    # None of the four members has bypasssub in its Gen 3 view (see the module docstring), so any Substitute fails them.
    return jnp.asarray(target_substitute_hp, jnp.int32) == 0


# ---------------------------------------------------------------------------------------------------- move use


def ingrain_use(table, move, *, volatile, acts):
    """Ingrain on the user: set ROOTED, or fail if it is already set (addVolatile without onRestart).

    `volatile` is the USER's mask [B]; `acts` the step's "this move executes" lane (after the BeforeMove gates). Target
    self and accuracy true: no accuracy roll, Protect or Substitute gate applies.
    """
    used = jnp.asarray(acts, bool) & table.ingrain[move]
    had = _bit(volatile, ROOTED)
    return VolatileUse(_with_bit(volatile, ROOTED, used & ~had), used & ~had, used & had)


def nightmare_use(table, move, *, target_volatile, target_status, target_hp, target_substitute_hp, hit, acts):
    """Nightmare on the foe: only an asleep, living target without a Substitute and without nightmare gets it.

    `hit` is the step's lane after accuracy (true for this move) and Protect (flags.protect blocks it). The Status move
    ignores type immunity (data/mods/gen3/scripts.ts:329-331), so a Normal-type target is not immune to this Ghost move.
    """
    reached = (jnp.asarray(acts, bool) & jnp.asarray(hit, bool) & table.nightmare[move]
               & (jnp.asarray(target_hp, jnp.int32) > 0))
    starts = (reached & _unblocked(target_substitute_hp) & (jnp.asarray(target_status) == m.SLP)
              & ~_bit(target_volatile, NIGHTMARE))
    return VolatileUse(_with_bit(target_volatile, NIGHTMARE, starts), starts, reached & ~starts)


def curse_use(table, move, *, user_types, user_hp, user_max_hp, target_volatile, target_hp, target_substitute_hp,
              hit, acts):
    """Curse's Ghost form. `user_types` is the user's CURRENT types [B,2] (hasType at use).

    On success the target gets CURSED first, then the user loses max(1, floor(maxhp/2)) capped at its HP (it may faint;
    the curse stays on the target). A cursed target or a Substitute fails it with no cost. `hit` is the step's lane
    after accuracy and Protect; Curse has accuracy true and no protect flag, so today it equals `acts` for a living
    target (a semi-invulnerable target misses once M04 is wired, through the same lane).
    The non-Ghost form is untouched here: its +1 Atk, +1 Def, -1 Spe stay effects.py's row, and `ghost` tells the step
    which lanes must keep their stages (the existing branch at gpu_engine/transition.py:1944-1950).
    """
    ghost = (jnp.asarray(acts, bool) & table.curse[move]
             & jnp.any(jnp.asarray(user_types, jnp.int32) == table.ghost_type, axis=-1) & (table.ghost_type >= 0))
    reached = ghost & jnp.asarray(hit, bool) & (jnp.asarray(target_hp, jnp.int32) > 0)
    starts = reached & _unblocked(target_substitute_hp) & ~_bit(target_volatile, CURSED)
    hp = jnp.asarray(user_hp, jnp.int32)
    cost = jnp.where(starts & (hp > 0),
                     jnp.minimum(hp, jnp.maximum(1, jnp.asarray(user_max_hp, jnp.int32) // CURSE_COST_DEN)), 0)
    return CurseUse(ghost, _with_bit(target_volatile, CURSED, starts), hp - cost, starts, reached & ~starts, cost)


def memento_use(table, move, *, target_boosts, drop_block, target_hp, target_substitute_hp, user_hp, hit, acts,
                mist=False):
    """Memento: the target's Atk and SpA -2, then the user faints, whenever the move hit its target.

    `target_boosts` [B,7] are the target's stages, `drop_block` [B,7] the stages its ability protects from a foe drop
    (effects.drop_block[ability]: Clear Body, White Smoke, Hyper Cutter on Attack). `mist` [B] is a Mist side condition
    on the target's side (data/moves.ts:12093-12107 deletes every negative foe boost; M05 supplies it). The drop is
    capped first, then the TryBoost deletions (the same order as the step's Charm path, transition.py:2074-2085).
    The faint does not depend on the drop (sim/battle-actions.ts:1346-1348). Protect is in `hit`; a Substitute fails
    the whole move, so the user survives (sim/battle-actions.ts:1130, :1250-1251).
    """
    lands = (jnp.asarray(acts, bool) & jnp.asarray(hit, bool) & table.memento[move]
             & (jnp.asarray(target_hp, jnp.int32) > 0) & _unblocked(target_substitute_hp))
    drop = table.memento_boosts[move]
    old = jnp.asarray(target_boosts, jnp.int32)
    protect = jnp.asarray(drop_block, bool) | jnp.asarray(mist, bool)[..., None]
    blocked_cells = protect & (drop < 0)
    new = jnp.where(lands[..., None], jnp.clip(old + jnp.where(blocked_cells, 0, drop), -6, 6), old)
    ability_blocked = lands & jnp.any(jnp.asarray(drop_block, bool) & (drop < 0)
                                      & (jnp.clip(old + drop, -6, 6) != old), axis=-1)
    hp = jnp.asarray(user_hp, jnp.int32)
    return MementoUse(new, jnp.where(lands, 0, hp), lands, ability_blocked)


# ---------------------------------------------------------------------------------------------------- residual


def ingrain_residual(volatile, hp, max_hp, *, eligible):
    """Order 10, subOrder 1: a living ROOTED holder below max HP heals max(1, floor(maxhp/16)), capped at max HP."""
    hp = jnp.asarray(hp, jnp.int32)
    top = jnp.asarray(max_hp, jnp.int32)
    heals = jnp.asarray(eligible, bool) & _bit(volatile, ROOTED) & (hp > 0) & (hp < top)
    amount = jnp.where(heals, jnp.minimum(top - hp, jnp.maximum(1, top // INGRAIN_HEAL_DEN)), 0)
    return ResidualHp(hp + amount, amount)


def _chip(bit, den, volatile, hp, max_hp, eligible):
    hp = jnp.asarray(hp, jnp.int32)
    hurts = jnp.asarray(eligible, bool) & _bit(volatile, bit) & (hp > 0)
    amount = jnp.where(hurts, jnp.minimum(hp, jnp.maximum(1, jnp.asarray(max_hp, jnp.int32) // den)), 0)
    return ResidualHp(hp - amount, amount)


def nightmare_residual(volatile, hp, max_hp, *, eligible):
    """Order 10, subOrder 7: a living holder of NIGHTMARE loses max(1, floor(maxhp/4)), capped at its HP."""
    return _chip(NIGHTMARE, NIGHTMARE_DEN, volatile, hp, max_hp, eligible)


def curse_residual(volatile, hp, max_hp, *, eligible):
    """Order 10, subOrder 8: a living holder of CURSED loses max(1, floor(maxhp/4)), capped at its HP."""
    return _chip(CURSED, CURSE_DEN, volatile, hp, max_hp, eligible)


# ---------------------------------------------------------------------------------------------------- clears


def nightmare_after_status(volatile, status, *, sleep_started=False):
    """NIGHTMARE survives only an unbroken sleep: clear it where the holder's status is no longer slp (cureStatus /
    clearStatus, sim/pokemon.ts:1700, :1780) or where a new sleep just started (data/mods/gen3/conditions.ts:16-18).
    The wire batch calls it after every write of `status` (wake-up in before_move, Shed Skin, the status berries, Heal
    Bell, Aromatherapy, Refresh, Rest, Yawn and every sleep-inflicting path)."""
    ends = (jnp.asarray(status) != m.SLP) | jnp.asarray(sleep_started, bool)
    return _without_bit(volatile, NIGHTMARE, ends)


def clear_fainted(volatile, hp):
    """The faint's clearVolatile for this group's bits (alive holders keep them)."""
    return _without_bit(volatile, FAINT_CLEAR, jnp.asarray(hp, jnp.int32) <= 0)
