"""Gen 3 marker volatiles: Lock-On, Mind Reader, Foresight, Odor Sleuth and Minimize.

Module only (Gen 3 batch M09a-mod): a pure table builder and lane functions over explicit arrays. Nothing here is
called by the step yet; the wire batch (W11) appends the per-mon leaves `lock_on_counter` and `lock_on_target` to
BattleState and calls these functions at the set sites, the accuracy and invulnerability checks, the type-immunity
computation, the final damage stage, the residual, departure, Baton Pass and the faint clear. Design note:
docs/gen3/g07_volatile_bits.md (bits 10, 12 and 13; leaves in its section 1.2).

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/; sim/dex.ts:732-747 merges
an `inherit: true` entry's `condition` field by field over the parent's):
- Lock-On: data/moves.ts:10401-10432 (Status, Normal, pp 5, target normal, flags protect/mirror/metronome: no
  bypasssub, so a Substitute fails it, data/mods/gen4/moves.ts:1309-1318); accuracy 100 (data/mods/gen3/moves.ts:
  387-390). onTryHit fails when the USER already has lockon (:10410-10412); onHit adds lockon to the user with source =
  the target (:10413-10416). The condition: duration 2 (:10419); onSourceInvulnerability (priority 1) returns 0 and
  onSourceAccuracy returns true for the holder's moves against that one Pokemon (:10420-10426). Gen 4 sets
  `noCopy: false` (data/mods/gen4/moves.ts:763-768), so Baton Pass copies it with its duration and source
  (sim/pokemon.ts:1267-1289).
- Mind Reader: data/moves.ts:11905-11926, accuracy 100 (data/mods/gen3/moves.ts:399-402): the same onTryHit and onHit
  (adds 'lockon').
- Foresight: data/moves.ts:6098-6130, accuracy 100 (data/mods/gen3/moves.ts:321-324), flags protect/mirror/bypasssub/
  metronome (data/mods/gen4/moves.ts:536-539). volatileStatus 'foresight' on the target; no onRestart, so a second use
  fails without a change. onNegateImmunity (:6117-6119): a Ghost-type holder loses its immunity to Normal and Fighting;
  onModifyBoost (:6120-6124): a positive evasion stage reads as 0. onTryHit's miracleeye check is a Gen 4 move.
- Odor Sleuth: data/moves.ts:13000-13018, accuracy 100 (data/mods/gen3/moves.ts:462-465), flags as Foresight
  (data/mods/gen4/moves.ts:995-998): volatileStatus 'foresight', the same condition.
- Minimize: data/moves.ts:11927-11954, evasion +1 (data/mods/gen4/moves.ts:906-911), pp 20 and the condition's
  onAccuracy DELETED (data/mods/gen5/moves.ts:563-570, `onAccuracy: undefined`; sim/battle.ts:1135 skips an undefined
  handler). So in Gen 3 the minimize volatile does NOT make moves sure-hit; it only doubles damage from moves with
  flags.minimize (onSourceModifyDamage chainModify(2), data/moves.ts:11940-11944) in the final ModifyDamage event,
  after type effectiveness and before the random roll (data/mods/gen3/scripts.ts:105-130). onRestart returns null.
  Gen 3 flags.minimize holders: Astonish (data/mods/gen3/moves.ts:27-30), Extrasensory (:261-264), Needle Arm
  (:454-457) and Stomp (data/moves.ts:18047, no mod override). Body Slam's base flag is removed by
  data/mods/gen5/moves.ts:80-83. The table reads the flag from the metadata (generate_teams.cjs emits the Gen 3 flags).
- Accuracy and invulnerability in Gen 3's tryMoveHit (data/mods/gen3/scripts.ts:287-410): Invulnerability (:322-327;
  Lock-On's 0 is not `false`, and its priority 1 runs before a semi-invulnerable condition's handler, which then never
  runs: sim/battle.ts:929-938), runImmunity (:333; NegateImmunity at sim/pokemon.ts:2272-2275), evasion through
  ModifyBoost (:358-366), the Accuracy event (:384; skipped for an OHKO's failed level check at :371-376), then the
  roll only when accuracy is not `true` (:386).

WIRE CONTRACTS (the reviewer's verdict on M09a, collected in docs/gen3/WIRE-RULINGS.md; this module does not enforce
them):
- The sure-hit value needs the M02 semi-invulnerable exception and must propagate to Triple Kick's later hits and to
  delayed impacts. It must be computed against the correct source/target pair (sure_hit_pair), not a global side flag.
- Apply damage_factor through the shared final-stage multiplier (final_factor -> one final_num/final_den pair at
  mechanics.py:87-90, shared with M04's two_turn.damage_modifier), not as a second randomization over final damage.
- Copy only Lock-On and its two leaves on Baton Pass (BATON_BITS, baton_copy); preserve the original target identity;
  clear on holder departure (depart_clear), faint (faint_clear) and expiry (residual_tick).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# Volatile bits (docs/gen3/g07_volatile_bits.md section 1.1; bits 0-8 are state.py's, bit 31 is reserved).
MINIMIZE = 1024    # bit 10, volatile minimize (noCopy, data/moves.ts:11938)
FORESIGHT = 4096   # bit 12, volatile foresight, set by Foresight and Odor Sleuth (noCopy, data/moves.ts:6113)
LOCK_ON = 8192     # bit 13, volatile lockon, set by Lock-On and Mind Reader (noCopy false, data/mods/gen4/moves.ts:767)
MARKER_BITS = MINIMIZE | FORESIGHT | LOCK_ON
# Baton Pass copies only the volatiles without noCopy (sim/pokemon.ts:1272): of these three, lockon.
BATON_BITS = LOCK_ON
# lockon condition duration (data/moves.ts:10419).
LOCK_ON_DURATION = 2
# lock_on_target when no lock is held (docs/gen3/g07_volatile_bits.md section 1.2).
NO_TARGET = -1
# chainModify(2) in the final ModifyDamage event (data/moves.ts:11942).
MINIMIZE_DAMAGE = (2, 1)

LOCK_ON_MOVES = ("lockon", "mindreader")        # onHit addVolatile('lockon'): data/moves.ts:10414, :11919
FORESIGHT_MOVES = ("foresight", "odorsleuth")   # volatileStatus 'foresight': data/moves.ts:6108, :13010
MINIMIZE_MOVE = "minimize"                      # volatileStatus 'minimize': data/moves.ts:11936
# Minimize's primary boosts in stage order Atk,Def,SpA,SpD,Spe,Acc,Eva (data/mods/gen4/moves.ts:908-910).
MINIMIZE_BOOSTS = (0, 0, 0, 0, 0, 0, 1)
# onNegateImmunity: ['Normal', 'Fighting'] against a Ghost-type holder (data/moves.ts:6118).
NEGATED_ATTACK_TYPES = ("normal", "fighting")
NEGATED_DEFENDER_TYPE = "ghost"


class MarkerTable(NamedTuple):
    lock_on: jax.Array        # [M] bool, the move adds lockon to its user (Lock-On, Mind Reader)
    foresight: jax.Array      # [M] bool, the move adds foresight to its target (Foresight, Odor Sleuth)
    minimize: jax.Array       # [M] bool, the move adds minimize to its user
    self_boosts: jax.Array    # [M,7] int32, Minimize's own evasion +1 (no other row)
    minimize_flag: jax.Array  # [M] bool, the move's Gen 3 flags.minimize (metadata): doubled into a minimized target
    negated_attack: jax.Array  # [T] bool, attack types whose Ghost immunity foresight removes (Normal, Fighting)
    ghost_type: jax.Array     # [] int32, the Ghost type index, -1 when the vocabulary has none


class LockOnResult(NamedTuple):
    volatile: jax.Array  # [B] uint32, the user's mask
    counter: jax.Array   # [B] int32, the user's lock_on_counter
    target: jax.Array    # [B] int32, the user's lock_on_target
    started: jax.Array   # [B] bool, -activate|USER|move: Lock-On (or Mind Reader)|[of] TARGET
    failed: jax.Array    # [B] bool, the user already had lockon: onTryHit false (-fail)


class MarkResult(NamedTuple):
    volatile: jax.Array  # [B] uint32
    started: jax.Array   # [B] bool, the volatile was added
    failed: jax.Array    # [B] bool, it was already present (addVolatile returns false / onRestart null)


class MinimizeResult(NamedTuple):
    volatile: jax.Array  # [B] uint32, the user's mask
    boosts: jax.Array    # [B,7] int32, the user's stages after evasion +1 (capped at +6)
    started: jax.Array   # [B] bool, the minimize volatile was added
    boosted: jax.Array   # [B] bool, the evasion stage rose


class Tick(NamedTuple):
    volatile: jax.Array  # [B,2,6] uint32
    counter: jax.Array   # [B,2,6] int32
    target: jax.Array    # [B,2,6] int32
    ended: jax.Array     # [B,2,6] bool, lockon reached duration 0 this residual (silent: no onEnd)


def from_metadata(metadata):
    """Name-keyed rows for the five members; flags.minimize from the metadata move rows (generate_teams.cjs emits each
    move's Gen 3 `flags`), read the way effects.from_metadata reads `protect` (no rows: no flag)."""
    names = metadata["vocabulary"]["moves"]
    types = metadata["vocabulary"]["types"]
    rows = metadata.get("moves")
    if rows is not None and len(rows) != len(names):
        raise ValueError("move metadata/vocabulary mismatch")
    flag = ([bool(row and row.get("flags", {}).get("minimize")) for row in rows]
            if rows is not None else [False] * len(names))
    boosts = [list(MINIMIZE_BOOSTS) if name == MINIMIZE_MOVE else [0] * 7 for name in names]
    return MarkerTable(
        jnp.asarray([name in LOCK_ON_MOVES for name in names], bool),
        jnp.asarray([name in FORESIGHT_MOVES for name in names], bool),
        jnp.asarray([name == MINIMIZE_MOVE for name in names], bool),
        jnp.asarray(boosts, jnp.int32).reshape(len(names), 7),
        jnp.asarray(flag, bool),
        jnp.asarray([name in NEGATED_ATTACK_TYPES for name in types], bool),
        jnp.asarray(types.index(NEGATED_DEFENDER_TYPE) if NEGATED_DEFENDER_TYPE in types else -1, jnp.int32))


def has(volatile, bit):
    """[...] bool: the bit is set in the uint32 mask."""
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(bit)) != 0


def _set(volatile, bit, where):
    v = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(where, v | jnp.uint32(bit), v)


def _clear(volatile, bits, where):
    v = jnp.asarray(volatile, jnp.uint32)
    return jnp.where(where, v & jnp.uint32(~bits & 0xffffffff), v)


# ---- set sites (lane values of one active: the step reads them with _active and writes them with _set_active) ----

def set_lock_on(table, move, volatile, counter, target, foe_index, *, eligible):
    """Lock-On / Mind Reader on the USER's lane.

    `volatile`, `counter`, `target` [B]: the user's mask, lock_on_counter and lock_on_target. `foe_index` [B] int32:
    the target's party index (the opposing active). `eligible` [B] bool: the move executes and reaches its onTryHit:
    the accuracy-100 roll and Protect passed (the step's `acts & hit`), the target is alive and has no Substitute
    (no bypasssub; Gen 4 Substitute's TryPrimaryHit fails a Status move, data/mods/gen4/moves.ts:1309-1318). It is a
    Status move, so the Normal type's Ghost immunity does not apply (ignoreImmunity, data/mods/gen3/scripts.ts:329-331).
    A user that already holds lockon fails and keeps its lock (data/moves.ts:10410-10412), whatever the target.
    """
    mine = jnp.asarray(eligible, bool) & table.lock_on[move]
    already = has(volatile, LOCK_ON)
    start = mine & ~already
    return LockOnResult(
        _set(volatile, LOCK_ON, start),
        jnp.where(start, LOCK_ON_DURATION, jnp.asarray(counter, jnp.int32)),
        jnp.where(start, jnp.asarray(foe_index, jnp.int32), jnp.asarray(target, jnp.int32)),
        start, mine & already)


def set_foresight(table, move, target_volatile, *, eligible):
    """Foresight / Odor Sleuth on the TARGET's lane: volatileStatus 'foresight'.

    `eligible` [B] bool: the accuracy-100 roll and Protect passed and the target is alive (`acts & hit` and a living
    foe). bypasssub: a Substitute does not stop it. A target that already has foresight fails unchanged (no onRestart).
    """
    mine = jnp.asarray(eligible, bool) & table.foresight[move]
    already = has(target_volatile, FORESIGHT)
    start = mine & ~already
    return MarkResult(_set(target_volatile, FORESIGHT, start), start, mine & already)


def set_minimize(table, move, volatile, boosts, *, eligible):
    """Minimize on the USER's lane: evasion +1 (boosts, before the volatile) and volatileStatus 'minimize'.

    `boosts` [B,7] int32 in state order (Atk,Def,SpA,SpD,Spe,Acc,Eva). `eligible` [B] bool: the move executes (target
    self, accuracy true). The boost is capped at +6; an existing minimize volatile stays (onRestart null).
    """
    mine = jnp.asarray(eligible, bool) & table.minimize[move]
    old = jnp.asarray(boosts, jnp.int32)
    new = jnp.where(mine[:, None], jnp.clip(old + table.self_boosts[move], -6, 6), old)
    already = has(volatile, MINIMIZE)
    start = mine & ~already
    return MinimizeResult(_set(volatile, MINIMIZE, start), new, start, jnp.any(new != old, axis=-1))


# ---- reads in the hit path ---------------------------------------------------------------------------------------

def sure_hit(volatile, target, foe_index, *, targeted=True):
    """[B] bool: the attacker's lockon covers this target (data/moves.ts:10421-10426), from lane values.

    `volatile`, `target` [B]: the attacker's mask and lock_on_target; `foe_index` [B]: the defender's party index.
    `targeted` [B] bool: the move is aimed at that foe (a self-targeting move never meets the condition's
    `target === effectState.source`). The same value is the Accuracy override (the step ORs it into `always_hit`, and
    passes it as ohko.accuracy(sure_hit=...)) and the Invulnerability bypass (two_turn.invulnerable_miss(sure_hit=...)).
    The caller must read `volatile` and `target` from the SOURCE of this hit, not from a side-wide flag; use
    sure_hit_pair when the source is named by party identity (delayed impacts) rather than as the acting active.
    """
    return (has(volatile, LOCK_ON) & (jnp.asarray(target, jnp.int32) == jnp.asarray(foe_index, jnp.int32))
            & jnp.asarray(targeted, bool))


def sure_hit_pair(volatile, lock_on_target, source_side, source_index, target_index, *, targeted=True):
    """[B] bool: Lock-On / Mind Reader covers this (source, target) pair, read from the whole-state leaves.

    Both lockon handlers test the same pair: `source === this.effectState.target` (the holder is the hit's source)
    and `target === this.effectState.source` (the locked Pokemon is the hit's target) (data/moves.ts:10422, :10425).
    So the value is a function of one source/target pair, never of a side or a global flag:
    - `volatile` [B,2,6] uint32 and `lock_on_target` [B,2,6] int32: the BattleState leaves;
    - `source_side` int or [B] and `source_index` [B] int32: the source's side and PARTY index (the acting active for
      an ordinary move and every Triple Kick hit; the stored `future_source` party identity for a Future Sight / Doom
      Desire impact, whose source is effectState.source, data/conditions.ts:400-419);
    - `target_index` [B] int32: the party index of the Pokemon this hit lands on (for a delayed impact, the
      Pokemon now in the target slot, not the one that was there at launch);
    - `targeted` [B] bool: the hit is aimed at that foe (False for self / field / side targets).
    A source that is not active has no lock: departure zeroes its mask and depart_clear resets its leaves, a faint runs
    faint_clear (clearVolatile, sim/pokemon.ts:1549-1558), so an off-field delayed-impact source reads False. A Baton
    Pass recipient holds the copied lock as its own (copyVolatileFrom sets `target: this`, sim/pokemon.ts:1274), so it
    is that recipient's pair that is covered, with the original locked target identity.

    The one value serves every consumer: the Invulnerability bypass (two_turn.invulnerable_miss(sure_hit=...),
    onSourceInvulnerability returns 0, data/moves.ts:10420-10423), the Accuracy override (onSourceAccuracy returns true,
    :10424-10426) for the first hit, for each of Triple Kick's later hits (each runs the Accuracy event again,
    data/mods/gen3/scripts.ts:436-462) and for a delayed impact, and ohko.accuracy(sure_hit=...) together with
    ohko.accuracy(semi_invulnerable=two_turn.semi_invulnerable(...)) for the M02 exception (gen3/scripts.ts:369: a
    lower-level locked-on OHKO user hits a semi-invulnerable target).
    """
    rows = jnp.arange(volatile.shape[0])
    src = jnp.asarray(source_index, jnp.int32)
    held = volatile[rows, source_side, src]
    locked = lock_on_target[rows, source_side, src]
    return sure_hit(held, locked, target_index, targeted=targeted)


def evasion_stage(target_volatile, stage):
    """The defender's evasion stage as Gen 3's accuracy reads it: foresight's onModifyBoost turns a positive stage
    into 0 (data/moves.ts:6120-6124); a negative stage stays. Use only for the accuracy check
    (data/mods/gen3/scripts.ts:358-366), not for the stored boosts."""
    s = jnp.asarray(stage, jnp.int32)
    return jnp.where(has(target_volatile, FORESIGHT) & (s > 0), 0, s)


def effectiveness(table, type_num, type_den, move_type, defender_types, target_volatile):
    """(num, den) [B] of the move type against the defender's two types, with foresight's onNegateImmunity.

    `type_num`, `type_den` [T,T]: the step's type chart (table.type_num / table.type_den); `move_type` [B] int32 the
    resolved type; `defender_types` [B,2]. Against a foresight holder, a Normal or Fighting move's factor from a Ghost
    type becomes 1/1: runImmunity passes (sim/pokemon.ts:2272-2275) and getEffectiveness gives an immune pairing 0,
    neutral (sim/dex.ts:287-292). Every other pairing is the chart's. Same products as transition.py's num/den.
    """
    typ = jnp.asarray(move_type, jnp.int32)
    types = jnp.asarray(defender_types, jnp.int32)
    negate = has(target_volatile, FORESIGHT) & table.negated_attack[typ]
    num = jnp.ones_like(typ)
    den = jnp.ones_like(typ)
    for k in range(2):
        cleared = negate & (types[:, k] == table.ghost_type)
        num = num * jnp.where(cleared, 1, type_num[typ, types[:, k]])
        den = den * jnp.where(cleared, 1, type_den[typ, types[:, k]])
    return num, den


def damage_factor(table, move, target_volatile):
    """(num, den) [B] for the final ModifyDamage event: 2/1 when the move has flags.minimize and the defender holds
    minimize (data/moves.ts:11940-11944), else 1/1. It is a FACTOR, never a damage value: it belongs inside the one
    shared final-stage multiplier that mechanics.gen3_damage applies at its final `modify(base)` (mechanics.py:87),
    after type effectiveness and before the roll (data/mods/gen3/scripts.ts:127-130). Combine it with the other
    final-stage factors through final_factor.
    """
    doubled = table.minimize_flag[move] & has(target_volatile, MINIMIZE)
    return (jnp.where(doubled, MINIMIZE_DAMAGE[0], 1).astype(jnp.int32),
            jnp.where(doubled, MINIMIZE_DAMAGE[1], 1).astype(jnp.int32))


def final_factor(table, move, target_volatile, num=1, den=1):
    """([B] num, [B] den): the shared final-stage (ModifyDamage) pair with Minimize's factor chained in.

    `num`, `den` [B] (default 1/1): the pair already accumulated by the other final-stage handlers (two_turn.
    damage_modifier's Fly/Dig/Dive doubling). The result is the single `final_num/final_den` the damage formula applies
    once, at mechanics.py:87, before its roll. Nothing here applies a factor to damage or draws a roll: the Minimize
    doubling is never a second pass over a finished damage value (that would floor and randomize twice). Every Gen 3
    final-stage factor these modules supply is 2/1 or 1/1, so the product is exact in the Q12 chain.
    """
    f_num, f_den = damage_factor(table, move, target_volatile)
    return (jnp.asarray(num, jnp.int32) * f_num).astype(jnp.int32), (jnp.asarray(den, jnp.int32) * f_den).astype(
        jnp.int32)


# ---- whole-state bookkeeping ([B,2,6] leaves) --------------------------------------------------------------------

def residual_tick(volatile, counter, target, *, eligible):
    """The Residual event's duration decrement for lockon (no onResidual: it ticks with the other duration-only
    volatiles, like mustrecharge in transition.py's `_recharge_tick`). A counter reaching 0 ends the volatile
    silently: the bit clears and the target becomes -1. `eligible` [B] bool: the battle runs its residual."""
    c = jnp.asarray(counter, jnp.int32)
    live = jnp.asarray(eligible, bool)[:, None, None] & (c > 0)
    new = jnp.where(live, c - 1, c)
    ended = live & (new == 0)
    return Tick(_clear(volatile, LOCK_ON, ended), new,
                jnp.where(ended, NO_TARGET, jnp.asarray(target, jnp.int32)), ended)


def faint_clear(volatile, counter, target, hp):
    """clearVolatile at a faint (sim/pokemon.ts:1549-1558): a fainted holder loses all three markers and its lock."""
    gone = jnp.asarray(hp) <= 0
    return (_clear(volatile, MARKER_BITS, gone), jnp.where(gone, 0, jnp.asarray(counter, jnp.int32)),
            jnp.where(gone, NO_TARGET, jnp.asarray(target, jnp.int32)))


def depart_clear(counter, target, side, active, *, eligible):
    """Departure (entry.depart zeroes the whole volatile mask): the departing active's lock leaves reset too.
    `side` int or [B]; `active` [B] the departing party index; `eligible` [B] bool."""
    rows = jnp.arange(counter.shape[0])
    e = jnp.asarray(eligible, bool)
    return (counter.at[rows, side, active].set(jnp.where(e, 0, counter[rows, side, active])),
            target.at[rows, side, active].set(jnp.where(e, NO_TARGET, target[rows, side, active])))


def baton_copy(counter, target, side, old, new, *, eligible):
    """Baton Pass copies lockon with its duration and source (sim/pokemon.ts:1274, a shallow clone; the source is the
    foe Pokemon, so no remap). The caller adds BATON_BITS to baton.copy_to_recipient's mask for the bit itself."""
    rows = jnp.arange(counter.shape[0])
    e = jnp.asarray(eligible, bool)
    return (counter.at[rows, side, new].set(jnp.where(e, counter[rows, side, old], counter[rows, side, new])),
            target.at[rows, side, new].set(jnp.where(e, target[rows, side, old], target[rows, side, new])))


def empty_leaves(batch_size):
    """lock_on_counter (0) and lock_on_target (-1), shaped like the BattleState leaves the wire batch appends."""
    return (jnp.zeros((batch_size, 2, 6), jnp.int32), jnp.full((batch_size, 2, 6), NO_TARGET, jnp.int32))
