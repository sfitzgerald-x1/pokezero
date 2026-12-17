"""Gen 3 Snatch and Magic Coat: the turn-local `snatch` / `magiccoat` volatiles and their two hooks.

Module only (Gen 3 batch M15-mod): a pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch (W27) connects the functions to the move-use site, the PrepareHit and TryHit points of the target's
move, and the end-of-turn volatile clear. Design notes: docs/gen3/g10_callers_copy.md (sections 1.3, 2, 3.3) and the
bit allocation in docs/gen3/g07_volatile_bits.md section 1.1 (SNATCH bit 23, MAGIC_COAT bit 24).

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Snatch, data/mods/gen4/moves.ts:1233-1258 over data/moves.ts:17108-17141 (no gen3 entry; data/mods/gen7/moves.ts:
  887-890 only clears isNonstandard). Status, accuracy true (:17110), pp 10 (:17115), priority 4 (:17116), target
  self (:17137), volatileStatus 'snatch' (:17118) with condition duration 1 (:17120). Gen 3 flags are the gen4 line
  (:1235): {bypasssub, noassist, failcopycat}; `mustpressure` is dropped, so the use itself never pays Pressure
  (sim/pokemon.ts:842-876: a self-target move's pressureTargets is the user itself, and Pressure skips
  target === source, data/mods/gen4/abilities.ts:378).
  The condition's onAnyPrepareHit (gen4 :1238-1256; priority -1 from data/moves.ts:17124 through `inherit: true`):
  when ANY Pokemon's move with flags.snatch reaches the PrepareHit event, the holder removes its volatile (:1244),
  pays Pressure on its own Snatch (:1247-1252), then `useMove(move.id, snatchUser)` (:1254) and the original move
  returns null (:1255), i.e. it does nothing further. The gen4 override drops the base `move.sourceEffect ===
  'snatch'` guard (data/moves.ts:17128 versus gen4 :1241).
- Magic Coat, data/mods/gen4/moves.ts:810-826 over data/moves.ts:10698-10744 (data/mods/gen5/moves.ts:521-536 only
  touches onAllyTryHitSide, which gen4 deletes; data/mods/gen8/moves.ts:398-401 only isNonstandard). Status, accuracy
  true (:10700), pp 15 (:10705), priority 4 (:10706), flags {metronome} (:10707), target self (:10740),
  volatileStatus 'magiccoat' (:10708) with condition duration 1 (:10710), onTryHitPriority 2 (:10717).
  The gen4 onTryHit (:814-823): unless target === source, move.hasBounced, or !move.flags.reflectable, the holder
  removes its volatile (:818) and uses a copy with hasBounced = true against the move's user (:819-821); the
  original returns null (:822). Gen 4 drops the base isSemiInvulnerable() exception (data/moves.ts:10719) and the
  side handler (`onAllyTryHitSide: undefined`, gen4 :824).
- Where the two hooks sit in Gen 3 (data/mods/gen3/scripts.ts):
  * PrepareHit is the first thing tryMoveHit does (:292-293), after useMoveInner's PP / Pressure (:196-210) and
    TryMove (:212-215), and before the move's own Try (onTry, :302), Invulnerability (:322), the accuracy roll
    (:386) and TryHit (:391). runEvent('PrepareHit', user, ...) collects onAny handlers from the user's foes
    (sim/battle.ts:1084-1087), so the opposing Snatch holder sees it. The move's OWN onPrepareHit runs first
    (singleEvent, scripts.ts:292) and a failure there short-circuits before the holder sees the event.
  * TryHit runs only after a passed accuracy roll (:386-391), and BEFORE the natural-immunity return (:398-401):
    a reflectable move into a naturally immune Magic Coat holder (Thunder Wave into a Ground type) is still
    bounced. Substitute is onTryPrimaryHit in the Gen 3 view (data/mods/gen4/moves.ts:1305-1309), which runs later,
    in moveHit, so a holder's Substitute does not stop the bounce. Soundproof's onTryHit has no priority
    (data/mods/gen7/abilities.ts:98-106, default 0 < Magic Coat's 2), so a sound move is bounced first.
  * Side and field moves (targets all / foeSide / allySide / allyTeam) never reach TryHit (scripts.ts:306-320 run
    TryHitSide / TryHitField and return), and the Gen 3 Magic Coat has no side handler, so those cannot bounce. In
    Gen 3 Spikes carries no reflectable flag anyway (data/mods/gen4/moves.ts:1265). Every OTHER target kind reaches
    TryHit per target: `normal` through the single-target branch (scripts.ts:254-267) and `allAdjacentFoes` through
    the spread branch, which calls tryMoveHit once for each target (scripts.ts:232-252; in singles that is the one
    foe). So the reflectable allAdjacentFoes moves Growl, Leer, String Shot, Sweet Scent and Tail Whip ARE bounced,
    exactly like a `normal` move. No function here reads a move's target kind: eligibility is the reflectable flag
    alone, and the wire batch must not filter the bounce to target `normal`.
- The called move: useMove without a sourceEffect option takes `this.battle.effect` (the snatch / magiccoat
  condition) as sourceEffect (scripts.ts:141), which has no `pp`, so useMoveInner charges no PP and no Pressure for
  the stolen or bounced move (:198-210). It runs the full tryMoveHit again, including its own accuracy roll for a
  bounced move (:386).
- Pressure at the steal: runEvent('DeductPP', source = the original user, snatchUser, Snatch) reaches the original
  user's Pressure (data/mods/gen4/abilities.ts:377-380: returns 1 unless target === source); the holder then
  deductPP('snatch', 1) (sim/pokemon.ts:909-922: first slot holding that move, no-op at 0 PP or without the slot,
  clamped at 0).
- Duration 1: the Residual field event decrements and ends it (sim/battle.ts:530-537). No move is used between the
  start of the residual and the next turn, so clearing at the end of the ordinary turn (next to FLINCH,
  gpu_engine/transition.py:3213-3214) is the same for every later hook. Departure zeroes the whole mask
  (gpu_engine/entry.py, design note g07 rule 1).
- Snatch dispatches more than self buffs. Every flags.snatch move reaches PrepareHit, side and team moves included:
  useMoveInner sends targets all / foeSide / allySide / allyTeam to tryMoveHit too (scripts.ts:228-229), and
  PrepareHit is tryMoveHit's first step (:292-293). So the team moves Aromatherapy and Heal Bell (allyTeam), the
  side moves Light Screen, Mist, Reflect and Safeguard (allySide), and Psych Up (target normal, snatchable in Gen 3 by
  data/mods/gen4/moves.ts:1061) are stolen like Swords Dance. The holder runs `useMove(move.id, snatchUser)` with NO
  target option (data/mods/gen4/moves.ts:1254), so the stolen move is dispatched as the NEW user with FRESH target
  selection: useMoveInner calls getRandomTarget(snatcher, move) (scripts.ts:151-154; sim/battle.ts:2534-2542 returns
  the snatcher itself for self / all / allySide / allyTeam and, in singles, the snatcher's foe otherwise). A stolen
  team / side move therefore affects the SNATCHER's side and party; a stolen Psych Up copies the boosts of the
  snatcher's foe, i.e. the original user. `steal` reads only the snatch flag (never the target kind), so all seven
  are stolen at the helper level; the target selection itself is the wire batch's (this module has no helper for it).

WIRE CONTRACTS (reviewer verdict, M15 items 1 and 4; not implemented here, the wire batch must honour them):
1. Order. Snatch's hook runs in this order: TryMove (scripts.ts:212-215), then the move's OWN PrepareHit
   (singleEvent, :292), then Snatch's PrepareHit (runEvent, :293), and only then the original move's Try gates (onTry,
   :302, and every move-specific gate the engine adds there, e.g. Rest, Stockpile, Swallow, Damp-style checks). The
   original user's move is NOT rejected by its own Try gates before Snatch sees it: an original user with three
   Stockpile layers can still have Stockpile stolen, and a full-HP original user's Rest can still be stolen.
2. The stolen move's gates re-run for the snatcher: useMove runs the full useMoveInner / tryMoveHit again with the
   holder as user, so Stockpile / Swallow / Rest test the SNATCHER's layers and HP, not the original user's.
3. Pressure. Snatch alone has the extra deduction: when the ORIGINAL user has Pressure, one PP comes off the holder's
   own Snatch slot at the steal (data/mods/gen4/moves.ts:1247-1252; data/mods/gen4/abilities.ts:377-380;
   steal_pressure_pp). The stolen and the bounced move themselves pay no PP and no Pressure (scripts.ts:198-210).
4. Both setters keep priority +4, one use consumes the volatile, and duration 1 clears it at the residual. Magic Coat
   follows a successful original accuracy roll, precedes the natural-immunity rejection and Soundproof, and precedes
   Substitute; the bounced copy rolls its own accuracy and carries hasBounced.
5. Neither redirect is a fresh runMove: both go through actions.useMove (gen4 :1254, :821), not runMove, so the
   holder gets no runMove-level step (no BeforeMove, no PP charge, no per-runMove action count); only useMoveInner's
   own effects apply (e.g. lastMoveUsed, scripts.ts:145).

Engine inputs (explicit arguments; the wire batch passes the step's lanes): `volatile` leaves are the uint32 mask
`BattleState.volatile` (gpu_engine/state.py:63, uint32 at :145) of one active per lane, [B]. Moves are vocabulary
ids. A lane is one battle.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# docs/gen3/g07_volatile_bits.md section 1.1: bit 23 SNATCH, bit 24 MAGIC_COAT (turn-local, cleared at turn end,
# at switch-out and at a faint; never Baton-passed).
SNATCH = 1 << 23       # 8388608
MAGIC_COAT = 1 << 24   # 16777216
TURN_LOCAL = SNATCH | MAGIC_COAT
# The move that sets each bit: volatileStatus 'snatch' (data/moves.ts:17118), 'magiccoat' (data/moves.ts:10708).
SETTER_BITS = {"snatch": SNATCH, "magiccoat": MAGIC_COAT}
# condition.duration: data/moves.ts:17120 (snatch), :10710 (magiccoat).
DURATION = 1
# data/mods/gen4/abilities.ts:377-380: Pressure's onDeductPP returns 1.
PRESSURE_EXTRA_PP = 1
# No Snatch in the vocabulary: no move slot can match.
NO_MOVE = -1


class ReflectStealTable(NamedTuple):
    snatchable: jax.Array   # [M] bool, Gen 3 flags.snatch (stolen by an opposing Snatch at PrepareHit)
    reflectable: jax.Array  # [M] bool, Gen 3 flags.reflectable (bounced by a Magic Coat holder at TryHit)
    sets_bit: jax.Array     # [M] uint32, SNATCH on snatch, MAGIC_COAT on magiccoat, 0 elsewhere
    snatch_move: jax.Array  # [] int32, vocabulary id of snatch (the slot Pressure charges), NO_MOVE if absent


class Use(NamedTuple):
    volatile: jax.Array  # [B] uint32, the user's mask after the use
    started: jax.Array   # [B] bool, the volatile was added (-singleturn line)
    failed: jax.Array    # [B] bool, the volatile was already present: addVolatile returns false


class Steal(NamedTuple):
    stolen: jax.Array           # [B] bool, the holder runs the move instead; the original does nothing further
    holder_volatile: jax.Array  # [B] uint32, the holder's mask after the steal (SNATCH removed on stolen lanes)


class Bounce(NamedTuple):
    bounced: jax.Array          # [B] bool, the holder uses the move back at the user; the original stops
    holder_volatile: jax.Array  # [B] uint32, the holder's mask after the bounce (MAGIC_COAT removed on bounced lanes)


def _flag(row, key):
    return bool(((row or {}).get("flags") or {}).get(key))


def from_metadata(metadata):
    """Rows from each move's Gen 3 `flags` (generate_teams.cjs:75-81 emits `flags: m.flags` from Dex.mod('gen3')),
    not from a hand list: Gen 3 overrides the flags of Taunt, Disable, Tickle and Spikes, among others."""
    names = metadata["vocabulary"]["moves"]
    rows = metadata["moves"]
    if len(rows) != len(names):
        raise ValueError("move metadata/vocabulary mismatch")
    for i, row in enumerate(rows):
        if row is not None and row.get("id") != names[i]:
            raise ValueError("move table is not vocabulary ordered")
    return ReflectStealTable(
        jnp.asarray([_flag(row, "snatch") for row in rows], bool),
        jnp.asarray([_flag(row, "reflectable") for row in rows], bool),
        jnp.asarray([SETTER_BITS.get(name, 0) for name in names], jnp.uint32),
        jnp.asarray(names.index("snatch") if "snatch" in names else NO_MOVE, jnp.int32))


def _has(volatile, bit):
    return (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(bit)) != 0


def use(table, move, volatile, *, acts):
    """Snatch / Magic Coat executes: add its turn-local volatile to the user (target self).

    `acts` is the step's "this move executes" lane (after BeforeMove, PP and Sleep Talk resolution). Neither move has
    a protect flag (data/mods/gen4/moves.ts:1235, data/moves.ts:10707) or an accuracy roll (accuracy true), so nothing
    else gates it. A volatile already present makes addVolatile return false (sim/pokemon.ts:2006-2007: neither
    condition has onRestart); in singles that needs two uses in one turn, which cannot happen, so `failed` is a guard.
    Other moves leave the mask unchanged.
    """
    v = jnp.asarray(volatile, jnp.uint32)
    bit = table.sets_bit[move]
    setter = jnp.asarray(acts, bool) & (bit != 0)
    present = (v & bit) != 0
    started = setter & ~present
    return Use(jnp.where(started, v | bit, v), started, setter & present)


def steal(table, move, holder_volatile, *, reaches_prepare_hit, holder_alive=True):
    """Snatch's onAnyPrepareHit for one actor's move (data/mods/gen4/moves.ts:1238-1256).

    `move` is the move that runs (after Sleep Talk resolution). `reaches_prepare_hit` is "the move got to
    runEvent('PrepareHit')": it executes, passed TryMove (Damp) and its own onPrepareHit, and has a target
    (data/mods/gen3/scripts.ts:175-215, :292). `holder_volatile` is the OPPOSING active's mask; `holder_alive` its
    HP > 0 (a fainted holder is not on the field, and the faint clears its volatiles). The user's own Snatch cannot
    matter in singles: the user's one action this turn was Snatch itself, which has no snatch flag (INFERRED from
    data/mods/gen4/moves.ts:1235 and one action per turn). A stolen lane must not run the original move's effect;
    the wire batch runs the same move id with the holder as user (no PP, g10 section 3.3) and FRESH target selection
    (gen4 :1254 passes no target; scripts.ts:151-154): team / side moves (Aromatherapy, Heal Bell, Light Screen, Mist,
    Reflect, Safeguard) act on the holder's side, Psych Up targets the holder's foe. The target kind is never read here:
    any flags.snatch move is eligible, whatever its target.
    """
    v = jnp.asarray(holder_volatile, jnp.uint32)
    stolen = (jnp.asarray(reaches_prepare_hit, bool) & table.snatchable[move] & _has(v, SNATCH)
              & jnp.asarray(holder_alive, bool))
    return Steal(stolen, jnp.where(stolen, v & jnp.uint32(~SNATCH & 0xffffffff), v))


def steal_pressure_pp(table, holder_moves, holder_pp, *, stolen, user_pressure):
    """[B,4] int32: the holder's PP after the steal's Pressure check (data/mods/gen4/moves.ts:1247-1252).

    `holder_moves` / `holder_pp` are the holder's [B,4] move ids and PP; `user_pressure` is "the ORIGINAL user's
    ability is Pressure" (the DeductPP event's target, data/mods/gen4/abilities.ts:377-380). One extra PP comes off the
    first slot holding Snatch, clamped at 0; nothing without that slot (sim/pokemon.ts:909-922).
    """
    moves = jnp.asarray(holder_moves, jnp.int32)
    pp = jnp.asarray(holder_pp, jnp.int32)
    match = moves == table.snatch_move
    first = match & (jnp.cumsum(match.astype(jnp.int32), axis=-1) == 1)
    charge = (jnp.asarray(stolen, bool) & jnp.asarray(user_pressure, bool))[..., None] & first
    return jnp.where(charge, jnp.maximum(pp - PRESSURE_EXTRA_PP, 0), pp)


def bounce(table, move, holder_volatile, *, reaches_try_hit, already_bounced=False):
    """Magic Coat's onTryHit for one actor's move into the opposing holder (data/mods/gen4/moves.ts:814-823).

    `reaches_try_hit` is "the move got to runEvent('TryHit') against the holder": it executes, is not stolen, the
    target is not semi-invulnerable, and the accuracy roll passed (data/mods/gen3/scripts.ts:322-391). It must NOT
    include the natural-immunity result: TryHit precedes it (:391-401). Side and field targets never reach TryHit
    (:306-320), but every other target kind does, per target: `normal` (:254-267) and `allAdjacentFoes` (:232-252), so
    the reflectable spread moves Growl, Leer, String Shot, Sweet Scent and Tail Whip bounce. Eligibility is the
    reflectable flag only; nothing here (and nothing in the wire batch) may filter on target `normal`.
    `already_bounced` is move.hasBounced: the bounced copy cannot bounce again (:815). A bounced lane
    stops the original move; the wire batch runs the same move id with the holder as user and the original user as
    target (no PP, its own accuracy roll, g10 section 3.3).
    """
    v = jnp.asarray(holder_volatile, jnp.uint32)
    bounced = (jnp.asarray(reaches_try_hit, bool) & table.reflectable[move] & _has(v, MAGIC_COAT)
               & ~jnp.asarray(already_bounced, bool))
    return Bounce(bounced, jnp.where(bounced, v & jnp.uint32(~MAGIC_COAT & 0xffffffff), v))


def clear_turn_end(volatile, *, ordinary):
    """Both bits end at the residual of the turn they were set in (duration 1, sim/battle.ts:530-537).

    `volatile` is any [B, ...] uint32 mask (the whole [B,2,6] leaf at the turn-end site); `ordinary` [B] is the step's
    ordinary-turn lane, the same gate as the FLINCH clear at gpu_engine/transition.py:3213-3214.
    """
    v = jnp.asarray(volatile, jnp.uint32)
    o = jnp.asarray(ordinary, bool)
    o = jnp.reshape(o, o.shape + (1,) * (v.ndim - o.ndim))
    return jnp.where(o, v & jnp.uint32(~TURN_LOCAL & 0xffffffff), v)
