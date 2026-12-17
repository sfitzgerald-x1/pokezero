"""Gen 3 two-turn moves (Fly, Dig, Dive, Bounce, Skull Bash, Razor Wind, Sky Attack) and semi-invulnerability.

Module only (Gen 3 batch M04-mod): pure table builder and lane functions. Nothing here is called by the step yet;
the wire batch connects them (design note docs/gen3/g03_two_turn.md). No new state leaf: the functions read and write
the existing Solar Beam pair `charge_move` / `charge_counter` ([B,2,6], gpu_engine/state.py:57-58), passed in as
explicit [B] arrays of the acting or targeted active.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Charge (every member's onTryMove; Fly data/moves.ts:5912-5922, the nearest override data/mods/gen7/moves.ts:235-245
  is the same for singles; Dig :3600-3610; Dive :3765-3779; Bounce :1718-1728; Skull Bash :16639-16650; Razor Wind
  :14795-14805; Sky Attack :16665-16675): if `removeVolatile(move.id)` succeeds this is the release turn and the move
  proceeds; otherwise `-prepare`, the ChargeMove event (Power Herb only, not a Gen 3 item), `twoturnmove`, return
  null (the move ends; no accuracy roll, no hit). Skull Bash boosts the user's Def by 1 first (:16644), whatever the
  ChargeMove result.
- `twoturnmove` (data/conditions.ts:287-323): duration 2, onStart adds the move's own volatile, onEnd removes it,
  onLockMove returns the move (hard lock and trap, sim/pokemon.ts:970-973, :1105-1108), onMoveAborted removes it.
  The release is locked, so it costs no PP (sim/battle-actions.ts:336-347). The existing Solar Beam leaves already
  have exactly these semantics: solar_beam.clear (any charge, on an abort), solar_beam.residual (duration 2 including
  the charge turn's residual), state.usable_moves / legal_actions (lock and trap). This module adds only the
  generic start/release (`try_move`) and the semi-invulnerable rules.
- Semi-invulnerable volatiles (their `condition`, Gen 3 view): Fly data/moves.ts:5923-5936, Bounce :1729-1742,
  Dig :3611-3627, Dive :3780-3796. Each onInvulnerability returns false (a miss) unless the move is in its list.
  Gen 3 tryMoveHit runs the Invulnerability event for every move that does not target the field or a side
  (data/mods/gen3/scripts.ts:306-327), before immunity and accuracy, and prints -miss with no accuracy roll.
  Lock-On / Mind Reader's onSourceInvulnerability (data/moves.ts:10420-10423, priority 1) returns 0, which runs before
  the volatile's handler (sim/battle.ts:419-421 sorts higher priority first) and stops the event (sim/battle.ts:929-937);
  0 is not `=== false` (gen3/scripts.ts:323), so the move hits through: the `sure_hit` argument.
- Doubling: Fly, Dig and Dive use onSourceModifyDamage (the final ModifyDamage event, gen3/scripts.ts:127, after type
  effectiveness and before the random roll); Bounce uses onSourceBasePower (the BasePower event, before the formula).
- Dig and Dive's onImmunity makes the holder immune to sandstorm and hail damage (data/moves.ts:3613-3615,
  :3782-3784; checked by sim/battle.ts:2150 through sim/pokemon.ts:2311).

Target classification (reviewer M04 item 1): foe_targeted requires a complete simulator-derived `move.target` column
for every real move and rejects absent entries at table build; effective_targeted applies the use-time retarget of
non-Ghost Curse to that declared column.

WIRE CONTRACTS (the reviewer's verdict on M04, collected in docs/gen3/WIRE-RULINGS.md; this module does not enforce
them):
- Resolve target classification before wiring: supply the complete simulator-derived target column (foe_targeted
  raises on an absent entry for a real move) and handle effective retargeting such as non-Ghost Curse
  (effective_targeted).
- Reuse charge_move/charge_counter, not new bits. Preserve the distinction between move-specific release and the
  two-turn lock; clear on MoveAborted, departure, faint and expiry (data/conditions.ts:287-323). Verify the
  request/PP lock for a called move the actor does not know. Bounce paralysis and Sky Attack flinch must be
  release-only 30% effects; preserve Razor Wind/Sky Attack high crit (critical.py:14-15).
- invulnerable_miss(sure_hit=...) takes markers.sure_hit_pair for the attacker/target pair; semi_invulnerable feeds
  ohko.accuracy(semi_invulnerable=...); damage_modifier joins the one shared final_num/final_den pair with M09a's
  markers.final_factor.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


# The members (flags.charge, each with the onTryMove above). Solar Beam is a charge move too but stays in
# gpu_engine/solar_beam.py (its sun skip and weather halving): the wire batch decides whether to fold it in.
TWO_TURN_MOVES = ("fly", "dig", "dive", "bounce", "skullbash", "razorwind", "skyattack")
# twoturnmove duration 2 (data/conditions.ts:290); the same value solar_beam.try_move writes.
CHARGE_DURATION = 2

# Semi-invulnerable volatile of the holder's charge move (index into the [5, M] rule tables below).
NO_VOLATILE, FLY, BOUNCE, DIG, DIVE = range(5)
VOLATILE_OF = {"fly": FLY, "bounce": BOUNCE, "dig": DIG, "dive": DIVE}
# Kind (design note g03 section 2: 0 none, 1 air, 2 ground, 3 water), a function of the volatile.
NO_KIND, AIR, GROUND, WATER = range(4)
KIND_OF_VOLATILE = (NO_KIND, AIR, AIR, GROUND, WATER)

# onInvulnerability hit-through lists, copied whole from the simulator. Hurricane, Smack Down and Thousand Arrows
# are later-generation moves, absent from the Gen 3 vocabulary (generate_teams.cjs:59 keeps gen <= 3), so their
# names never match a Gen 3 row.
HIT_THROUGH = {
    FLY: ("gust", "twister", "skyuppercut", "thunder", "hurricane", "smackdown", "thousandarrows"),  # :5926
    BOUNCE: ("gust", "twister", "skyuppercut", "thunder", "hurricane", "smackdown", "thousandarrows"),  # :1732
    DIG: ("earthquake", "magnitude"),   # data/moves.ts:3617
    DIVE: ("surf", "whirlpool"),        # data/moves.ts:3786
}
# onSourceModifyDamage chainModify(2): final ModifyDamage stage.
FINAL_DOUBLE = {
    FLY: ("gust", "twister"),           # data/moves.ts:5931-5935
    DIG: ("earthquake", "magnitude"),   # data/moves.ts:3622-3626
    DIVE: ("surf", "whirlpool"),        # data/moves.ts:3791-3794
}
# onSourceBasePower chainModify(2): BasePower stage.
POWER_DOUBLE = {
    BOUNCE: ("gust", "twister"),        # data/moves.ts:1737-1741
}
# Skull Bash's charge-turn boost {def: 1} (data/moves.ts:16644); boosts index 1 is Def (state.py:62).
SKULL_BASH = "skullbash"
SKULL_BASH_DEF = 1
DEF_INDEX = 1
MAX_STAGE = 6
# onImmunity(type) false for 'sandstorm' and 'hail' (data/moves.ts:3613-3615, :3782-3784).
WEATHER_IMMUNE = ("dig", "dive")

# Showdown move targets. gen3/scripts.ts:306-320 sends field and side targets to TryHitField/TryHitSide without the
# Invulnerability event; self and allies targets are redirected to the user (:152-154), who never holds a
# semi-invulnerable volatile while choosing another move (the charge is a hard lock), and adjacentAlly has no target
# in singles. Every other target reaches the foe through tryMoveHit and its Invulnerability event (:322-327).
FOE_TARGETS = frozenset({"normal", "any", "adjacentFoe", "allAdjacentFoes", "allAdjacent", "randomNormal", "scripted"})
NON_FOE_TARGETS = frozenset({"self", "allies", "all", "foeSide", "allySide", "allyTeam", "adjacentAlly",
                             "adjacentAllyOrSelf"})
# Use-time retargeting in the Gen 3 view. Curse is declared target "normal" (data/moves.ts:3307, kept by
# data/mods/gen7/moves.ts:117-120); the Gen 4 onModifyMove inherited by Gen 3 (data/mods/gen4/moves.ts:271-281; no
# gen3 entry) sets move.target = 'self' when the user is not Ghost-type (:276). No other ModifyMove handler in the
# Gen 3 chain (data/moves.ts, data/mods/gen4-gen8/moves.ts) assigns move.target for a Gen 3 move; Expanding Force and
# Tera Starstorm (data/moves.ts:4966, :19266) are later-generation moves.
RETARGET_SELF_UNLESS_GHOST = ("curse",)


class TwoTurnTable(NamedTuple):
    charge: jax.Array          # [M] bool, a generic twoturnmove member (Solar Beam excluded, see above)
    volatile: jax.Array        # [M] int32, semi-invulnerable volatile of a holder whose charge_move is this move
    kind: jax.Array            # [M] int32, 0 none, 1 air, 2 ground, 3 water (design note g03 section 2)
    hit_through: jax.Array     # [5, M] bool, row = volatile: this move ignores the holder's invulnerability
    final_double: jax.Array    # [5, M] bool, row = volatile: x2 at the final ModifyDamage stage
    power_double: jax.Array    # [5, M] bool, row = volatile: x2 base power
    skull_bash: jax.Array      # [M] bool, Def +1 on the charge turn
    weather_immune: jax.Array  # [M] bool, a holder whose charge_move is this move takes no sand or hail damage


class TwoTurnTry(NamedTuple):
    charge_move: jax.Array     # [B] int32, the actor's new charge_move
    charge_counter: jax.Array  # [B] int32, the actor's new charge_counter
    starts: jax.Array          # [B] bool, charge turn: -prepare, the move ends here (no accuracy, no hit)
    release: jax.Array         # [B] bool, release turn: the move proceeds as an ordinary move


class SkullBashBoost(NamedTuple):
    stage: jax.Array           # [B] int32, the actor's new Def stage
    attempted: jax.Array       # [B] bool, this.boost({def: 1}) ran (the charge turn of Skull Bash)
    raised: jax.Array          # [B] bool, the stage changed (false at +6)


def _rows(vocab_moves, rules):
    rows = [[False] * len(vocab_moves) for _ in range(5)]
    for volatile, names in rules.items():
        for i, name in enumerate(vocab_moves):
            rows[volatile][i] = name in names
    return jnp.asarray(rows, bool)


def from_metadata(metadata):
    """Name-keyed rows over the vocabulary's moves (generate_teams.cjs emits no charge or condition data)."""
    moves = metadata["vocabulary"]["moves"]
    volatile = [VOLATILE_OF.get(name, NO_VOLATILE) for name in moves]
    return TwoTurnTable(
        charge=jnp.asarray([name in TWO_TURN_MOVES for name in moves], bool),
        volatile=jnp.asarray(volatile, jnp.int32),
        kind=jnp.asarray([KIND_OF_VOLATILE[v] for v in volatile], jnp.int32),
        hit_through=_rows(moves, HIT_THROUGH),
        final_double=_rows(moves, FINAL_DOUBLE),
        power_double=_rows(moves, POWER_DOUBLE),
        skull_bash=jnp.asarray([name == SKULL_BASH for name in moves], bool),
        weather_immune=jnp.asarray([name in WEATHER_IMMUNE for name in moves], bool))


def foe_targeted(targets, names=None):
    """[M] bool from Showdown `move.target` strings aligned with the vocabulary.

    REQUIRED INPUT: a complete, simulator-derived target column: one Showdown `move.target` string for every real move
    of the vocabulary, in the Gen 3 view (Dex.forGen(3).moves.get(id).target, e.g. gpu_engine/move_proof.load_facts'
    `target`, or a `target` field the metadata generator emits). The step's metadata rows carry no target today
    (gpu_engine/generate_teams.cjs:75-81), so the wire batch must supply it. Only the '_none' placeholder may have no
    target (None or ''): `names` (the vocabulary move names, same length) identifies it; without `names`, only index 0
    (generate_teams.cjs:64 puts '_none' first) may be absent. An absent entry for any real move raises ValueError at
    table build: treating it as non-foe would silently disable every invulnerability check for that move. An unknown
    target string raises too, so a new target kind cannot silently bypass the gate.

    This column is the move's DECLARED target. A move whose effective target changes at use time must be corrected per
    lane with effective_targeted (non-Ghost Curse, see RETARGET_SELF_UNLESS_GHOST).
    """
    targets = list(targets)
    if names is not None:
        names = list(names)
        if len(names) != len(targets):
            raise ValueError(f"target column has {len(targets)} entries for {len(names)} vocabulary moves")
    out = []
    for i, target in enumerate(targets):
        placeholder = names[i] == "_none" if names is not None else i == 0
        if not target:
            if not placeholder:
                name = names[i] if names is not None else f"index {i}"
                raise ValueError(
                    f"missing Showdown move target for real move {name!r}: supply the complete simulator-derived "
                    "target column (Dex.forGen(3) move.target); an absent target would disable the invulnerability "
                    "check")
            out.append(False)
        elif target in FOE_TARGETS:
            out.append(True)
        elif target in NON_FOE_TARGETS:
            out.append(False)
        else:
            raise ValueError(f"unknown Showdown move target: {target!r}")
    return jnp.asarray(out, bool)


def retarget_self_unless_ghost(names):
    """[M] bool over the vocabulary names: the moves whose use-time target becomes the user unless the user is
    Ghost-type (RETARGET_SELF_UNLESS_GHOST: Curse)."""
    return jnp.asarray([name in RETARGET_SELF_UNLESS_GHOST for name in names], bool)


def effective_targeted(column, retarget, move, user_is_ghost):
    """[B] bool: foe_targeted's declared column corrected for use-time retargeting.

    `column` [M] = foe_targeted(...), `retarget` [M] = retarget_self_unless_ghost(...), `move` [B], `user_is_ghost`
    [B] bool from the user's CURRENT types (source.hasType('Ghost') at use time). Non-Ghost Curse is declared `normal`
    but ModifyMove sets its target to 'self' (data/mods/gen4/moves.ts:271-276), useMoveInner re-picks the user as the
    target (data/mods/gen3/scripts.ts:163-169; sim/battle.ts:2535), and the user never holds a semi-invulnerable
    volatile while choosing another move, so it never meets a charging foe's Invulnerability event. Ghost Curse keeps
    the foe target and is checked like any foe move. Pass the result as invulnerable_miss(targeted=...).
    """
    m = jnp.asarray(move, jnp.int32)
    return column[m] & ~(retarget[m] & ~jnp.asarray(user_is_ghost, bool))


def try_move(table, charge_move, charge_counter, move, *, eligible):
    """TryMove for the members, at the step's Solar Beam site (after PP and the Sleep Talk / Counter gates).

    Release when the actor's charge_move already holds this move (removeVolatile succeeds): both leaves clear and the
    move proceeds. Otherwise start: charge_move = move, charge_counter = 2, and the caller removes `starts` from
    `acts` (onTryMove returns null). Non-member moves and ineligible lanes are unchanged. Solar Beam is not a row
    here, so solar_beam.try_move keeps its own lanes.
    """
    charge_move = jnp.asarray(charge_move, jnp.int32)
    charge_counter = jnp.asarray(charge_counter, jnp.int32)
    member = jnp.asarray(eligible, bool) & table.charge[move]
    release = member & (charge_move == move)
    starts = member & ~release
    new_move = jnp.where(release, 0, jnp.where(starts, move, charge_move))
    new_counter = jnp.where(release, 0, jnp.where(starts, CHARGE_DURATION, charge_counter))
    return TwoTurnTry(new_move.astype(jnp.int32), new_counter.astype(jnp.int32), starts, release)


def skull_bash_boost(table, move, defense_stage, *, starts):
    """Skull Bash's charge-turn `this.boost({def: 1})` (data/moves.ts:16644), before ChargeMove and twoturnmove.

    `starts` is try_move's result. The stage is capped at +6 (no change there); the charge proceeds either way.
    """
    stage = jnp.asarray(defense_stage, jnp.int32)
    attempted = jnp.asarray(starts, bool) & table.skull_bash[move]
    raised = attempted & (stage < MAX_STAGE)
    new = jnp.where(attempted, jnp.minimum(MAX_STAGE, stage + SKULL_BASH_DEF), stage)
    return SkullBashBoost(new.astype(jnp.int32), attempted, raised)


def semi_invulnerable(table, charge_move):
    """[B] bool, pokemon.isSemiInvulnerable() for Gen 3 (sim/pokemon.ts:2185-2188: fly, bounce, dive, dig volatiles).

    ohko.accuracy needs it: an OHKO move against a semi-invulnerable target skips the 30 + level rule
    (data/mods/gen3/scripts.ts:369).
    """
    return table.volatile[jnp.asarray(charge_move, jnp.int32)] > 0


def invulnerable_miss(table, target_charge_move, move, *, targeted, sure_hit=False):
    """[B] bool: the Invulnerability event returns false, so the move misses (-miss, no accuracy roll).

    `targeted` is effective_targeted(foe_targeted(...), retarget_self_unless_ghost(...), move, user_is_ghost) (the
    declared column foe_targeted(...)[move] alone is wrong for non-Ghost Curse); `sure_hit` is the attacker's Lock-On /
    Mind Reader on this target (batch M09a, markers.sure_hit_pair; default False). The caller removes the result from `hit` before the accuracy result is used and before
    Protect, immunity and every on-hit effect.
    """
    volatile = table.volatile[jnp.asarray(target_charge_move, jnp.int32)]
    blocked = (volatile > 0) & ~table.hit_through[volatile, move]
    return jnp.asarray(targeted, bool) & blocked & ~jnp.asarray(sure_hit, bool)


def base_power(table, target_charge_move, move, power):
    """[B] int32: Bounce's onSourceBasePower x2 for Gust and Twister; other lanes unchanged.

    Applied to the move's power before the step's other BasePower handlers (combat.base_power). No other Gen 3
    BasePower handler can apply to a Flying (Gust) or Dragon (Twister) move, so the chain order does not matter here.
    """
    volatile = table.volatile[jnp.asarray(target_charge_move, jnp.int32)]
    power = jnp.asarray(power, jnp.int32)
    return jnp.where(table.power_double[volatile, move], power * 2, power)


def damage_modifier(table, target_charge_move, move):
    """([B] num, [B] den) for the final ModifyDamage event (gen3/scripts.ts:127): 2/1 for Fly vs Gust/Twister, Dig vs
    Earthquake/Magnitude, Dive vs Surf/Whirlpool; 1/1 otherwise. mechanics.gen3_damage needs an appended
    final-stage factor to apply it (its `modify(base)` at mechanics.py:87 is this event)."""
    volatile = table.volatile[jnp.asarray(target_charge_move, jnp.int32)]
    doubled = table.final_double[volatile, move]
    return jnp.where(doubled, 2, 1).astype(jnp.int32), jnp.ones_like(doubled, jnp.int32)


def weather_immune(table, charge_move):
    """[B] bool: a Dig or Dive holder takes no sandstorm or hail residual damage (onImmunity)."""
    return table.weather_immune[jnp.asarray(charge_move, jnp.int32)]
