"""Gen 3 multi-hit moves: hit count, per-hit power, per-hit rolls, Triple Kick's per-hit accuracy, Twineedle's per-hit
secondary, and the loop's stop rule.

Module only (Gen 3 batch M01-mod): a pure table builder and lane functions. Nothing here is called by the step yet; the
wire batch (W05) generalises the step's Bonemerang second hit into a loop over these functions, appends the `multihit`
chance stream (design note docs/gen3/g01_multi_hit.md section 3.3) and composes `hits` with damage_moves.hits.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- The Gen 3 hit loop is data/mods/gen3/scripts.ts:412-476 (tryMoveHit), not sim/battle-actions.ts's generic loop:
  - accuracy is rolled once before any hit (:342-389);
  - hit count (:415-425): `multihit: [2, 5]` is `sample([2, 2, 2, 3, 3, 3, 4, 5])` (:419-420), i.e. random(8) as an
    index (sim/battle.ts:366-368, sim/prng.ts:132-137): P(2) = P(3) = 3/8, P(4) = P(5) = 1/8; a number is a fixed
    count (:425). Every Gen 3 [lo, hi] array is [2, 5], so the `random(lo, hi + 1)` branch (:422) has no member here;
  - the loop (:431) runs `for (i = 0; i < hits && target.hp && pokemon.hp; i++)`; it breaks when the user is asleep
    and neither the move nor its source effect (Sleep Talk) is sleep-usable (:429, :432); with `multiaccuracy`,
    hits 2 and later recompute the accuracy (stages, ModifyAccuracy, Accuracy event) and break on a failed
    randomChance(accuracy, 100) (:436-462); it breaks when moveHit returns false (:465-466);
  - each hit is a full moveHit (:465): spreadMoveHit (sim/battle-actions.ts:1084-1193) runs the Substitute check
    (:1115-1126), getDamage with its own crit roll (:1695-1701) and damage roll, the secondaries with their own
    random(100) (:1159-1160, :1396-1411), and in Gen 3 DamagingHit after every hit (:1189-1191);
  - `-hitcount` is the number of hits run (:476).
- Members (move entry first line; the field lines that decide the row):
  Arm Thrust data/moves.ts:542 (multihit [2,5] :551); Barrage data/moves.ts:1059 (:1069; gen7 :23 only clears
  isNonstandard); Bone Rush data/moves.ts:1677 (:1686; data/mods/gen4/moves.ts:156-159 accuracy 80); Bullet Seed
  data/moves.ts:2007 (:2016; gen4 :164-167 basePower 10); Comet Punch data/moves.ts:2668 (:2678; gen7 :101); Double
  Slap data/moves.ts:3976 (:3986; gen7 :166); Fury Attack data/moves.ts:6297 (:6306); Fury Swipes data/moves.ts:6344
  (:6353); Icicle Spear data/moves.ts:9459 (:9468; gen4 :683-686 basePower 10); Pin Missile data/moves.ts:13377
  (:13386; data/mods/gen5/moves.ts:613-617 accuracy 85, basePower 14); Rock Blast data/moves.ts:15193 (:15202; gen4
  :1170-1173 accuracy 80; data/mods/gen6/moves.ts:101-104 flags only); Spike Cannon data/moves.ts:17491 (:17501; gen7
  :909); Twineedle data/moves.ts:20142 (multihit 2 :20152, secondary {chance 20, status psn} :20153-20156; gen7
  :1056); Triple Kick data/moves.ts:20044 (basePowerCallback 10 * move.hit :20048-20050, multihit 3 :20056,
  multiaccuracy :20057). No data/mods/gen3 move entry exists for any member.

Chance (design note g01 section 3.3, binding): hit 1 uses draws[s][4] (crit) and draws[s][5] (damage), hit 2 uses
effect[s][0] and effect[s][1] (exactly as Bonemerang does now), hits 3-6 use the new `multihit` stream's (crit,
damage) column pairs 1-8; multihit col0 (bound 8) is the [2,5] sample index; cols 9 and 10 (bound 100) are Triple
Kick's accuracy for hits 2 and 3; col11 (bound 100) is Twineedle's hit-2 secondary roll (hit 1 keeps secondary[s]).

Not expressible with the allocation above (see `contact_per_hit`): Gen 3 runs DamagingHit after every hit, so Static,
Poison Point, Flame Body, Effect Spore and Cute Charm roll per hit and Rough Skin damages per hit (data/mods/gen3/
abilities.ts:18-27, :44-62, :173-182, :200-207, :222-231). The step draws one contact roll per action
(secondary.apply_contact, the attacker's phazing[s]) and the registry gives no column for hits 2-5. The contact rows
are therefore marked, and are not wire-ready until the registry allocates those draws.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m


# `hits` encoding (g01 section 2): 0 = not a member of this module, RANGE_2_5 = the [2,5] sample, else a fixed count.
RANGE_2_5 = -1
# data/mods/gen3/scripts.ts:420 `this.battle.sample([2, 2, 2, 3, 3, 3, 4, 5])`.
HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)
MAX_HITS = 5            # the largest count any member can draw (HIT_SAMPLE, fixed 2 and 3)
MAX_ROLL_HIT = 6        # the (crit, damage) columns reach hit 6 for Beat Up (g01 3.3); no M01 member uses it
# data/moves.ts:20049 `return 10 * move.hit;` (Triple Kick's basePowerCallback, read before the BasePower event).
TRIPLE_KICK_POWER_STEP = 10

# name: (hits, power_per_hit, multiaccuracy, per_hit_secondary); sources in the module docstring.
MEMBERS = {
    "armthrust": (RANGE_2_5, False, False, False),    # data/moves.ts:551
    "barrage": (RANGE_2_5, False, False, False),      # data/moves.ts:1069
    "bonerush": (RANGE_2_5, False, False, False),     # data/moves.ts:1686
    "bulletseed": (RANGE_2_5, False, False, False),   # data/moves.ts:2016
    "cometpunch": (RANGE_2_5, False, False, False),   # data/moves.ts:2678
    "doubleslap": (RANGE_2_5, False, False, False),   # data/moves.ts:3986
    "furyattack": (RANGE_2_5, False, False, False),   # data/moves.ts:6306
    "furyswipes": (RANGE_2_5, False, False, False),   # data/moves.ts:6353
    "iciclespear": (RANGE_2_5, False, False, False),  # data/moves.ts:9468
    "pinmissile": (RANGE_2_5, False, False, False),   # data/moves.ts:13386
    "rockblast": (RANGE_2_5, False, False, False),    # data/moves.ts:15202
    "spikecannon": (RANGE_2_5, False, False, False),  # data/moves.ts:17501
    "twineedle": (2, False, False, True),             # data/moves.ts:20152-20156
    "triplekick": (3, True, True, False),             # data/moves.ts:20048-20050, :20056-20057
}

# Twineedle's secondary in secondary.EFFECTS's tuple format (chance, major status, SpD drop, flinch):
# data/moves.ts:20153-20156 {chance: 20, status: 'psn'}. secondary.py is not this batch's file: the wire batch (or
# that file's owner) adds this row so secondaries.apply (Serene Grace, Shield Dust, immunities, Synchronize,
# Substitute) runs it, once per hit, with the roll from `secondary_roll`.
SECONDARY_ROWS = {"twineedle": (20, m.PSN, False, False)}

# The appended ChanceInputs.multihit stream (g01 section 3.3).
MULTIHIT_SALT = 2645751
MULTIHIT_BOUNDS = (8, 16, 16, 16, 16, 16, 16, 16, 16, 100, 100, 100)
COUNT_COLUMN = 0
ACCURACY_COLUMNS = {2: 9, 3: 10}    # Triple Kick hits 2 and 3
SECONDARY_COLUMNS = {2: 11}         # Twineedle hit 2


class MultiHitTable(NamedTuple):
    hits: jax.Array               # [M] int32: 0 not a member, -1 the [2,5] sample, else a fixed count
    power_per_hit: jax.Array      # [M] bool: Triple Kick, base power 10 * hit
    multiaccuracy: jax.Array      # [M] bool: Triple Kick, hits 2+ re-roll accuracy and stop on a miss
    per_hit_secondary: jax.Array  # [M] bool: Twineedle, the secondary runs after each hit with its own roll
    contact_per_hit: jax.Array    # [M] bool: member with flags.contact; DamagingHit contact abilities run per hit


def from_metadata(metadata):
    """Name-keyed rows: generate_teams.cjs emits no `multihit` field, so the members are named (sources above).

    `contact_per_hit` reads the metadata move row's `flags.contact`, as secondary.from_metadata reads `contact`.
    """
    vocab = metadata["vocabulary"]
    names = vocab["moves"]
    move_rows = metadata.get("moves")
    if move_rows is not None and len(move_rows) != len(names):
        raise ValueError("move metadata/vocabulary mismatch")
    contact = ([bool(row and row.get("flags", {}).get("contact")) for row in move_rows]
               if move_rows is not None else [False] * len(names))
    rows = [MEMBERS.get(name, (0, False, False, False)) for name in names]
    return MultiHitTable(
        jnp.asarray([row[0] for row in rows], jnp.int32),
        jnp.asarray([row[1] for row in rows], bool),
        jnp.asarray([row[2] for row in rows], bool),
        jnp.asarray([row[3] for row in rows], bool),
        jnp.asarray([name in MEMBERS and flag for name, flag in zip(names, contact)], bool))


def multihit_chance(keys):
    """ChanceInputs.multihit [B,2,12] from the step's split keys (split(state.keys, 2)[:, 1]), by its own fold_in salt,
    the pattern of transition.effect_chance: no existing field and no key advance reads it."""
    bounds = jnp.asarray(MULTIHIT_BOUNDS, jnp.int32)
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, MULTIHIT_SALT), (2, 12), 0, bounds))(keys)


def hit_count(table, move, count_draw, *, default=1):
    """[B] int32 hits to attempt: HIT_SAMPLE[count_draw] for [2,5] rows (scripts.ts:419-420), the fixed count for
    Twineedle and Triple Kick (:425), `default` for rows this module does not own (the wire passes
    damage_moves.hits[move], so Bonemerang and Double Kick keep their meaning). `count_draw` is multihit[s][0] in [0,8).
    """
    kind = table.hits[move]
    sampled = jnp.asarray(HIT_SAMPLE, jnp.int32)[jnp.clip(jnp.asarray(count_draw, jnp.int32), 0, 7)]
    own = jnp.where(kind == RANGE_2_5, sampled, kind)
    return jnp.where(kind == 0, jnp.asarray(default, jnp.int32), own)


def hit_power(table, move, hit, power):
    """[B] int32 base power of hit `hit` (1-based): 10 * hit for Triple Kick (data/moves.ts:20048-20050; getDamage
    reads the callback before the crit roll and the BasePower event, sim/battle-actions.ts:1674-1679, 1708), the
    supplied `power` otherwise. The caller feeds the result into the same BasePower chain as the first hit."""
    return jnp.where(table.power_per_hit[move], TRIPLE_KICK_POWER_STEP * int(hit), jnp.asarray(power, jnp.int32))


def _check_hit(hit, last):
    if not isinstance(hit, int) or not 1 <= hit <= last:
        raise ValueError(f"hit must be a Python int in [1, {last}], got {hit!r}")


def hit_rolls(hit, draws, effect, multihit):
    """(crit roll [B], damage roll [B]) for hit `hit`, from the actor's rows: draws [B,12], effect [B,5], multihit
    [B,12]. Hit 1: draws[4], draws[5]; hit 2: effect[0], effect[1]; hit h in 3..6: multihit[2h-5], multihit[2h-4].
    The crit roll is compared as critical.is_critical does ([0,16)); the damage roll is used as 85 + roll."""
    _check_hit(hit, MAX_ROLL_HIT)
    if hit == 1:
        return draws[:, 4], draws[:, 5]
    if hit == 2:
        return effect[:, 0], effect[:, 1]
    return multihit[:, 2 * hit - 5], multihit[:, 2 * hit - 4]


def accuracy_roll(hit, draws, multihit):
    """[B] accuracy roll in [0,100) for hit `hit`: draws[6] for hit 1 (the step's single accuracy roll), multihit[9]
    and multihit[10] for Triple Kick's re-rolls on hits 2 and 3 (scripts.ts:436-462)."""
    _check_hit(hit, 3)
    return draws[:, 6] if hit == 1 else multihit[:, ACCURACY_COLUMNS[hit]]


def secondary_roll(hit, secondary, multihit):
    """[B] secondary roll in [0,100) for hit `hit`: secondary[s] for hit 1, multihit[11] for Twineedle's hit 2
    (sim/battle-actions.ts:1403, one random(100) per secondary per hit)."""
    _check_hit(hit, 2)
    return jnp.asarray(secondary) if hit == 1 else multihit[:, SECONDARY_COLUMNS[hit]]


def later_hit_accuracy(table, move, hit, accuracy, accuracy_stage, evasion_stage, multihit, *, always_hit=False,
                       hustle=False, compound_eyes=False, sand_veil=False):
    """[B] bool: hit `hit` (2 or 3) passes Triple Kick's re-rolled accuracy; True on rows without multiaccuracy.

    data/mods/gen3/scripts.ts:436-462 recomputes accuracy from move.accuracy with the current accuracy and evasion
    stages, ModifyAccuracy and the Accuracy event, exactly the inputs of the step's first-hit mechanics.accuracy_hit
    call, so the same function is used with the hit's own roll (multihit[9] or [10]).
    """
    _check_hit(hit, 3)
    if hit == 1:
        raise ValueError("hit 1 uses the step's ordinary accuracy result")
    passed = m.accuracy_hit(accuracy, accuracy_stage, evasion_stage, accuracy_roll(hit, None, multihit),
                            always_hit=always_hit, hustle=hustle, compound_eyes=compound_eyes, sand_veil=sand_veil)
    return jnp.where(table.multiaccuracy[move], passed, True)


def next_hit(hit, count, running, *, target_hp, user_hp, user_asleep, sleep_usable=False, accuracy_passed=True):
    """[B] bool: hit `hit` (2..MAX_HITS) runs, given that hit `hit - 1` ran (`running`).

    data/mods/gen3/scripts.ts:431-466: the loop continues while `i < hits && target.hp && pokemon.hp`, breaks when
    the user is asleep and the move is not sleep-usable (Sleep Talk's call is, :429), and breaks on Triple Kick's
    failed re-roll (`accuracy_passed`, from later_hit_accuracy). `target_hp` and `user_hp` are read after hit
    `hit - 1` and its DamagingHit (a Rough Skin KO or an Effect Spore sleep stops the loop). A Substitute broken by an
    earlier hit does not stop it: moveHit returns undefined, not false, for a Substitute hit
    (sim/battle-actions.ts:1123-1126, :1435-1436). Once a hit does not run no later hit runs.
    """
    _check_hit(hit, MAX_HITS)
    if hit == 1:
        raise ValueError("hit 1 is the step's ordinary hit")
    awake = ~(jnp.asarray(user_asleep, bool) & ~jnp.asarray(sleep_usable, bool))
    return (jnp.asarray(running, bool) & (hit <= jnp.asarray(count, jnp.int32))
            & (jnp.asarray(target_hp) > 0) & (jnp.asarray(user_hp) > 0) & awake & jnp.asarray(accuracy_passed, bool))
