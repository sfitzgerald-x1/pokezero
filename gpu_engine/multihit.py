"""Gen 3 multi-hit moves: hit count, per-hit power, per-hit rolls, Triple Kick's per-hit accuracy, Twineedle's per-hit
secondary, the per-hit contact-ability event, and the loop's stop rule.

Module only (Gen 3 batch M01-mod, amended by the M01 review): a pure table builder and lane functions. Nothing here is
called by the step yet; the wire batch (W05) generalises the step's Bonemerang second hit into a loop over these
functions, appends the `multihit` chance stream (design note docs/gen3/g01_multi_hit.md section 3.3) and composes
`hits` with damage_moves.hits.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- The Gen 3 hit loop is data/mods/gen3/scripts.ts:412-476 (tryMoveHit), not sim/battle-actions.ts's generic loop:
  - accuracy is rolled once before any hit (:342-389);
  - hit count (:415-425): `multihit: [2, 5]` is `sample([2, 2, 2, 3, 3, 3, 4, 5])` (:419-420), i.e. random(8) as an
    index (sim/battle.ts:366-368, sim/prng.ts:132-137): P(2) = P(3) = 3/8, P(4) = P(5) = 1/8; a number is a fixed
    count (:425). Every Gen 3 [lo, hi] array is [2, 5], so the `random(lo, hi + 1)` branch (:422) has no member here;
  - the loop (:431) runs `for (i = 0; i < hits && target.hp && pokemon.hp; i++)`; it breaks when the user is asleep
    and neither the move nor its source effect (Sleep Talk) is sleep-usable (:429, :432); with `multiaccuracy`,
    hits 2 and later recompute the accuracy (stages, ModifyAccuracy, Accuracy event) and break on a failed
    randomChance(accuracy, 100) (:436-462); it breaks when moveHit returns false (:465-466); after each hit it
    records that hit's damage (:470), adds it to totalDamage (:471) and runs eachEvent('Update') (:472);
  - `-hitcount` is the number of hits run (:476); recoil uses totalDamage (:482-484); gotAttacked gets the LAST
    hit's damage (:470, :486); AfterMoveSecondary runs once after the loop (:494-497).
- Per-hit ORDER (reviewer's Design 2 ruling, binding on the wire batch; READ data/mods/gen3/scripts.ts:431-472,
  sim/battle-actions.ts:1084-1195, :1396-1412, data/mods/gen4/moves.ts:1309-1340, data/mods/gen3/abilities.ts,
  data/mods/gen3/conditions.ts:12):
  1. later accuracy: hits 2+ of Triple Kick only, one random(100) for the re-rolled accuracy, NOT drawn when the
     Accuracy event returns true (Lock-On / Mind Reader against this target, data/moves.ts:10424-10426;
     scripts.ts:459-461);
  2. crit / damage: getDamage's crit roll, then its damage roll (sim/battle-actions.ts:1133; inside the gen4
     Substitute's onTryPrimaryHit, gen4/moves.ts:1313, when a Substitute takes the hit);
  3. real-target Damage and Focus Band: spreadDamage (:1140), Focus Band's random(10) on the real target (I4,
     held_extra; not on a Substitute hit);
  4. move effects and self drops (:1147, :1157);
  5. surviving secondaries (:1160, :1396-1411): ModifySecondaries runs on the target FIRST (:1400-1401), then one
     random(100) per SURVIVING secondary in array order. Shield Dust removes every non-self secondary
     (data/abilities.ts:4229-4234), so a direct hit on a Shield Dust holder draws NO secondary roll. A Substitute
     hit sets the target to null, not false (:1122-1126); `secondaries` skips only false (:1399); runEvent with a
     null target runs on the battle (sim/battle.ts:791-794), so the holder's Shield Dust does not participate and
     the roll IS drawn, but nothing lands on the null target. Twineedle's own psn is the only secondary a Twineedle
     hit has in Gen 3: the Gen 3 King's Rock list (data/mods/gen3/items.ts:142) does not include Twineedle. It does
     include every other member here, plus Double Kick, Bonemerang and Beat Up; their King's Rock flinch (I4,
     held_extra) is subject to the same ModifySecondaries draw-versus-application rule at wire time;
  6. AfterHit (:1184-1188);
  7. DamagingHit / contact (Gen < 5, :1189-1191), only when the hit's damage is a number on a non-null target
     (:1171-1180): contact requires POSITIVE real damage, not merely a move that ran, and never runs on a Substitute
     hit. The target's one contact ability (data/mods/gen3/abilities.ts) draws Static :224 / Poison Point :175 /
     Flame Body :55 / Cute Charm :20 randomChance(1, 3); Effect Spore :46 randomChance(1, 10), then
     sample(['slp', 'par', 'psn']) (:48), then for slp the slp onStart's random(2, 6) (data/mods/gen3/conditions.ts:12).
     Rough Skin :202 and Color Change (data/mods/gen4/abilities.ts:54-65) have NO contact draw. Each ability checks
     `damage && move.flags['contact']`;
  8. Update (scripts.ts:472).
- STOP rules: check KO (target and user HP), sleep eligibility and the previous hit's failure BEFORE the next hit's
  accuracy draw (:431-432 precede :436-462), and stop on `moveHit === false` (:465-466). A Substitute hit's result is
  `undefined`, not `false` (sim/battle-actions.ts:1430-1436), so it does not stop the loop. A cured sleep need not
  stop the next hit (the guard reads the CURRENT sleep state). A user put to sleep (Effect Spore) stops it unless the
  move or its source effect (Sleep Talk) is sleep-usable (:429, :432).
- The 60-way contact draw (CONTACT_BOUND) is OUTCOME-law equivalent to the simulator, NOT the same number of
  simulator random calls: <20 is the 1/3 abilities; <6 then roll // 2 is Effect Spore's three equal 1/30 choices; the
  bound-4 sleep length is consumed only on an actual sleep Start. The comparator must expand Effect Spore to its
  ordered calls (the chance, the conditional sample, the conditional duration).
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
  multiaccuracy :20057). No data/mods/gen3 move entry exists for any member. Contact members (flags.contact): Arm
  Thrust, Comet Punch, Double Slap, Fury Attack, Fury Swipes, Triple Kick.
- Double Kick (data/moves.ts:3936-3945, contact :3944, multihit 2 :3945; no data/mods/gen* override) is NOT a member:
  its count and damage stay damage_moves.hits rows (hit 2 on effect[s][0/1]). It IS contact, so it is listed in
  PER_HIT_CONTACT_ROWS: both its hits use the hit-1 / hit-2 contact selectors with their own draws. Bonemerang
  (data/moves.ts:1670, no contact) and Beat Up (data/moves.ts:1164, no contact) need no contact draw.

Chance (design note g01 section 3.3, binding; the `multihit` stream is [B,2,20]):
- crit/damage: hit 1 draws[s][4], draws[s][5]; hit 2 effect[s][0], effect[s][1] (exactly as Bonemerang does now);
  hits 3-6 multihit cols (1,2), (3,4), (5,6), (7,8). col0 (bound 8) is the [2,5] sample index.
- Triple Kick accuracy: hit 1 the step's draws[s][6]; hits 2 and 3 multihit cols 9 and 10 (bound 100).
- Twineedle secondary: hit 1 secondary[s]; hit 2 multihit col 11 (bound 100); drawn only when Twineedle's psn
  survives ModifySecondaries (secondary_event).
- contact event of hit h (the attacker's row; the six contact members and Double Kick): hit 1 keeps the existing phazing[s] (bound 60) and effect[s][2]
  (bound 4), as secondary.apply_contact reads them now; hits 2, 3, 4, 5 use multihit cols 12, 13, 14, 15 (bound 60,
  the same law: roll < 20 for the 1/3 abilities; roll < 6 for Effect Spore's 1/10 with status [slp, par, psn][roll // 2])
  and cols 16, 17, 18, 19 (bound 4, the Effect Spore sleep's 2 + roll). Beat Up (hit 6) is not contact
  (data/moves.ts:1164), so no hit-6 contact column exists.

Per-hit loop contract (reviewer's ruling, binding on the wire batch; this module does not implement the step):
- Run eachEvent('Update') after EACH hit (data/mods/gen3/scripts.ts:472), not just a repeated damage calculation.
- Resolve each hit's secondaries (Twineedle's per-hit poison), DamagingHit / contact abilities, Color Change, berries
  and survival (Substitute, Endure, Focus Band) BEFORE the next hit's loop guard reads target and user HP and status.
- Record the last qualifying hit for Counter / Mirror Coat (gotAttacked, :470, :486) and sum the actual damage
  separately for Shell Bell (totalDamage, :471).
- Do not double-run the old post-move hooks: rows handled per hit here are excluded from the step's single
  post-move secondaries.apply and secondaries.apply_contact calls.
- Twineedle draws an independent 20% roll per hit when its psn survives ModifySecondaries
  (sim/battle-actions.ts:1396-1408): drawn = ran & twineedle & (substitute_hit | ~shield_dust); reaches_target =
  drawn & ~substitute_hit. No roll on a direct hit against Shield Dust (data/abilities.ts:4229-4234); a roll but no
  poison on a Substitute hit, whatever the holder's ability (sim/battle-actions.ts:1122-1126, sim/battle.ts:791-794).
- Preserve the existing Bonemerang / Double Kick count and damage path (hit_count's `default`, hit 2 on
  effect[s][0/1]); Double Kick's two contact events go through contact_event (PER_HIT_CONTACT_ROWS), not the step's
  single post-move contact callback.
- WIRE CONTRACT, suspension: BOTH per-hit streams, this `multihit` stream and the I4 `held_extra` stream, are
  restored through a suspended turn. Save `multihit` in a BattleState leaf `multihit_draws` [B,2,20], restored when
  resuming and saved for a deferred residual exactly as effect_draws is (transition.py:715-727, :3210-3211); the
  held_extra row is saved and restored the same way.
- WIRE CONTRACT, exact-chance planners: gpu_engine/chance_consumers.py:211-215 and gpu_engine/phase_d_chance.py:263-267
  currently REFUSE multi-hit contact moves. They must be AMENDED, not have that refusal simply deleted: the planners
  must declare the independent later hits (count, crit/damage, Triple Kick's re-roll), the conditional Effect Spore
  sleep, the held rolls (King's Rock, Focus Band per hit) and their stop predicates (the STOP rules above, the
  Shield Dust / Substitute draw rule, accuracy_roll_read). This module does not edit those files.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import held_extra
from . import mechanics as m


# `hits` encoding (g01 section 2): 0 = not a member of this module, RANGE_2_5 = the [2,5] sample, else a fixed count.
RANGE_2_5 = -1
# data/mods/gen3/scripts.ts:420 `this.battle.sample([2, 2, 2, 3, 3, 3, 4, 5])`.
HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)
MAX_HITS = 5            # the largest count any member can draw (HIT_SAMPLE, fixed 2 and 3)
MAX_ROLL_HIT = 6        # the (crit, damage) columns reach hit 6 for Beat Up (g01 3.3); no M01 member uses it
# data/moves.ts:20049 `return 10 * move.hit;` (Triple Kick's basePowerCallback, read before the BasePower event).
TRIPLE_KICK_POWER_STEP = 10
# data/moves.ts:20154 `chance: 20` (Twineedle's psn secondary); sim/battle-actions.ts:1406-1407 `roll < chance`.
TWINEEDLE_CHANCE = 20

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
SECONDARY_ROWS = {"twineedle": (TWINEEDLE_CHANCE, m.PSN, False, False)}

# Rows this module does not own (count and damage stay damage_moves.hits) whose hits each run their own contact event
# through contact_event: Double Kick is contact (data/moves.ts:3944) and hits twice (:3945). Bonemerang and Beat Up
# are not contact (data/moves.ts:1670, :1164).
PER_HIT_CONTACT_ROWS = ("doublekick",)

# The appended ChanceInputs.multihit stream (g01 section 3.3).
MULTIHIT_SALT = 2645751
COUNT_COLUMN = 0
ACCURACY_COLUMNS = {2: 9, 3: 10}                  # Triple Kick hits 2 and 3
SECONDARY_COLUMNS = {2: 11}                       # Twineedle hit 2
CONTACT_COLUMNS = {2: 12, 3: 13, 4: 14, 5: 15}    # contact-ability roll of hits 2-5 (hit 1: phazing[s])
SLEEP_COLUMNS = {2: 16, 3: 17, 4: 18, 5: 19}      # Effect Spore sleep length of hits 2-5 (hit 1: effect[s][2])
CONTACT_BOUND = 60      # = secondary.apply_contact's phazing bound: 1/3 is roll < 20, 1/10 is roll < 6
SLEEP_BOUND = 4         # = transition.EFFECT_BOUNDS[2]: 2 + roll is random(2, 6) (data/mods/gen3/conditions.ts:12)
MULTIHIT_BOUNDS = ((8,) + (16,) * 8 + (100,) * 3 + (CONTACT_BOUND,) * 4 + (SLEEP_BOUND,) * 4)
MULTIHIT_WIDTH = len(MULTIHIT_BOUNDS)             # 20


class MultiHitTable(NamedTuple):
    hits: jax.Array               # [M] int32: 0 not a member, -1 the [2,5] sample, else a fixed count
    power_per_hit: jax.Array      # [M] bool: Triple Kick, base power 10 * hit
    multiaccuracy: jax.Array      # [M] bool: Triple Kick, hits 2+ re-roll accuracy and stop on a miss
    per_hit_secondary: jax.Array  # [M] bool: Twineedle, the secondary runs after each hit with its own roll
    contact_per_hit: jax.Array    # [M] bool: member or PER_HIT_CONTACT_ROWS row with flags.contact; DamagingHit
    #                               contact abilities run per hit


def from_metadata(metadata):
    """Name-keyed rows: generate_teams.cjs emits no `multihit` field, so the members are named (sources above).

    `contact_per_hit` reads the metadata move row's `flags.contact`, as secondary.from_metadata reads `contact`, for
    the members and for PER_HIT_CONTACT_ROWS (Double Kick); its other cells stay those of a non-member.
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
        jnp.asarray([(name in MEMBERS or name in PER_HIT_CONTACT_ROWS) and flag
                     for name, flag in zip(names, contact)], bool))


def multihit_chance(keys):
    """ChanceInputs.multihit [B,2,20] from the step's split keys (split(state.keys, 2)[:, 1]), by its own fold_in salt,
    the pattern of transition.effect_chance: no existing field and no key advance reads it."""
    bounds = jnp.asarray(MULTIHIT_BOUNDS, jnp.int32)
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, MULTIHIT_SALT), (2, MULTIHIT_WIDTH), 0,
                                                   bounds))(keys)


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


def _check_hit(hit, last, first=1):
    if not isinstance(hit, int) or isinstance(hit, bool) or not first <= hit <= last:
        raise ValueError(f"hit must be a Python int in [{first}, {last}], got {hit!r}")


def hit_rolls(hit, draws, effect, multihit):
    """(crit roll [B], damage roll [B]) for hit `hit`, from the actor's rows: draws [B,12], effect [B,5], multihit
    [B,20]. Hit 1: draws[4], draws[5]; hit 2: effect[0], effect[1]; hit h in 3..6: multihit[2h-5], multihit[2h-4].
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


def contact_rolls(hit, phazing, effect, multihit):
    """(contact roll [B] in [0,60), sleep roll [B] in [0,4)) of hit `hit`'s DamagingHit, from the attacker's rows:
    phazing [B], effect [B,5], multihit [B,20]. Hit 1: phazing[s] and effect[s][2] (the step's existing
    secondary.apply_contact arguments, transition.py:2454-2465); hit h in 2..5: multihit[CONTACT_COLUMNS[h]] and
    multihit[SLEEP_COLUMNS[h]]. Pass them to secondary.apply_contact(roll=..., sleep_roll=...) for that hit."""
    _check_hit(hit, MAX_HITS)
    if hit == 1:
        return jnp.asarray(phazing), effect[:, 2]
    return multihit[:, CONTACT_COLUMNS[hit]], multihit[:, SLEEP_COLUMNS[hit]]


class ContactEvent(NamedTuple):
    roll: jax.Array        # [B] int32 in [0,60): the ability's randomChance (and Effect Spore's status pick)
    sleep_roll: jax.Array  # [B] int32 in [0,4): an Effect Spore sleep's 2 + roll
    eligible: jax.Array    # [B] bool: this hit runs DamagingHit for a member's contact flag


def contact_event(table, move, hit, ran, dealt, substitute_hit, phazing, effect, multihit):
    """The per-hit contact event of a member row: its two rolls (contact_rolls) and its eligibility, the `eligible`
    argument of secondary.apply_contact for hit `hit` (which also checks the holder's ability and the attacker's HP
    and status).

    Eligible when the hit ran (`ran`, from next_hit; True for hit 1 when the move hit), the row is a contact member
    or Double Kick (`contact_per_hit`), the hit's real damage to the Pokemon is positive (`dealt` > 0: the abilities'
    `damage &&`), and no Substitute took it (sim/battle-actions.ts:1122-1126, 1171-1180: a Substitute hit runs no
    DamagingHit). Double Kick's hit 1 and hit 2 use the same selectors as a member's (hit 1 phazing[s] /
    effect[s][2], hit 2 multihit cols 12 / 16), so each hit has its own draws. Other rows get False: their single
    contact event stays the step's existing one.
    """
    roll, sleep = contact_rolls(hit, phazing, effect, multihit)
    eligible = (jnp.asarray(ran, bool) & table.contact_per_hit[move] & (jnp.asarray(dealt) > 0)
                & ~jnp.asarray(substitute_hit, bool))
    return ContactEvent(roll, sleep, eligible)


class SecondaryEvent(NamedTuple):
    roll: jax.Array            # [B] int32 in [0,100)
    drawn: jax.Array           # [B] bool: the simulator draws this hit's random(100) (psn survived ModifySecondaries)
    reaches_target: jax.Array  # [B] bool: drawn and no Substitute took the hit (the poison can land)


def secondary_event(table, move, hit, ran, substitute_hit, secondary, multihit, *, shield_dust):
    """Twineedle's per-hit secondary for hit `hit` (1 or 2): the roll (secondary_roll), whether the simulator draws
    it, and whether it can reach the Pokemon.

    `shield_dust` [B] bool (required) is the CURRENT target's Shield Dust state at this hit (or, equivalently, an
    explicit "Twineedle's psn removed by ModifySecondaries" input). The simulator runs ModifySecondaries on the
    target BEFORE sampling (sim/battle-actions.ts:1400-1403) and Shield Dust keeps only self secondaries
    (data/abilities.ts:4229-4234):
    - direct hit on Shield Dust: no roll is drawn;
    - Substitute hit: the target is null, not false (:1122-1126), `secondaries` skips only false (:1399), and
      runEvent with a null target runs on the battle (sim/battle.ts:791-794), so the holder's Shield Dust does not
      participate: the roll IS drawn, but a null target receives nothing.
    drawn = ran & twineedle & (substitute_hit | ~shield_dust); reaches_target = drawn & ~substitute_hit.
    The caller passes `roll` and `reaches_target` to secondaries.apply (Serene Grace, immunities, Synchronize) and
    counts a PRNG call only where `drawn`; `poison_roll_passes` gives the bare chance test.
    """
    roll = secondary_roll(hit, secondary, multihit)
    sub = jnp.asarray(substitute_hit, bool)
    drawn = (jnp.asarray(ran, bool) & table.per_hit_secondary[move]
             & (sub | ~jnp.asarray(shield_dust, bool)))
    return SecondaryEvent(roll, drawn, drawn & ~sub)


def poison_roll_passes(roll, *, serene_grace=False):
    """[B] bool: random(100) < 20 (data/moves.ts:20154; sim/battle-actions.ts:1406-1407), doubled to 40 by Serene
    Grace's onModifyMove (data/mods/gen4/abilities.ts:406-416)."""
    chance = jnp.where(jnp.asarray(serene_grace, bool), 2 * TWINEEDLE_CHANCE, TWINEEDLE_CHANCE)
    return jnp.asarray(roll) < chance


def later_hit_accuracy(table, move, hit, accuracy, accuracy_stage, evasion_stage, multihit, *, held_table,
                       target_item, foresight=False, sure_hit=False, hustle=False, compound_eyes=False,
                       sand_veil=False):
    """[B] bool: hit `hit` (2 or 3) passes Triple Kick's re-rolled accuracy; True on rows without multiaccuracy.

    data/mods/gen3/scripts.ts:436-462 recomputes, per later hit:
    - the attacker's accuracy stage and the TARGET's evasion stage through ModifyBoost (:440-456). `foresight` [B]
      is the target's foresight volatile (markers.FORESIGHT, from Foresight or Odor Sleuth): its onModifyBoost turns
      a positive evasion stage into 0 (data/moves.ts:6120-6124), as markers.evasion_stage does;
    - ModifyAccuracy on the target (:458): Hustle, Compound Eyes, Sand Veil and the target's Bright Powder
      (data/mods/gen4/items.ts:24-31, x0.9) or Lax Incense (data/mods/gen3/items.ts:164-170, x0.95). `held_table`
      (held_extra.from_metadata) and `target_item` [B] select held_extra.accuracy_hit, the item-aware law; a target
      holding neither equals mechanics.accuracy_hit exactly;
    - the Accuracy event (:459-461): Lock-On / Mind Reader's onSourceAccuracy returns true against its locked target
      (data/moves.ts:10424-10426), so no roll is drawn. `sure_hit` [B] is markers.sure_hit computed for THIS
      attacker and THIS target (not a side flag). Triple Kick has no alwaysHit.
    `held_table` and `target_item` are required: ordinary accuracy without the target's item is not the simulator's.
    """
    _check_hit(hit, 3)
    if hit == 1:
        raise ValueError("hit 1 uses the step's ordinary accuracy result")
    e = jnp.asarray(evasion_stage, jnp.int32)
    e = jnp.where(jnp.asarray(foresight, bool) & (e > 0), 0, e)
    passed = held_extra.accuracy_hit(held_table, target_item, accuracy, accuracy_stage, e,
                                     accuracy_roll(hit, None, multihit), always_hit=sure_hit, hustle=hustle,
                                     compound_eyes=compound_eyes, sand_veil=sand_veil)
    return jnp.where(table.multiaccuracy[move], passed, True)


def accuracy_roll_read(table, move, hit, running, *, sure_hit=False):
    """[B] bool: the simulator draws hit `hit`'s re-rolled accuracy (randomChance at scripts.ts:461): a multiaccuracy
    row whose previous hit ran (`running`) and whose Accuracy event did not return true (`sure_hit`). For the
    exact-chance planners: no draw is counted on a guaranteed hit or on a loop already stopped."""
    _check_hit(hit, 3, first=2)
    return jnp.asarray(running, bool) & table.multiaccuracy[move] & ~jnp.asarray(sure_hit, bool)


def next_hit(hit, count, running, *, target_hp, user_hp, user_asleep, sleep_usable=False, accuracy_passed=True,
             last=MAX_HITS):
    """[B] bool: hit `hit` (2..last) runs, given that hit `hit - 1` ran (`running`). `last` is MAX_HITS for this module's
    members; only Beat Up's caller (Gen 3 batch W17) passes MAX_ROLL_HIT, for its sixth hit.

    data/mods/gen3/scripts.ts:431-466: the loop continues while `i < hits && target.hp && pokemon.hp`, breaks when
    the user is asleep and the move is not sleep-usable (Sleep Talk's call is, :429), and breaks on Triple Kick's
    failed re-roll (`accuracy_passed`, from later_hit_accuracy). `target_hp`, `user_hp` and `user_asleep` are read
    after hit `hit - 1`, its DamagingHit and its Update (a Rough Skin KO or an Effect Spore sleep stops the loop). A
    Substitute broken by an earlier hit does not stop it: moveHit returns undefined, not false, for a Substitute hit
    (sim/battle-actions.ts:1123-1126, :1435-1436). Once a hit does not run no later hit runs.
    """
    if last not in (MAX_HITS, MAX_ROLL_HIT):
        raise ValueError(f"last must be {MAX_HITS} or {MAX_ROLL_HIT}, got {last!r}")
    _check_hit(hit, last)
    if hit == 1:
        raise ValueError("hit 1 is the step's ordinary hit")
    awake = ~(jnp.asarray(user_asleep, bool) & ~jnp.asarray(sleep_usable, bool))
    return (jnp.asarray(running, bool) & (hit <= jnp.asarray(count, jnp.int32))
            & (jnp.asarray(target_hp) > 0) & (jnp.asarray(user_hp) > 0) & awake & jnp.asarray(accuracy_passed, bool))
