"""Gen 3 accuracy, speed and chance held items: Bright Powder, Lax Incense, Macho Brace, Quick Claw, Focus Band,
King's Rock and Shell Bell.

Module only (Gen 3 batch I4-mod): a pure table builder, two chance-stream samplers and lane functions. Nothing here is
called by the step yet. The wire batch (W21-I4-wire) appends the `quick_claw` and `held_extra` ChanceInputs streams
and their saved leaves, and calls these functions at the accuracy, speed, damage-capacity, secondary and after-move
sites. Design note: docs/gen3/g13_nature_quick_claw.md (Quick Claw) and docs/gen3/g01_multi_hit.md section 3.3 (the
two streams' salts). This module defines no volatile bit and no counter (g07 allocates none to I4).

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over gen4 ... gen8 and data/):
- Bright Powder: data/items.ts:671-685 with data/mods/gen4/items.ts:24-32 (no gen3 entry). The Gen 3 handler is
  gen4's: onModifyAccuracyPriority 5, `return accuracy * 0.9` when accuracy is a number. That is a binary64 product
  returned as the new relay value, not a chainModify.
- Lax Incense: data/items.ts:3311-3326, data/mods/gen4/items.ts:224-232 (priority 5) and data/mods/gen3/items.ts:
  164-171, `return accuracy * 0.95`. data/mods/gen8/items.ts:185-188 clears isNonstandard.
- Both run in the ModifyAccuracy event on the TARGET (runEvent('ModifyAccuracy', target, pokemon, move, accuracy),
  data/mods/gen3/scripts.ts:379; :458 for Triple Kick's later hits). They do not run for OHKO moves (:368-378).
  Hustle (data/mods/gen3/abilities.ts:89-96), Compound Eyes (data/mods/gen4/abilities.ts:66-73) and Sand Veil
  (:395-405) use chainModify, which returns nothing (sim/battle.ts:2354-2363) and only changes event.modifier. So the
  item's product replaces the relay value whatever the handler order. runEvent applies the Q12 modifier at the end
  only when the relay value is a non-negative integer (sim/battle.ts:946-950). The roll is
  randomChance(accuracy, 100) = random(100) < accuracy (data/mods/gen3/scripts.ts:386, sim/prng.ts:115-117).
  This is mechanics.accuracy_count's law with one more binary64 multiply before the integer test.
- Macho Brace: data/items.ts:3670-3683 onModifySpe `chainModify(0.5)`. data/mods/gen6/items.ts:94-97 clears
  isNonstandard and has no gen3/gen4/gen5 entry. ModifySpe runs in getStat (sim/pokemon.ts:652-656) after the stage
  (:636-650). Swift Swim / Chlorophyll (chainModify(2)) and Gen 3 paralysis (data/mods/gen4/conditions.ts:7-14
  chainModify(0.25), priority -101 from data/conditions.ts:30) are in the same event. Their factors chain into ONE
  Q12 modifier (sim/battle.ts:2354-2363), applied once (sim/battle.ts:946-950). getStat caps Speed at 10000
  (sim/pokemon.ts:658).
- Quick Claw: data/mods/gen3/items.ts:301-306 removes gen4's onBeforeTurn / onCustap (data/mods/gen4/items.ts:364-
  382 also removes the base onFractionalPriority). Gen 3 getActionSpeed (data/mods/gen3/scripts.ts:36-47) returns
  65535 when `battle.quickClawRoll && hasItem('quickclaw')`. The roll is `randomChance(1, 5)` once per turn for the
  whole battle, at the end of endTurn just before the move request (sim/battle.ts:1831-1832). It starts false
  (sim/battle.ts:273). Battle start runs endTurn before turn 1's request (sim/battle.ts:2000-2002, :3013-3030), so
  turn 1 has a roll; the leads' switch-in ordering on turn 0 does not (the roll is still false then).
  getActionSpeed feeds every action's speed (sim/battle.ts:2722-2731) and pokemon.speed (sim/pokemon.ts:577-578).
  pokemon.speed is refreshed at commitChoices (sim/battle.ts:3074), insertChoice (sim/battle-queue.ts:384-386) and
  the residual action (sim/battle.ts:2871). It is the speed of every event handler (sim/battle.ts:1018-1020). So the
  residual order uses Quick Claw too (docs/gen3/g13 open question 3, now READ). hasItem (sim/pokemon.ts:1918-1925)
  has no HP check, and Gen 3 ignoringItem (:900-907) is false without Klutz / Embargo / Magic Room (none in Gen 3).
- Focus Band: data/items.ts:2265-2280, no gen3/gen4 entry (data/mods/gen2/items.ts:64-72 is not in the Gen 3
  chain). onDamagePriority -40: `if (randomChance(1, 10) && damage >= target.hp && effect.effectType === 'Move')
  return target.hp - 1`. The random check is the FIRST operand (data/items.ts:2273), so every Damage event that
  reaches the handler consumes a roll, lethal or not, Move or not; only a lethal Move-effect event can activate.
  The Damage event (sim/battle.ts:2155) does not run for Substitute damage (the gen4 Substitute takes it in
  onTryPrimaryHit, data/mods/gen4/moves.ts:1309-1340), nor at 0 HP (:2139) or for an inactive target (:2143).
  Endure's onDamage (priority -10, data/mods/gen4/moves.ts:434-438: Move effect, not futuremove, damage >= hp) and
  False Swipe's (priority -20, data/moves.ts:5154-5157) run first and lower the damage to hp - 1, so Focus Band
  then sees damage < hp and does not activate. At 1 HP that relay value is 0, and a falsy return stops the event
  (sim/battle.ts:929-937), so the Focus Band handler is not even called: no roll. A Future Sight / Doom Desire hit
  is Move damage (trySpreadMoveHit with a Move, data/conditions.ts:417-419), and Endure skips it (`!futuremove`).
  The confusion self-hit IS Move damage: Gen 3 inherits gen4's confusion, which calls this.damage(..., {id:
  'confused', effectType: 'Move', type: '???'}) (data/mods/gen4/conditions.ts:77-84); battle.damage passes the
  object to spreadDamage (sim/battle.ts:2229-2238), which keeps a non-string effect (:2131) and runs the Damage
  event with it (:2155). So Focus Band can save a confused holder from its own hit. The Jump Kick / High Jump Kick
  crash is also Move damage: onMoveFail calls this.damage(..., source, source, move) with the move itself
  (data/mods/gen3/moves.ts:360-365, :375-380), fired from useMove's MoveFail (data/mods/gen3/scripts.ts:276-278).
- King's Rock: data/items.ts:3223-3245 (onModifyMovePriority -1) with data/mods/gen3/items.ts:138-152. The Gen 3
  onModifyMove pushes `{chance: 10, volatileStatus: 'flinch'}` onto move.secondaries when move.id is in the Gen 3
  list (:142). Unlike the base handler it does NOT skip a move that already has a flinch secondary, so Twister,
  Rolling Kick, Sky Attack and Snore roll two independent flinch secondaries. Serene Grace's onModifyMove
  (data/abilities.ts:4128-4138 priority -2; data/mods/gen4/abilities.ts:406-416 keeps it) runs after King's Rock
  (-1) and doubles it to 20. Each secondary rolls its own random(100) < chance (sim/battle-actions.ts:1396-1411).
  Shield Dust removes it (data/abilities.ts:4229-4233). The list names 'hiddenpower'. Every typed Hidden Power has
  that id in battle (sim/dex-moves.ts:479 placeholderFor; sim/pokemon.ts:378-380). Twineedle is NOT in the list
  (:142), so it gets no King's Rock secondary at all (its own secondary is poison). The secondary is pushed LAST
  (:146), so the move's own secondaries roll first. It is appended once, at ModifyMove, from the item held then; it
  is not re-read after a hit. Draw versus effect: secondaries() (sim/battle-actions.ts:1396-1411) rolls
  random(100) for every target that is not `false`. A Substitute hit sets the target to null, not false
  (:1123-1126), so the roll is still consumed against a Substitute; ModifySecondaries then runs on a null target,
  which becomes the battle and finds no Pokemon handlers (sim/battle.ts:791, :1077, :1094), so the substitute holder's Shield Dust does not
  filter it (INFERRED from those lines). A fainted target is not set false either (:1130-1151), so its roll is
  consumed. Inner Focus and Focus Punch preparation stop the flinch, not the roll. Bide's release is a generated
  move passed straight to tryMoveHit inside Bide's BeforeMove (data/mods/gen3/moves.ts:84-97), with no ModifyMove,
  so it carries no King's Rock secondary, and since BeforeMove then returns false no AfterMoveSecondarySelf runs
  (Shell Bell does not heal).
- Shell Bell: data/items.ts:5676-5690 onAfterMoveSecondarySelf: `if (move.totalDamage && !pokemon.forceSwitchFlag)
  this.heal(move.totalDamage / 8, pokemon)`. AfterMoveSecondarySelf runs only when the move succeeded
  (data/mods/gen3/scripts.ts:276-284), after recoil (:482-484). totalDamage is the HP the target lost, summed over
  hits (:412-479; sim/battle.ts:2171 and sim/pokemon.ts:1618-1628 return the HP actually lost). A Substitute hit
  adds nothing: moveHit returns undefined for it (sim/battle-actions.ts:1123-1126, :1435-1436). heal() makes an
  amount in (0, 1] equal to 1 and truncates (sim/battle.ts:2301-2302). It fails at 0 HP or full HP (:2306-2308).
  forceSwitchFlag is set only on a drag target (sim/battle-actions.ts:1420) or by Red Card (data/items.ts:5186,
  Gen 5), so the user never has it in Gen 3 (INFERRED).

Chance layout (held_extra [B, 2, HELD_EXTRA_WIDTH = 15]; NEEDS ALLOCATION IN g07 / G01, registered in
docs/gen3/g13_nature_quick_claw.md section 2). Row s belongs to side s. Every column is an independent draw.
  0-5   King's Rock, hits 1-6 of side s's move (bound 100)
  6-11  Focus Band of side s's TARGET, hits 1-6 of side s's move (bound 10)
  12    Focus Band of side s's active, a delayed attack landing on side s at the residual (bound 10)
  13    Focus Band of side s's active, its own confusion self-hit (bound 10)
  14    Focus Band of side s's active, its own Jump Kick / High Jump Kick crash (bound 10)
Columns 13 and 14 each have at most one consumer per side per turn: a side's active runs BeforeMove at most once
per turn in Gen 3 singles. A confusion self-hit returns false from BeforeMove (data/mods/gen4/conditions.ts:84), so
that turn the side's move does not run and cannot crash. A crash needs useMove to run, so it cannot share a turn
with a self-hit (INFERRED from the same lines and data/mods/gen3/scripts.ts:276-278). They are separate columns,
not a reuse of column 6, so no exclusivity argument against the target's hit-1 Band is needed.
quick_claw [B] (bound 5) is saved in quick_claw_draw [B] int32, whose 'no roll' sentinel is NO_QUICK_CLAW_ROLL = -1.

CONTRACTS for the wire batch (from the I4 review; binding):
- Hit selectors (callers M01 multi-hit, M11d Beat Up): kings_rock_roll / focus_band_roll accept a Python int (a
  statically unrolled per-hit loop) OR an integer array, scalar or [B] (array indexing, a traced loop index).
  Hits 1-6 use independent King's Rock and Focus Band columns. Recompute capacity and effects from the current
  HP, item and Substitute on every hit, and stop on an actual KO. Out-of-range array hits return an inert roll.
- Kick crash (M11d): the crash damage is Move damage on the user. Pass the user's item, HP and crash damage to
  focus_band_activates with roll = focus_band_crash_roll(user's row). Do not use column 6 for it.
- Confusion self-hit: pass the confused active's item, HP and confusion damage with roll =
  focus_band_confusion_roll(its own row), substitute_hit=False (this.damage bypasses the Substitute), and the
  actual Endure state. An activation leaves the holder at 1 HP, so the confusion self-KO cancellation at
  transition.py:1209-1216 must not fire.
- Delayed attacks (M07): column 12 is indexed by the LANDING target's side. Pass enduring=False, the actual
  Substitute state and the holder at impact, before HP loss. Apply the current evasion items at impact.
- False Swipe (M11a): feed damage after False Swipe's -20 cap (formula_moves.false_swipe_damage), before Focus
  Band's -40 test, with eligible = its focus_band_reached; never pass raw lethal damage. Keep Substitute separate.
- Pursuit interception (pursuit.py:89-99) goes through focus_band_activates (the Pursuit user's row, hit 1) and
  shell_bell, not just the ordinary transition damage path.
- Every later Triple Kick roll (data/mods/gen3/scripts.ts:436-462) and every delayed impact goes through
  accuracy_hit with the target's CURRENT item.
- Draw versus activation: focus_band_event and kings_rock_event return `drawn` (the simulator consumed a PRNG call
  there) apart from the effect; focus_band_activates / kings_rock_flinch return the effect only. The comparator
  must keep the simulator's event order: Focus Band's roll is inside the Damage event before the HP loss;
  King's Rock's is in secondaries() after the move's own secondaries. Separate engine columns are not evidence of
  identical simulator seed consumption.
- Twineedle has no King's Rock secondary (data/mods/gen3/items.ts:142); docs/gen3/g01_multi_hit.md:42 must be
  corrected by its owner. Bide's release: pass bide_release=True to the King's Rock and Shell Bell helpers.
- King's Rock is decided from the user's item at ModifyMove, once per move, not re-read after a hit.
- Quick Claw: quick_claw_draw starts at NO_QUICK_CLAW_ROLL (-1); the leads' entry on turn 0 has no roll. An
  ordinary turn takes the fresh draw (turn_quick_claw_draw); resumed actions, the residual and replacement sorting
  reuse the saved draw. Priority still wins; tied lucky holders go to the existing tie coin. The residual guards
  limited to 10000 (transition.py:2677, :2691) must admit 65535. Emit no Quick Claw activation line (Gen 3 has
  none: data/mods/gen3/scripts.ts:36-47 writes nothing).
"""
from functools import lru_cache
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import mechanics as m


BRIGHT_POWDER = "brightpowder"
LAX_INCENSE = "laxincense"
MACHO_BRACE = "machobrace"
QUICK_CLAW = "quickclaw"
FOCUS_BAND = "focusband"
KINGS_ROCK = "kingsrock"
SHELL_BELL = "shellbell"
MEMBERS = (BRIGHT_POWDER, LAX_INCENSE, MACHO_BRACE, QUICK_CLAW, FOCUS_BAND, KINGS_ROCK, SHELL_BELL)

# Accuracy items: `evasion_item` code -> the binary64 factor its handler multiplies the relay value by.
# data/mods/gen4/items.ts:30 `accuracy * 0.9`; data/mods/gen3/items.ts:169 `accuracy * 0.95`.
NO_EVASION_ITEM, BRIGHT_POWDER_CODE, LAX_INCENSE_CODE = 0, 1, 2
EVASION_ITEMS = {BRIGHT_POWDER: BRIGHT_POWDER_CODE, LAX_INCENSE: LAX_INCENSE_CODE}
EVASION_FACTORS = (None, 0.9, 0.95)

# data/items.ts:3678 chainModify(0.5): nextMod = trunc(0.5 * 4096) (sim/battle.ts:2361).
MACHO_BRACE_Q12 = 2048
# Swift Swim / Chlorophyll chainModify(2) and Gen 3 paralysis chainModify(0.25) (data/mods/gen4/conditions.ts:11).
DOUBLED_Q12 = 8192
PARALYSIS_Q12 = 1024
# sim/pokemon.ts:658: Speed above 10000 is capped (the format has no `trunc` rule).
SPEED_CAP = 10000
# data/mods/gen3/scripts.ts:44 `speed = 65535`.
QUICK_CLAW_SPEED = 65535

# Chance streams. Salts are the g01 3.3 allocations (quick_claw 3464101, held_extra 4242640).
QUICK_CLAW_SALT = 3464101
QUICK_CLAW_BOUND = 5            # sim/battle.ts:1832 randomChance(1, 5): random(5) < 1, active when the draw is 0
NO_QUICK_CLAW_ROLL = -1         # quick_claw_draw default: quickClawRoll starts false (sim/battle.ts:273)
HELD_EXTRA_SALT = 4242640
MAX_ROLL_HIT = 6                # hits 1..6 (Beat Up reaches 6, g01 3.3)
KINGS_ROCK_COLUMNS = tuple(range(0, 6))       # hit h -> column h - 1, bound 100 (secondary random(100))
FOCUS_BAND_COLUMNS = tuple(range(6, 12))      # hit h taken by the target -> column 5 + h, bound 10
FOCUS_BAND_DELAYED_COLUMN = 12                # Future Sight / Doom Desire landing on this side, bound 10
FOCUS_BAND_CONFUSION_COLUMN = 13              # this side's active hits itself in confusion, bound 10
FOCUS_BAND_CRASH_COLUMN = 14                  # this side's active crashes (Jump Kick / High Jump Kick), bound 10
HELD_EXTRA_WIDTH = 15
HELD_EXTRA_BOUNDS = (100,) * 6 + (10,) * 6 + (10,) + (10,) + (10,)
KINGS_ROCK_BOUND = 100          # sim/battle-actions.ts:1403 random(100)
FOCUS_BAND_BOUND = 10           # data/items.ts:2273 randomChance(1, 10): random(10) < 1, active when the draw is 0

# data/mods/gen3/items.ts:142, copied in order. :143 notes Tickle has the flag but never flinches.
KINGS_ROCK_CHANCE = 10
KINGS_ROCK_MOVES = (
    'aerialace', 'aeroblast', 'aircutter', 'armthrust', 'barrage', 'beatup', 'bide', 'bind', 'blastburn', 'bonerush',
    'bonemerang', 'bounce', 'brickbreak', 'bulletseed', 'clamp', 'cometpunch', 'crabhammer', 'crosschop', 'cut', 'dig',
    'dive', 'doublekick', 'doubleslap', 'doubleedge', 'dragonbreath', 'dragonclaw', 'dragonrage', 'drillpeck',
    'earthquake', 'eggbomb', 'endeavor', 'eruption', 'explosion', 'extremespeed', 'falseswipe', 'feintattack',
    'firespin', 'flail', 'fly', 'frenzyplant', 'frustration', 'furyattack', 'furycutter', 'furyswipes', 'gust',
    'hiddenpower', 'highjumpkick', 'hornattack', 'hydrocannon', 'hydropump', 'hyperbeam', 'iceball', 'iciclespear',
    'jumpkick', 'karatechop', 'leafblade', 'lowkick', 'machpunch', 'magicalleaf', 'magnitude', 'megakick', 'megapunch',
    'megahorn', 'meteormash', 'mudshot', 'muddywater', 'nightshade', 'outrage', 'overheat', 'payday', 'peck',
    'petaldance', 'pinmissile', 'poisontail', 'pound', 'psychoboost', 'psywave', 'quickattack', 'rage', 'rapidspin',
    'razorleaf', 'razorwind', 'return', 'revenge', 'reversal', 'rockblast', 'rockthrow', 'rollingkick', 'rollout',
    'sandtomb', 'scratch', 'seismictoss', 'selfdestruct', 'shadowpunch', 'shockwave', 'signalbeam', 'silverwind',
    'skullbash', 'skyattack', 'skyuppercut', 'slam', 'slash', 'snore', 'solarbeam', 'sonicboom', 'spikecannon',
    'spitup', 'steelwing', 'strength', 'struggle', 'submission', 'surf', 'swift', 'tackle', 'takedown', 'thrash',
    'triplekick', 'twister', 'uproar', 'visegrip', 'vinewhip', 'vitalthrow', 'volttackle', 'watergun', 'waterpulse',
    'waterfall', 'weatherball', 'whirlpool', 'wingattack', 'wrap',
)
HIDDEN_POWER = "hiddenpower"

# data/items.ts:5685 `move.totalDamage / 8`.
SHELL_BELL_DIVISOR = 8


class HeldExtraTable(NamedTuple):
    evasion_item: jax.Array     # [I] int32: 0 none, 1 Bright Powder, 2 Lax Incense (EVASION_FACTORS index)
    macho_brace: jax.Array      # [I] bool
    quick_claw: jax.Array       # [I] bool
    focus_band: jax.Array       # [I] bool
    kings_rock: jax.Array       # [I] bool
    shell_bell: jax.Array       # [I] bool
    kings_rock_move: jax.Array  # [M] bool: the move's id is in the Gen 3 King's Rock list (every Hidden Power alias)
    lansat: jax.Array           # [I] bool, Gen 3 batch W20 (I3), appended: Lansat Berry (consume_pinch_extra)
    starf: jax.Array            # [I] bool, Gen 3 batch W20 (I3), appended: Starf Berry (consume_pinch_extra)


def _kings_rock_name(name):
    return name in KINGS_ROCK_MOVES or name.startswith(HIDDEN_POWER)


def from_metadata(metadata):
    """Name-keyed rows from the vocabulary (generate_teams.cjs emits no item handler fields)."""
    vocab = metadata["vocabulary"]
    items = vocab["items"]
    moves = vocab.get("moves", ["_none"])
    flag = lambda name: jnp.asarray([item == name for item in items], bool)
    return HeldExtraTable(
        jnp.asarray([EVASION_ITEMS.get(item, NO_EVASION_ITEM) for item in items], jnp.int32),
        flag(MACHO_BRACE), flag(QUICK_CLAW), flag(FOCUS_BAND), flag(KINGS_ROCK), flag(SHELL_BELL),
        jnp.asarray([_kings_rock_name(move) for move in moves], bool), flag(LANSAT), flag(STARF))


# ---------------------------------------------------------------------------------------------------- chance streams

def quick_claw_chance(keys):
    """ChanceInputs.quick_claw [B] in [0, 5) from the step's split keys (split(state.keys, 2)[:, 1]), by its own
    fold_in salt (the transition.effect_chance pattern: no existing field and no key advance reads it)."""
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, QUICK_CLAW_SALT), (), 0,
                                                   QUICK_CLAW_BOUND))(keys)


def held_extra_chance(keys):
    """ChanceInputs.held_extra [B,2,15] from the step's split keys, by its own fold_in salt. Row s belongs to side s:
    columns 0-5 are King's Rock rolls for hits 1-6 of s's move (bound 100), columns 6-11 are Focus Band rolls for
    hits 1-6 taken by s's target (bound 10). Column 12 is Focus Band for a delayed attack that lands on side s at
    the residual, column 13 for side s's own confusion self-hit, column 14 for side s's own kick crash (bound 10)."""
    bounds = jnp.asarray(HELD_EXTRA_BOUNDS, jnp.int32)
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, HELD_EXTRA_SALT), (2, HELD_EXTRA_WIDTH),
                                                   0, bounds))(keys)


def _check_hit(hit):
    if isinstance(hit, bool) or not isinstance(hit, (int, np.integer)) or not 1 <= int(hit) <= MAX_ROLL_HIT:
        raise ValueError(f"hit must be an integer in [1, {MAX_ROLL_HIT}], got {hit!r}")


def _hit_column(held_extra, first_column, hit, inert):
    """held_extra[:, first_column + hit - 1] for a 1-based hit.

    A Python int (or numpy integer) is checked and sliced statically: the statically unrolled per-hit loop. Any other
    value must be an integer array, scalar (a traced loop index, e.g. inside lax.fori_loop) or [B] (a per-lane hit
    number); it is gathered, and a lane whose hit is outside 1..6 gets `inert`, a roll that can never take effect
    (the caller still gates the hit with `eligible`)."""
    if isinstance(hit, bool) or isinstance(hit, float):
        raise ValueError(f"hit must be an integer in [1, {MAX_ROLL_HIT}], got {hit!r}")
    if isinstance(hit, (int, np.integer)):
        _check_hit(hit)
        return held_extra[:, first_column + int(hit) - 1]
    h = jnp.asarray(hit)
    if not jnp.issubdtype(h.dtype, jnp.integer) or h.ndim > 1:
        raise ValueError(f"hit must be an integer scalar or [B] array, got dtype {h.dtype} ndim {h.ndim}")
    h = h.astype(jnp.int32)
    valid = (h >= 1) & (h <= MAX_ROLL_HIT)
    column = first_column + jnp.clip(h, 1, MAX_ROLL_HIT) - 1
    if h.ndim == 0:
        roll = jnp.take(held_extra, column, axis=1)
    else:
        roll = jnp.take_along_axis(held_extra, column[:, None], axis=1)[:, 0]
    return jnp.where(valid, roll, jnp.int32(inert)).astype(jnp.int32)


def kings_rock_roll(hit, held_extra):
    """[B] King's Rock roll in [0, 100) for hit `hit` (1-based) of the acting side's move: held_extra[:, hit - 1]
    (the actor's row [B,15]). `hit` is a Python int or an integer array (see _hit_column); an out-of-range array hit
    gives 100, which no chance (at most 20) exceeds."""
    return _hit_column(held_extra, KINGS_ROCK_COLUMNS[0], hit, KINGS_ROCK_BOUND)


def focus_band_roll(hit, held_extra):
    """[B] Focus Band roll in [0, 10) for hit `hit` of the acting side's move, taken by its target:
    held_extra[:, 5 + hit] (the ACTOR's row [B,15]). An out-of-range array hit gives 10, which never activates."""
    return _hit_column(held_extra, FOCUS_BAND_COLUMNS[0], hit, FOCUS_BAND_BOUND)


def focus_band_delayed_roll(held_extra):
    """[B] Focus Band roll in [0, 10) for a delayed attack landing on the side whose row [B,15] is given."""
    return held_extra[:, FOCUS_BAND_DELAYED_COLUMN]


def focus_band_confusion_roll(held_extra):
    """[B] Focus Band roll in [0, 10) for the confusion self-hit of the active whose own side's row [B,15] is given
    (data/mods/gen4/conditions.ts:77-84: Move-effect damage)."""
    return held_extra[:, FOCUS_BAND_CONFUSION_COLUMN]


def focus_band_crash_roll(held_extra):
    """[B] Focus Band roll in [0, 10) for the Jump Kick / High Jump Kick crash of the active whose own side's row
    [B,15] is given (data/mods/gen3/moves.ts:360-365, :375-380: the move itself is the damage effect)."""
    return held_extra[:, FOCUS_BAND_CRASH_COLUMN]


# ---------------------------------------------------------------------------------------------------- accuracy

def accuracy_count(accuracy, accuracy_stage, evasion_stage, *, evasion_item=NO_EVASION_ITEM, hustle=False,
                   compound_eyes=False, sand_veil=False):
    """Host law: hits among rolls 0..99 for an ordinary (non-OHKO) Gen 3 move against a target holding
    `evasion_item` (0 none, 1 Bright Powder, 2 Lax Incense).

    With no item this IS mechanics.accuracy_count. With an item, the item's binary64 product (Python floats are IEEE
    binary64, like JavaScript numbers) is taken after the stages and before runEvent's integer test, which decides
    whether the Hustle / Compound Eyes / Sand Veil Q12 modifier applies (sim/battle.ts:946-950). Example: accuracy
    100 at evasion +1 is 75.0, which Hustle makes 60. With Bright Powder it is 67.5: not an integer, so the
    modifier is skipped and the count is ceil(67.5) = 68.
    """
    if evasion_item == NO_EVASION_ITEM:
        return m.accuracy_count(accuracy, accuracy_stage, evasion_stage, hustle=hustle,
                                compound_eyes=compound_eyes, sand_veil=sand_veil)
    if type(evasion_item) is not int or evasion_item not in (BRIGHT_POWDER_CODE, LAX_INCENSE_CODE):
        raise ValueError('EVASION_ITEM_DOMAIN: 0, 1 (Bright Powder) or 2 (Lax Incense)')
    if (type(accuracy) is not int or not 0 <= accuracy <= 100
            or any(type(v) is not int or not -6 <= v <= 6 for v in (accuracy_stage, evasion_stage))):
        raise ValueError('ACCURACY_DOMAIN: integer accuracy0..100 and stages-6..6 required')
    # data/mods/gen3/scripts.ts:342-366, the same binary64 steps as mechanics.accuracy_count.
    boosts = (1, 4/3, 5/3, 2, 7/3, 8/3, 3)
    value = float(accuracy)
    a, e = accuracy_stage, evasion_stage
    value = value * boosts[a] if a > 0 else value / boosts[-a]
    value = value / boosts[e] if e > 0 else value * boosts[-e]
    # The target's item handler returns `accuracy * factor` (gen4/items.ts:30, gen3/items.ts:169).
    value = value * EVASION_FACTORS[evasion_item]
    # mechanics.accuracy_count's Q12 event modifier for the chainModify abilities, then runEvent's integer test.
    factor = 5324 if compound_eyes else 3277 if hustle else 4096
    factor = (factor * (3276 if sand_veil else 4096) + 2048) >> 12
    if value.is_integer():
        value = (int(value) * factor + 2047) // 4096
    return max(0, min(100, math.ceil(value)))


@lru_cache(maxsize=1)
def accuracy_counts():
    """[3, 6, 101, 13, 13] int32 host table: [evasion_item, modifier, accuracy, accuracy_stage + 6, evasion_stage + 6].

    The modifier index is mechanics'(Hustle, Compound Eyes, Sand Veil) order (mechanics._ACCURACY_MODIFIERS) and
    plane 0 is mechanics._ACCURACY_COUNTS itself, so a holder of no accuracy item gets the existing law bitwise.
    Built on first use (about 2 x 10^5 host evaluations), not at import.
    """
    planes = [np.asarray(m._ACCURACY_COUNTS, np.int32)]
    for item in (BRIGHT_POWDER_CODE, LAX_INCENSE_CODE):
        planes.append(np.asarray([[[[accuracy_count(base, a, e, evasion_item=item, hustle=h, compound_eyes=c,
                                                    sand_veil=s)
                                     for e in range(-6, 7)] for a in range(-6, 7)] for base in range(101)]
                                  for h, c, s in m._ACCURACY_MODIFIERS], np.int32))
    return np.stack(planes)


def accuracy_hit(table, target_item, accuracy, accuracy_stage, evasion_stage, roll, *, always_hit=False, hustle=False,
                 compound_eyes=False, sand_veil=False):
    """[B] bool, a drop-in for mechanics.accuracy_hit that also reads the TARGET's held item (`target_item`, [B] item
    ids). Rows whose target holds neither Bright Powder nor Lax Incense equal mechanics.accuracy_hit exactly.
    `always_hit` (accuracy true, Lock-On / Mind Reader) and the OHKO rule (ohko.accuracy) stay the caller's, as for
    mechanics.accuracy_hit. Gen 3 Minimize grants NO guaranteed accuracy: data/mods/gen5/moves.ts:563-569 sets the
    condition's onAccuracy to undefined, and Gen 3 inherits that; it only raises evasion (data/mods/gen4/moves.ts:
    906-911), which is the ordinary evasion stage here. Use this for every Triple Kick roll after the first
    (data/mods/gen3/scripts.ts:458) and every delayed impact, with the target's item at that moment."""
    code = table.evasion_item[jnp.asarray(target_item, jnp.int32)]
    a = jnp.clip(jnp.asarray(accuracy_stage, jnp.int32), -6, 6)
    e = jnp.clip(jnp.asarray(evasion_stage, jnp.int32), -6, 6)
    modifier = jnp.where(compound_eyes, 3 + jnp.asarray(sand_veil, jnp.int32),
        jnp.where(hustle, jnp.where(sand_veil, 2, 1), jnp.where(sand_veil, 5, 0)))
    count = jnp.asarray(accuracy_counts())[code, modifier, jnp.clip(jnp.asarray(accuracy, jnp.int32), 0, 100),
                                           a + 6, e + 6]
    return jnp.asarray(always_hit) | (jnp.asarray(roll) < count)


# ---------------------------------------------------------------------------------------------------- speed

def _chain(previous, following):
    """sim/battle.ts:2362: ((M * M') + 0x800) >> 12 on Q12 integers."""
    return (previous * following + 2048) >> 12


def speed_modifier_q12(table, item, *, doubled=False, paralyzed=False):
    """[...] int32 Q12 ModifySpe modifier of one holder: Swift Swim / Chlorophyll (`doubled`), Macho Brace, then
    paralysis (priority -101). Every factor is a power of two, so the chain is exact and its order does not matter."""
    q = jnp.full(jnp.shape(jnp.asarray(item)), 4096, jnp.int32)
    q = jnp.where(jnp.asarray(doubled, bool), _chain(q, DOUBLED_Q12), q)
    q = jnp.where(table.macho_brace[jnp.asarray(item, jnp.int32)], _chain(q, MACHO_BRACE_Q12), q)
    return jnp.where(jnp.asarray(paralyzed, bool), _chain(q, PARALYSIS_Q12), q)


def quick_claw_active(table, item, quick_claw_draw):
    """[...] bool: battle.quickClawRoll && hasItem('quickclaw') (data/mods/gen3/scripts.ts:43). The roll is active
    when the saved draw is 0 (randomChance(1, 5)); any other value, including NO_QUICK_CLAW_ROLL, is inactive."""
    return table.quick_claw[jnp.asarray(item, jnp.int32)] & (jnp.asarray(quick_claw_draw, jnp.int32) == 0)


def turn_quick_claw_draw(saved, fresh, *, ordinary_turn):
    """[B] int32 quick_claw_draw to use (and save) for this step.

    Showdown rolls quickClawRoll once at the end of endTurn, just before the move request (sim/battle.ts:1831-1834),
    and keeps it until the next endTurn. So the draw changes only on a step that answers a move request
    (`ordinary_turn`): it takes `fresh` (quick_claw_chance). A step that only resumes the turn (replacement choices,
    a suspended action) keeps `saved`, which also covers the residual and the replacement sort. Before the first
    move request it is NO_QUICK_CLAW_ROLL: battle start switches the leads in before the first endTurn
    (sim/battle.ts:273, :2000-2002, :3013-3030), so lead entry never sees a roll."""
    return jnp.where(jnp.asarray(ordinary_turn, bool), jnp.asarray(fresh, jnp.int32),
                     jnp.asarray(saved, jnp.int32)).astype(jnp.int32)


def action_speed(table, item, boosted_speed, *, doubled=False, paralyzed=False, quick_claw_draw=NO_QUICK_CLAW_ROLL,
                 alive=True, fainted_speed=None):
    """[...] int32 Gen 3 getActionSpeed (data/mods/gen3/scripts.ts:36-47) for each active.

    `boosted_speed` is the staged stat (mechanics.boosted_stat, sim/pokemon.ts:636-650). The ModifySpe chain is one
    Q12 modify (speed_modifier_q12; Showdown modify, sim/battle.ts:2365-2376 = mechanics.modify), then the 10000 cap
    (sim/pokemon.ts:658). For a fainted active (`alive` False) the result is `fainted_speed`, the step's existing rule
    (transition._speeds returns the unboosted stat). Quick Claw then sets 65535 for a holder in a turn whose roll is
    active, alive or not: getActionSpeed has no HP check and Gen 3 hasItem ignores no item (sim/pokemon.ts:1918-1925,
    :900-907). With no Macho Brace and no active Quick Claw this equals the step's present composition
    (entry.speed_modifier's x2, then mechanics.paralyzed_speed).
    """
    q = speed_modifier_q12(table, item, doubled=doubled, paralyzed=paralyzed)
    speed = jnp.minimum(SPEED_CAP, m.modify(jnp.asarray(boosted_speed, jnp.int32), q, 4096))
    if fainted_speed is not None:
        speed = jnp.where(jnp.asarray(alive, bool), speed, jnp.asarray(fainted_speed, jnp.int32))
    return jnp.where(quick_claw_active(table, item, quick_claw_draw), QUICK_CLAW_SPEED, speed).astype(jnp.int32)


# ---------------------------------------------------------------------------------------------------- Focus Band

class FocusBand(NamedTuple):
    drawn: jax.Array      # [B] bool the handler ran, so randomChance(1, 10) consumed a simulator roll
    activated: jax.Array  # [B] bool the holder is left at 1 HP ('-activate|...|item: Focus Band')


def focus_band_event(table, target_item, hp, damage, roll, *, enduring=False, substitute_hit=False,
                     move_effect=True, eligible=True):
    """FocusBand(drawn, activated) for one Damage event on the holder (data/items.ts:2271-2277).

    `damage` is the damage entering Focus Band's handler: the step's damage (transition.py:1597), AFTER False Swipe's
    -20 cap (formula_moves.false_swipe_damage; never pass raw lethal False Swipe damage) and before Endure's, which
    this function applies. `roll` in [0, 10) is the event's own column: focus_band_roll(hit, actor row) for a hit,
    focus_band_delayed_roll / focus_band_confusion_roll / focus_band_crash_roll (the holder's own side's row) for a
    delayed impact, a confusion self-hit, a kick crash. It activates at 0.

    `drawn`: the handler is reached. Not for a non-holder, at 0 HP (sim/battle.ts:2139), on a Substitute hit (no
    Damage event on the Pokemon), or when `eligible` is False (no Damage event, e.g. an inactive target, :2143, or
    False Swipe's 0 at a 1-HP target: formula_moves' `focus_band_reached`). Not either when Endure (`enduring`: the
    Endure volatile is up; it applies to Move effects other than Future Sight / Doom Desire, data/mods/gen4/moves.ts:
    434-438) caps lethal damage at a 1-HP holder: hp - 1 = 0 is falsy and stops the event (sim/battle.ts:929-937).
    Otherwise the roll is consumed even for a non-lethal or non-Move event (the random check is the first operand at
    data/items.ts:2273).

    `activated`: drawn, roll 0, damage >= hp, a Move effect (`move_effect`; True for hits, delayed impacts, the
    confusion self-hit and the kick crash; False for recoil, residuals, weather and other condition damage), and not
    already capped by Endure (priority -10 ran first and left hp - 1 < hp). The caller then caps the HP loss at
    hp - 1 (capacity(focus_band=activated)).
    """
    hp = jnp.asarray(hp, jnp.int32)
    damage = jnp.asarray(damage, jnp.int32)
    move_effect = jnp.asarray(move_effect, bool)
    lethal = damage >= hp
    holder = (jnp.asarray(eligible, bool) & table.focus_band[jnp.asarray(target_item, jnp.int32)] & (hp > 0)
              & ~jnp.asarray(substitute_hit, bool))
    endured = jnp.asarray(enduring, bool) & move_effect & lethal
    drawn = holder & ~(endured & (hp == 1))
    activated = drawn & (jnp.asarray(roll, jnp.int32) == 0) & lethal & move_effect & ~endured
    return FocusBand(drawn, activated)


def focus_band_activates(table, target_item, hp, damage, roll, *, enduring=False, substitute_hit=False,
                         move_effect=True, eligible=True):
    """[B] bool: focus_band_event(...).activated. Kept as a bool so the existing callers (formula_moves,
    future_attack and their tests) need no change; use focus_band_event for the draw."""
    return focus_band_event(table, target_item, hp, damage, roll, enduring=enduring, substitute_hit=substitute_hit,
                            move_effect=move_effect, eligible=eligible).activated


def capacity(hp, *, substitute_hp=0, substitute_hit=False, enduring=False, focus_band=False):
    """[B] int32 most HP one hit can remove: the Substitute's HP on a Substitute hit, else hp - 1 under Endure or an
    activated Focus Band, else hp. This is transition.py:1596 with `enduring | focus_band` in place of `enduring`."""
    hp = jnp.asarray(hp, jnp.int32)
    capped = jnp.asarray(enduring, bool) | jnp.asarray(focus_band, bool)
    return jnp.where(jnp.asarray(substitute_hit, bool), jnp.asarray(substitute_hp, jnp.int32),
                     jnp.where(capped, jnp.maximum(0, hp - 1), hp))


# ---------------------------------------------------------------------------------------------------- King's Rock

def kings_rock_chance(table, user_item, move, *, serene_grace=False, bide_release=False):
    """[B] int32 chance of the King's Rock flinch secondary appended at ModifyMove: 10 for a listed move used by a
    holder, doubled by the user's Serene Grace, else 0 (no secondary). `user_item` is the item at ModifyMove (once
    per move). Bide's release (`bide_release`) skips ModifyMove (data/mods/gen3/moves.ts:84-95), so it is 0."""
    on = (table.kings_rock[jnp.asarray(user_item, jnp.int32)] & table.kings_rock_move[jnp.asarray(move, jnp.int32)]
          & ~jnp.asarray(bide_release, bool))
    return jnp.where(on, KINGS_ROCK_CHANCE * jnp.where(jnp.asarray(serene_grace, bool), 2, 1), 0).astype(jnp.int32)


class KingsRock(NamedTuple):
    drawn: jax.Array     # [B] bool secondaries() rolled random(100) for the King's Rock secondary on this hit
    flinched: jax.Array  # [B] bool flinch is added to the target


def kings_rock_event(table, user_item, move, roll, *, serene_grace=False, eligible=True, target_alive=True,
                     shield_dust=False, substitute_hit=False, inner_focus=False, focus_punch=False,
                     bide_release=False):
    """KingsRock(drawn, flinched) for one hit.

    `roll` is kings_rock_roll(hit, ...) in [0, 100), separate from the move's own secondary roll (each secondary has
    its own random(100); King's Rock's is pushed last, data/mods/gen3/items.ts:146, so it rolls after them).
    `eligible`: the hit reached secondaries() with its target not `false` (sim/battle-actions.ts:1130-1151, 1399).

    `drawn`: the secondary exists (kings_rock_chance > 0) and the hit is eligible, and Shield Dust did not filter it
    (data/abilities.ts:4229-4233). Against a Substitute the target is null, not false (:1123-1126): the roll is
    consumed and Shield Dust is not consulted. A fainted target, Inner Focus and Focus Punch preparation do not
    stop the roll.
    `flinched`: drawn, roll < chance, and secondary.apply's flinch gates (secondary.py:423-425 `proc`: living
    target, no Shield Dust, no Substitute; :461-462: no Inner Focus, target not in Focus Punch preparation). The
    caller ORs this into the FLINCH bit with the move's own flinch.
    """
    chance = kings_rock_chance(table, user_item, move, serene_grace=serene_grace, bide_release=bide_release)
    substitute_hit = jnp.asarray(substitute_hit, bool)
    shield_dust = jnp.asarray(shield_dust, bool)
    drawn = jnp.asarray(eligible, bool) & (chance > 0) & (substitute_hit | ~shield_dust)
    flinched = (drawn & (jnp.asarray(roll, jnp.int32) < chance) & jnp.asarray(target_alive, bool) & ~shield_dust
                & ~substitute_hit & ~jnp.asarray(inner_focus, bool) & ~jnp.asarray(focus_punch, bool))
    return KingsRock(drawn, flinched)


def kings_rock_flinch(table, user_item, move, roll, *, serene_grace=False, eligible=True, target_alive=True,
                      shield_dust=False, substitute_hit=False, inner_focus=False, focus_punch=False,
                      bide_release=False):
    """[B] bool: kings_rock_event(...).flinched (the original interface); use kings_rock_event for the draw."""
    return kings_rock_event(table, user_item, move, roll, serene_grace=serene_grace, eligible=eligible,
                            target_alive=target_alive, shield_dust=shield_dust, substitute_hit=substitute_hit,
                            inner_focus=inner_focus, focus_punch=focus_punch, bide_release=bide_release).flinched


# ---------------------------------------------------------------------------------------------------- Shell Bell

class ShellBell(NamedTuple):
    hp: jax.Array      # [B] int32 the holder's HP after the heal
    healed: jax.Array  # [B] bool a -heal line ([from] item: Shell Bell) is written


def shell_bell(table, user_item, total_damage, hp, max_hp, *, eligible=True, bide_release=False):
    """The user's Shell Bell after a successful move (data/items.ts:5682-5687).

    `total_damage` is the HP the target lost from this move, summed over its hits, with 0 for every Substitute hit.
    The heal is max(1, total // 8) (heal() turns (0, 1] into 1 and truncates, sim/battle.ts:2301-2302), capped at
    max_hp. Nothing happens at 0 HP or at full HP (:2306-2308). `eligible` is the move-succeeded flag; the HP passed
    is read after recoil (data/mods/gen3/scripts.ts:482-484 before :281-284). Bide's release (`bide_release`) runs
    inside BeforeMove, which then returns false (data/mods/gen3/moves.ts:95-97), so no AfterMoveSecondarySelf runs.
    Pursuit's interception hit uses this too (with the HP the switching target lost).
    """
    total = jnp.asarray(total_damage, jnp.int32)
    hp = jnp.asarray(hp, jnp.int32)
    max_hp = jnp.asarray(max_hp, jnp.int32)
    healed = (jnp.asarray(eligible, bool) & ~jnp.asarray(bide_release, bool)
              & table.shell_bell[jnp.asarray(user_item, jnp.int32)] & (total > 0) & (hp > 0) & (hp < max_hp))
    amount = jnp.maximum(1, total // SHELL_BELL_DIVISOR)
    return ShellBell(jnp.where(healed, jnp.minimum(max_hp, hp + amount), hp), healed)


# ---------------------------------------------------------------------------------------------------- Lansat, Starf (W20)
# Gen 3 batch W20 (I3): the two pinch berries that raise no fixed stat. Their rows are HeldExtraTable.lansat / .starf.
LANSAT = "lansatberry"
STARF = "starfberry"
# Volatile bit 9, Focus Energy. Owner: W18 (F-CRIT), which defines its crit reader, Baton Pass copy and faint clear; when
# gpu_engine.state declares it, import it from there and delete this copy.
FOCUS_ENERGY = 512
# The stages Starf samples among, in the simulator's boost-key order atk, def, spa, spd, spe (data/items.ts:6029-6042).
STARF_STATS = 5
STARF_STAGES = 2
ITEM_PICK_BOUND = 60            # W19's item_pick coordinate: divisible by every candidate count 1..5


class PinchExtra(NamedTuple):
    item: jax.Array           # [B] int32, 0 where eaten
    boosts: jax.Array         # [B,7]
    volatile: jax.Array       # [B] uint32, FOCUS_ENERGY set by a Lansat eat
    eaten: jax.Array          # [B] bool: -enditem|X|<Berry>|[eat]; the wire writes last_item here (W24)
    focus_started: jax.Array  # [B] bool: -start|X|move: Focus Energy (False when it was already set)
    stat: jax.Array           # [B] int32: the stage Starf raises, 0..4; -1 when it raises none
    amount: jax.Array         # [B] int32: the printed increase, 2 or (from +5) 1; 0 when it raises none
    drawn: jax.Array          # [B] bool: Starf's sample consumed item_pick (an eat with at least one candidate)


def consume_pinch_extra(table, item, boosts, volatile, hp, max_hp, item_pick, *, eligible=True):
    """Lansat and Starf at residual order 10/4 (data/mods/gen3/items.ts:153-163, :396-406), hp <= maxhp/4 on a living
    active; the exact odd-max-HP threshold is hp*4 <= max_hp, as items.consume_pinch.

    Lansat: addVolatile('focusenergy') (data/items.ts:3281-3283). Already set, it is eaten with no second start.
    Starf: sample over the stages below +6 in STARF_STATS order (data/items.ts:6029-6042): candidate item_pick % n, +2
    capped at +6. One candidate still draws; none is eaten with no draw and no boost.
    `item_pick` [B] is the holder's side of W19's stream, in [0, ITEM_PICK_BOUND). None means the caller has no such
    stream: Starf is then never eaten, instead of raising a stat no draw selected. Lansat reads no draw either way."""
    item = jnp.asarray(item, jnp.int32)
    boosts = jnp.asarray(boosts)
    volatile = jnp.asarray(volatile, jnp.uint32)
    hp = jnp.asarray(hp, jnp.int32)
    ready = jnp.asarray(eligible, bool) & (hp > 0) & (hp * 4 <= jnp.asarray(max_hp, jnp.int32))
    lansat = ready & table.lansat[item]
    starf = ready & table.starf[item] & (item_pick is not None)
    candidates = boosts[..., :STARF_STATS] < 6
    count = jnp.sum(candidates, axis=-1).astype(jnp.int32)
    drawn = starf & (count > 0)
    pick = jnp.zeros_like(item) if item_pick is None else jnp.asarray(item_pick, jnp.int32)
    rank = pick % jnp.maximum(count, 1)
    chosen = candidates & (jnp.cumsum(candidates, axis=-1) - 1 == rank[..., None])
    stat = jnp.where(drawn, jnp.argmax(chosen, axis=-1), -1).astype(jnp.int32)
    raised = jnp.minimum(6, boosts + STARF_STAGES * (jnp.arange(boosts.shape[-1]) == stat[..., None]))
    after = jnp.where(drawn[..., None], raised, boosts).astype(boosts.dtype)
    eaten = lansat | starf
    return PinchExtra(jnp.where(eaten, 0, item), after,
                      jnp.where(lansat, volatile | jnp.uint32(FOCUS_ENERGY), volatile), eaten,
                      lansat & ((volatile & jnp.uint32(FOCUS_ENERGY)) == 0), stat,
                      jnp.sum(after - boosts, axis=-1).astype(jnp.int32), drawn)
