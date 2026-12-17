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
  return target.hp - 1`. The Damage event (sim/battle.ts:2155) does not run for Substitute damage (the gen4
  Substitute takes it in onTryPrimaryHit, data/mods/gen4/moves.ts:1309-1340). Endure's onDamage (priority -10,
  data/moves.ts:4833-4838; data/mods/gen4/moves.ts:430-440) runs first and lowers the damage to hp - 1, so Focus
  Band then sees damage < hp and does not activate. A Future Sight / Doom Desire hit is Move damage
  (trySpreadMoveHit with a Move, data/conditions.ts:417-419), and Endure skips it (gen4 `!flags.futuremove`).
- King's Rock: data/items.ts:3223-3245 (onModifyMovePriority -1) with data/mods/gen3/items.ts:138-152. The Gen 3
  onModifyMove pushes `{chance: 10, volatileStatus: 'flinch'}` onto move.secondaries when move.id is in the Gen 3
  list (:142). Unlike the base handler it does NOT skip a move that already has a flinch secondary, so Twister,
  Rolling Kick, Sky Attack and Snore roll two independent flinch secondaries. Serene Grace's onModifyMove
  (data/abilities.ts:4128-4138 priority -2; data/mods/gen4/abilities.ts:406-416 keeps it) runs after King's Rock
  (-1) and doubles it to 20. Each secondary rolls its own random(100) < chance (sim/battle-actions.ts:1396-1411).
  Shield Dust removes it (data/abilities.ts:4229-4233). The list names 'hiddenpower'. Every typed Hidden Power has
  that id in battle (sim/dex-moves.ts:479 placeholderFor; sim/pokemon.ts:378-380).
- Shell Bell: data/items.ts:5676-5690 onAfterMoveSecondarySelf: `if (move.totalDamage && !pokemon.forceSwitchFlag)
  this.heal(move.totalDamage / 8, pokemon)`. AfterMoveSecondarySelf runs only when the move succeeded
  (data/mods/gen3/scripts.ts:276-284), after recoil (:482-484). totalDamage is the HP the target lost, summed over
  hits (:412-479; sim/battle.ts:2171 and sim/pokemon.ts:1618-1628 return the HP actually lost). A Substitute hit
  adds nothing: moveHit returns undefined for it (sim/battle-actions.ts:1123-1126, :1435-1436). heal() makes an
  amount in (0, 1] equal to 1 and truncates (sim/battle.ts:2301-2302). It fails at 0 HP or full HP (:2306-2308).
  forceSwitchFlag is set only on a drag target (sim/battle-actions.ts:1420) or by Red Card (data/items.ts:5186,
  Gen 5), so the user never has it in Gen 3 (INFERRED).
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
NO_QUICK_CLAW_ROLL = -1         # proposed quick_claw_draw default: quickClawRoll starts false (sim/battle.ts:273)
HELD_EXTRA_SALT = 4242640
MAX_ROLL_HIT = 6                # hits 1..6 (Beat Up reaches 6, g01 3.3)
KINGS_ROCK_COLUMNS = tuple(range(0, 6))       # hit h -> column h - 1, bound 100 (secondary random(100))
FOCUS_BAND_COLUMNS = tuple(range(6, 12))      # hit h taken by the target -> column 5 + h, bound 10
FOCUS_BAND_DELAYED_COLUMN = 12                # Future Sight / Doom Desire landing on this side, bound 10
HELD_EXTRA_BOUNDS = (100,) * 6 + (10,) * 6 + (10,)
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
        jnp.asarray([_kings_rock_name(move) for move in moves], bool))


# ---------------------------------------------------------------------------------------------------- chance streams

def quick_claw_chance(keys):
    """ChanceInputs.quick_claw [B] in [0, 5) from the step's split keys (split(state.keys, 2)[:, 1]), by its own
    fold_in salt (the transition.effect_chance pattern: no existing field and no key advance reads it)."""
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, QUICK_CLAW_SALT), (), 0,
                                                   QUICK_CLAW_BOUND))(keys)


def held_extra_chance(keys):
    """ChanceInputs.held_extra [B,2,13] from the step's split keys, by its own fold_in salt. Row s belongs to side s's
    action: columns 0-5 are King's Rock rolls for hits 1-6 of s's move (bound 100), columns 6-11 are Focus Band
    rolls for hits 1-6 taken by s's target (bound 10). Column 12 is Focus Band for a delayed attack that lands on
    side s at the residual (bound 10)."""
    bounds = jnp.asarray(HELD_EXTRA_BOUNDS, jnp.int32)
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, HELD_EXTRA_SALT), (2, 13), 0,
                                                   bounds))(keys)


def _check_hit(hit):
    if not isinstance(hit, int) or not 1 <= hit <= MAX_ROLL_HIT:
        raise ValueError(f"hit must be a Python int in [1, {MAX_ROLL_HIT}], got {hit!r}")


def kings_rock_roll(hit, held_extra):
    """[B] King's Rock roll in [0, 100) for hit `hit` (1-based) of the acting side's move: held_extra[:, hit - 1]
    (the actor's row [B,13])."""
    _check_hit(hit)
    return held_extra[:, KINGS_ROCK_COLUMNS[hit - 1]]


def focus_band_roll(hit, held_extra):
    """[B] Focus Band roll in [0, 10) for hit `hit` of the acting side's move, taken by its target:
    held_extra[:, 5 + hit] (the ACTOR's row [B,13])."""
    _check_hit(hit)
    return held_extra[:, FOCUS_BAND_COLUMNS[hit - 1]]


def focus_band_delayed_roll(held_extra):
    """[B] Focus Band roll in [0, 10) for a delayed attack landing on the side whose row [B,13] is given."""
    return held_extra[:, FOCUS_BAND_DELAYED_COLUMN]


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
    `always_hit` (accuracy true, Lock-On, Minimize's Accuracy event) and the OHKO rule (ohko.accuracy) stay the
    caller's, as for mechanics.accuracy_hit."""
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

def focus_band_activates(table, target_item, hp, damage, roll, *, enduring=False, substitute_hit=False,
                         eligible=True):
    """[B] bool: the target's Focus Band leaves it at 1 HP (data/items.ts:2271-2277).

    `damage` is the hit's computed damage before the HP cap, as the Damage event receives it (the step's `damage`
    at transition.py:1597). `roll` is focus_band_roll(...) in [0, 10); it activates at 0. False when the hit is on
    a Substitute (no Damage event on the Pokemon) or when Endure capped it first (priority -10 before -40, so
    Focus Band sees hp - 1 < hp). The caller then caps the HP loss at hp - 1, the same cap as Endure (capacity at
    transition.py:1596). Only Move damage: the caller must not use this for the confusion self-hit, recoil,
    residuals or any other non-Move damage (effect.effectType === 'Move', data/items.ts:2273).
    """
    hp = jnp.asarray(hp, jnp.int32)
    return (jnp.asarray(eligible, bool) & table.focus_band[jnp.asarray(target_item, jnp.int32)]
            & (jnp.asarray(roll, jnp.int32) == 0) & (hp > 0) & (jnp.asarray(damage, jnp.int32) >= hp)
            & ~jnp.asarray(enduring, bool) & ~jnp.asarray(substitute_hit, bool))


def capacity(hp, *, substitute_hp=0, substitute_hit=False, enduring=False, focus_band=False):
    """[B] int32 most HP one hit can remove: the Substitute's HP on a Substitute hit, else hp - 1 under Endure or an
    activated Focus Band, else hp. This is transition.py:1596 with `enduring | focus_band` in place of `enduring`."""
    hp = jnp.asarray(hp, jnp.int32)
    capped = jnp.asarray(enduring, bool) | jnp.asarray(focus_band, bool)
    return jnp.where(jnp.asarray(substitute_hit, bool), jnp.asarray(substitute_hp, jnp.int32),
                     jnp.where(capped, jnp.maximum(0, hp - 1), hp))


# ---------------------------------------------------------------------------------------------------- King's Rock

def kings_rock_chance(table, user_item, move, *, serene_grace=False):
    """[B] int32 chance of the King's Rock flinch secondary: 10 for a listed move used by a holder, doubled by the
    user's Serene Grace, else 0 (no secondary)."""
    on = table.kings_rock[jnp.asarray(user_item, jnp.int32)] & table.kings_rock_move[jnp.asarray(move, jnp.int32)]
    return jnp.where(on, KINGS_ROCK_CHANCE * jnp.where(jnp.asarray(serene_grace, bool), 2, 1), 0).astype(jnp.int32)


def kings_rock_flinch(table, user_item, move, roll, *, serene_grace=False, eligible=True, target_alive=True,
                      shield_dust=False, substitute_hit=False, inner_focus=False, focus_punch=False):
    """[B] bool: the King's Rock flinch secondary adds flinch to the target for this hit.

    `roll` is kings_rock_roll(hit, ...) in [0, 100), separate from the move's own secondary roll (each secondary has
    its own random(100)). The gates are secondary.apply's for a flinch secondary (secondary.py:423-425 `proc`:
    eligible hit, living target, no Shield Dust, no Substitute; :461-462: no Inner Focus, target not in Focus Punch
    preparation), passed in by the caller. The caller ORs this into the FLINCH bit with the move's own flinch.
    """
    chance = kings_rock_chance(table, user_item, move, serene_grace=serene_grace)
    return (jnp.asarray(eligible, bool) & (jnp.asarray(roll, jnp.int32) < chance) & jnp.asarray(target_alive, bool)
            & ~jnp.asarray(shield_dust, bool) & ~jnp.asarray(substitute_hit, bool) & ~jnp.asarray(inner_focus, bool)
            & ~jnp.asarray(focus_punch, bool))


# ---------------------------------------------------------------------------------------------------- Shell Bell

class ShellBell(NamedTuple):
    hp: jax.Array      # [B] int32 the holder's HP after the heal
    healed: jax.Array  # [B] bool a -heal line ([from] item: Shell Bell) is written


def shell_bell(table, user_item, total_damage, hp, max_hp, *, eligible=True):
    """The user's Shell Bell after a successful move (data/items.ts:5682-5687).

    `total_damage` is the HP the target lost from this move, summed over its hits, with 0 for every Substitute hit.
    The heal is max(1, total // 8) (heal() turns (0, 1] into 1 and truncates, sim/battle.ts:2301-2302), capped at
    max_hp. Nothing happens at 0 HP or at full HP (:2306-2308). `eligible` is the move-succeeded flag; the HP passed
    is read after recoil (data/mods/gen3/scripts.ts:482-484 before :281-284).
    """
    total = jnp.asarray(total_damage, jnp.int32)
    hp = jnp.asarray(hp, jnp.int32)
    max_hp = jnp.asarray(max_hp, jnp.int32)
    healed = (jnp.asarray(eligible, bool) & table.shell_bell[jnp.asarray(user_item, jnp.int32)] & (total > 0)
              & (hp > 0) & (hp < max_hp))
    amount = jnp.maximum(1, total // SHELL_BELL_DIVISOR)
    return ShellBell(jnp.where(healed, jnp.minimum(max_hp, hp + amount), hp), healed)
