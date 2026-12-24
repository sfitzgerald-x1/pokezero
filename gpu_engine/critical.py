"""Gen 3 critical chances: the full ModifyCritRatio (Gen 3 batch W18, F-CRIT) on the existing per-hit coordinates.

Ratio = 1 + high-crit move + Scope Lens (+1) + Focus Energy (+2) + Stick on Farfetch'd (+2) + Lucky Punch on Chansey (+2),
clamped to 5 (sim/battle-actions.ts:1682-1685, gen <= 5; data/items.ts:5580-5591; data/mods/gen4/items.ts:279-286,
431-438; data/moves.ts:5998-6000). Item and species are the attacker's CURRENT ones: species is the transformed species
while transformed (sim/pokemon.ts:1310-1312, 1412). Ratios 1, 2, 3 and 5 keep their existing per-hit 16-way
coordinates; ratio 4 (1/3) reads the appended crit_third stream (WIRE-RULINGS W18, G8 binding text): crit_third[actor,
hit-1] == 0, exact. There is no 5/16 approximation anywhere in this module.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


HIGH_CRIT = frozenset({"aeroblast", "aircutter", "blazekick", "crabhammer",
    "crosschop", "karatechop", "leafblade", "poisontail", "razorleaf", "razorwind",
    "skyattack", "slash"})
# sim/battle-actions.ts getDamage (f76228a1): gen <= 5 clamps the ratio to 0..5 and crits with randomChance(1,
# critMult[ratio]), critMult = [0, 16, 8, 4, 3, 2]. On the [0,16) draw that is roll < 16/critMult: ratio 1 -> 1,
# 2 -> 2, 3 -> 4, 5 -> 8. Gen 3 batch W18: ratio 4 (1/3) has no [0,16) threshold and is NOT read from this tuple: it is
# crit_third == 0 (is_critical below). Index 4 is retained only so the tuple's historical value is unchanged; no code
# path reads it (W18 condition 3).
CRIT_THRESHOLD = (0, 1, 2, 4, 5, 8)
RATIO_FOUR = 4

# Gen 3 batch W18 (G8 binding text; WIRE-RULINGS W18 "Draws"): ChanceInputs.crit_third [B,2,6] int32, bound 3, salt
# 3605551, the actor's row by hit index (column hit-1, hits 1..6). Its own fold_in from the step's split key, so no
# existing field and no key advance reads it. Distinct from 271828, 1618033, 1414213, 314159, 982451653+n, 1732050,
# 2236067, 2449489, 2828427 (random_power), 3872983 (residual_ties) and 2645751 (multihit).
CRIT_THIRD_SALT = 3605551
CRIT_THIRD_BOUND = 3
CRIT_THIRD_HITS = 6


def crit_third_chance(keys):
    """ChanceInputs.crit_third [B,2,6] in {0,1,2} from the step's split keys (split(state.keys,2)[:,1])."""
    return jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, CRIT_THIRD_SALT),
        (2, CRIT_THIRD_HITS), 0, CRIT_THIRD_BOUND))(keys)


class CriticalTable(NamedTuple):
    high: jax.Array
    armor: jax.Array
    # Stick (appended): data/mods/gen4/items.ts stick (Gen 3 inherits it): onModifyCritRatio +2 when
    # user.species.id === 'farfetchd'.
    stick: jax.Array       # [I]
    farfetchd: jax.Array   # [S]
    # Gen 3 batch W18 (appended, every earlier position unchanged): Scope Lens +1 (data/items.ts:5580-5591); Lucky Punch +2
    # when user.species.name === 'Chansey' (data/mods/gen4/items.ts:279-286).
    scope_lens: jax.Array | None = None    # [I]
    lucky_punch: jax.Array | None = None   # [I]
    chansey: jax.Array | None = None       # [S]
    # The focusenergy move row (data/moves.ts:5977-6006): self target, accuracy true, volatileStatus focusenergy.
    focus_energy: jax.Array | None = None  # [M]


def from_metadata(metadata):
    vocab = metadata["vocabulary"]
    items = vocab.get("items", ["_none"])
    species = vocab.get("species", ["_none"])
    return CriticalTable(jnp.asarray([name in HIGH_CRIT for name in vocab["moves"]]),
        jnp.asarray([name in {"battlearmor", "shellarmor"} for name in vocab["abilities"]]),
        jnp.asarray([name == "stick" for name in items]),
        jnp.asarray([name == "farfetchd" for name in species]),
        scope_lens=jnp.asarray([name == "scopelens" for name in items]),
        lucky_punch=jnp.asarray([name == "luckypunch" for name in items]),
        chansey=jnp.asarray([name == "chansey" for name in species]),
        focus_energy=jnp.asarray([name == "focusenergy" for name in vocab["moves"]]))


def _column(table, name, like):
    value = getattr(table, name)
    if value is None:
        raise ValueError(f"CriticalTable.{name} missing: build the table with critical.from_metadata")
    return value


def ratio(table, move, *, item=None, species=None, focus_energy=None):
    """The Gen 3 ModifyCritRatio result, clamped to 5. `item` and `species` are the attacker's current item and current
    species (the transformed species while transformed); `focus_energy` [B] bool is its FOCUS_ENERGY volatile bit.

    The holder-free form (all three None) is only the table's own move/ability unit and can only produce ratios 1 or 2;
    every engine crit site passes the holder (W18 condition 2: the former None = no-Stick shortcut is gone from them)."""
    if (item is None) != (species is None):
        raise TypeError("critical.ratio: item and species are passed together")
    value = 1 + table.high[move].astype(jnp.int32)
    if focus_energy is not None:
        value = value + 2 * jnp.asarray(focus_energy).astype(jnp.int32)
    if item is not None:
        value = value + 2 * (table.stick[item] & table.farfetchd[species]).astype(jnp.int32)
        if table.scope_lens is not None:
            value = value + table.scope_lens[item].astype(jnp.int32)
            value = value + 2 * (_column(table, "lucky_punch", item)[item]
                & _column(table, "chansey", species)[species]).astype(jnp.int32)
    return jnp.minimum(value, 5)


def chance_event(table, move, roll, *, item=None, species=None, focus_energy=None, third=None):
    """[B] bool: the crit chance event before the armor veto (W18 condition 3):
    ratio == 4 ? third == 0 : roll < CRIT_THRESHOLD[ratio].

    A holder-aware call (item / focus_energy given) must pass `third`, the actor's crit_third column for this hit; it is
    a TypeError otherwise, so no caller can fall back to an approximation at ratio 4."""
    holder = item is not None or focus_energy is not None
    if holder and third is None:
        raise TypeError("critical: a holder-aware crit needs third= (crit_third[actor, hit-1]) for ratio 4")
    value = ratio(table, move, item=item, species=species, focus_energy=focus_energy)
    sixteen = jnp.asarray(roll) < jnp.asarray(CRIT_THRESHOLD, jnp.int32)[value]
    if third is None:
        # Holder-free: the ratio is 1 or 2 (no +2 term can apply), so index 4 is unreachable.
        return sixteen
    return jnp.where(value == RATIO_FOUR, jnp.asarray(third) == 0, sixteen)


def is_critical(table, move, target_ability, roll, *, item=None, species=None, focus_energy=None, third=None):
    """Ratio 1 is 1/16, 2 is 1/8, 3 is 1/4, 4 is 1/3 (crit_third == 0), 5 is 1/2. The armor veto (Battle Armor, Shell
    Armor; sim/battle-actions.ts:1703-1705) follows the chance event: the coordinate is consumed either way."""
    event = chance_event(table, move, roll, item=item, species=species, focus_energy=focus_energy, third=third)
    return event & ~table.armor[target_ability]


def current_species(species, transformed, transform_species):
    """[B] the attacker's current species for Lucky Punch / Stick: the transformed species while transformed
    (transformInto -> setSpecies(donor), sim/pokemon.ts:1310-1312), its own species otherwise."""
    return jnp.where(jnp.asarray(transformed), transform_species, species)


def attacker(state, side):
    """The ONE reader of the attacker's crit operands (W18 condition 2): dict(item=, species=, focus_energy=) of `side`'s
    active in `state` (current item; current species, the transformed one while transformed; the FOCUS_ENERGY bit).
    hit 1, hit 2, the W05 hit loop's hits 2-5 and the Pursuit interception all pass exactly this to is_critical."""
    from .state import FOCUS_ENERGY
    rows = jnp.arange(state.hp.shape[0])
    active = state.active[rows, side]
    return dict(item=state.item[rows, side, active],
        species=current_species(state.species[rows, side, active], state.transformed[rows, side],
            state.transform_species[rows, side]),
        focus_energy=(state.volatile[rows, side, active] & jnp.uint32(FOCUS_ENERGY)) != 0)
