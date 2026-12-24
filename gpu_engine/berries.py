"""Gen 3 status-cure berries and Leppa Berry (Gen 3 batch I1-mod).

Members: Cheri, Chesto, Pecha, Rawst, Aspear (one major status each), Persim (confusion) and Leppa (PP).

A table builder and pure lane functions. The step calls them through transition._w09_update (Gen 3 batch W09,
PROVISIONAL), whose table is MoveTable.berries (built by transition.tables_from_metadata when the item vocabulary names
a member); gpu_engine/ported/rage_leppa.json and gpu_engine/ported/i1.json admit the six status/confusion berries and
Leppa Berry (with pool-level conditionals for Recycle, Sketch, Mimic and Transform; W26 retires W09:leppaberry).

Simulator (Showdown 24c80eef). No gen3 or gen4 mod entry names any member; data/mods/gen5/items.ts only changes each
member's naturalGift (Cheri :55-61, Chesto :62-68, Pecha :337-343, Rawst :394-400, Aspear :16-22, Persim :344-350,
Leppa :242-248), which Gen 3 never reads (Natural Gift is Gen 4). So every handler is the base data/items.ts one:
- Cheri data/items.ts:848-868: onUpdate status === 'par' -> eatItem; onEat cureStatus.
- Chesto data/items.ts:889-909: the same for 'slp'.
- Pecha data/items.ts:4523-4543: the same for 'psn' or 'tox'.
- Rawst data/items.ts:5094-5114: the same for 'brn'.
- Aspear data/items.ts:292-312: the same for 'frz'.
- Persim data/items.ts:4544-4562: onUpdate volatiles['confusion'] -> eatItem; onEat removeVolatile('confusion').
- Leppa data/items.ts:3372-3396: onUpdate (hp > 0) some moveSlot has pp === 0 -> eatItem; onEat restores
  min(pp + 10, maxpp) to the first slot with pp === 0, else the first with pp < maxpp (Ripen's 20 is Gen 8).

Unlike Lum (data/items.ts:3557-3580), none of the members has onAfterSetStatus: each eats only at an Update event
(battle.eachEvent('Update'): data/mods/gen3/scripts.ts:472 after each multi-hit hit, :492 after the hit loop;
sim/battle.ts:2989 after each non-switch action for gen < 5; sim/battle-actions.ts:67, :1030, :1066). The wired sites
(transition._w09_update callers): the runSwitch Update of initialize; the beforeTurn Update; the Pursuit intercept's
post-hit Update; the ordinary switch's and the switch phase's runSwitch Updates; the per-hit Update of a multi-hit move
(scripts.ts:472, through W05's _w05_update); the post-hit Update after recoil (scripts.ts:492); a dragging move's closing
Update; each move action's closing Update; the delayed-impact Update (battle-actions.ts:1030; W08); the residual
action's closing Update. Never the in-move AfterSetStatus Lum site (the pre-recoil _lum_update).

Eating (sim/pokemon.ts:1791-1832 eatItem): refused when the holder has 0 HP or is not active; then lastItem = item,
item = ''. cureStatus (sim/pokemon.ts:1697-1705): refused at 0 HP or no status; a sleep cure also removes Nightmare;
then setStatus('') (a fresh statusState: the toxic and sleep counters are gone). removeVolatile (sim/pokemon.ts:2058-2069)
is refused at 0 HP.

Max PP (Leppa). The engine state has no maxpp leaf; this module derives it from the move ids, exactly:
- untransformed slot: calculatePP(move, ppUps) (sim/battle.ts:2407-2412) with ppUps = 3, or 0 for a noPPBoosts move
  (sim/pokemon.ts:382-388): move.pp * 8 / 5, or move.pp. Among Gen 3 moves only Sketch (data/moves.ts:16564) and
  Struggle (data/moves.ts:18225) carry noPPBoosts.
- transformed slot i (sim/pokemon.ts:1330-1346, gen < 5): maxpp = calculatePP(copied move, this.ppUps[i] || 0), where
  ppUps is the TRANSFORMED mon's own constructor array: 3 when its own original slot i holds a move that is not
  noPPBoosts, 0 when that move is noPPBoosts or the slot is empty. (A copied pp is min(5, move.pp), so a Leppa on a
  transformed slot can restore past 5.)
Every Gen 3 move's base PP is a multiple of 5 except Sketch and Struggle (both noPPBoosts), so the value is an integer
in every reachable case; the builder refuses a base PP that would make it fractional. The builder also REFUSES (raises
ValueError) a populated move id with no metadata row, a row whose id is not the vocabulary name at that index
(misordered), or a row without a positive integer pp: it never assigns a zero maximum PP to a real move.

Item vocabulary (the FROZEN engine mapping): 0 = no item; 1 = the shared no-effect item, a real held item; Mail has its
own id; each of the effect items has its own id. The item columns are keyed by NAME, so id 1 and Mail get no berry
action (cure_mask 0, confusion False, leppa False): they are never eaten here.

WIRE CONTRACTS (reviewer verdict, I1 items 1 and 2; honoured in transition.py: 1 and 3 by W09, 2 by W09 on W05's hit loop):
1. Update AFTER recoil. Gen 3's ordinary post-hit Update (data/mods/gen3/scripts.ts:492) follows recoil
   (applyRecoilDamage, :482-484), so these berries are offered after the recoil damage, not at the existing pre-recoil _lum_update site:
   a recoil KO leaves an Update-only berry uneaten. Lum's immediate AfterSetStatus path stays separate and unchanged.
2. Per-hit Update: after EACH hit of a multi-hit move (scripts.ts:472), not only after the loop.
3. Post-residual Update: after the residual action (sim/battle.ts:2868-2875), when no replacement (switch) request
   intervenes (:2981-2986), Gen < 5 runs eachEvent('Update') (:2988-2990); the wire must run one more Update for the actives, so a Chesto holder put to sleep by Yawn at the residual is cured
   on THAT turn, before the next request, not at the next turn's action.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import mechanics as m


# Each status berry and the major statuses its onUpdate/onEat test (engine codes NONE,PAR,BRN,PSN,TOX,SLP,FRZ = 0..6).
STATUS_CURES = {
    "cheriberry": (m.PAR,),          # data/items.ts:856-865, status === 'par'
    "chestoberry": (m.SLP,),         # data/items.ts:897-906, status === 'slp'
    "pechaberry": (m.PSN, m.TOX),    # data/items.ts:4531-4540, status === 'psn' || status === 'tox'
    "rawstberry": (m.BRN,),          # data/items.ts:5102-5111, status === 'brn'
    "aspearberry": (m.FRZ,),         # data/items.ts:300-309, status === 'frz'
}
# data/items.ts:4552-4559: onUpdate volatiles['confusion'] -> eatItem; onEat removeVolatile('confusion').
CONFUSION_CURES = ("persimberry",)
# data/items.ts:3380-3393.
LEPPA = ("leppaberry",)
LEPPA_PP = 10                        # data/items.ts:3390, addedPP = 10 without Ripen (a Gen 8 ability)
# sim/pokemon.ts:382: ppUps = 3 unless noPPBoosts (or Trump Card, Gen 4); sim/battle.ts:2409 pp * (5 + ppUps) / 5.
PP_UPS = 3
NO_PP_BOOSTS = frozenset({"sketch", "struggle"})  # data/moves.ts:16564, :18225 (the Gen 3 moves with noPPBoosts)
# docs/gen3/g07_volatile_bits.md 1.1 bit 18 (Nightmare, owner M09b): cureStatus of 'slp' removes it
# (sim/pokemon.ts:1700-1702). No step writes the bit before the M09b wire; clearing it is then a no-op.
NIGHTMARE = 262144


class BerryTable(NamedTuple):
    cure_mask: jax.Array     # [I] int32, bit (1 << status) set for each major status the item cures (STATUS_CURES)
    confusion: jax.Array     # [I] bool, Persim
    leppa: jax.Array         # [I] bool, Leppa
    base_pp: jax.Array       # [M] int32, move.pp (0 for the empty id)
    no_pp_boosts: jax.Array  # [M] bool, NO_PP_BOOSTS
    max_pp: jax.Array        # [M] int32, an untransformed slot's maxpp: calculatePP(move, 3 or 0); 0 for the empty id


class StatusBerryResult(NamedTuple):
    item: jax.Array        # item after the Update (0 where eaten)
    status: jax.Array      # NONE where the berry cured it
    counter: jax.Array     # status_counter, 0 where cured (setStatus('') starts a fresh statusState)
    confusion: jax.Array   # confusion_counter, 0 where Persim removed confusion
    volatile: jax.Array    # NIGHTMARE cleared where Chesto cured sleep
    # bool: -enditem|X|<berry>|[eat], then -curestatus|X|<status>|[msg] (status berries) or -end|X|confusion (Persim);
    # every eat cures. The wire writes last_item here (docs/gen3/g09_item_state.md 4.4).
    eaten: jax.Array


class LeppaResult(NamedTuple):
    item: jax.Array        # item after the Update (0 where eaten)
    pp: jax.Array          # [..., 4] PP after the restore
    eaten: jax.Array       # bool: -enditem|X|Leppa Berry|[eat]; the wire writes last_item here
    slot: jax.Array        # int32: the restored slot 0..3 (-activate|X|item: Leppa Berry|<move>|[consumed]); -1 none


def from_metadata(metadata):
    """Item columns by the item vocabulary; PP columns by the move vocabulary and metadata["moves"][i]["pp"].

    Every populated move id (index > 0, name not "_none") must have a metadata row whose "id" equals its vocabulary
    name and whose "pp" is a positive integer; otherwise this raises ValueError. A zero max PP is never fabricated: it
    would let Leppa eat (a slot at pp 0 exists) and restore min(0 + 10, 0) = nothing. Only the empty id (index 0 /
    "_none") may have no row; its PP columns are 0 (no move slot holds it, consume_leppa ignores id 0)."""
    vocab = metadata["vocabulary"]
    items = vocab["items"]
    mask = [sum(1 << s for s in STATUS_CURES.get(name, ())) for name in items]
    names = vocab.get("moves", ["_none"])
    rows = metadata.get("moves")
    if rows is None:
        if any(not (i == 0 or name == "_none") for i, name in enumerate(names)):
            raise ValueError("move metadata missing: populated moves need PP rows")
        rows = [None] * len(names)
    if len(rows) != len(names):
        raise ValueError("move metadata/vocabulary mismatch")
    base, boosts, maximum = [], [], []
    for i, (name, row) in enumerate(zip(names, rows)):
        empty = i == 0 or name == "_none"
        if empty:
            pp = 0
        else:
            if row is None:
                raise ValueError(f"move metadata missing for populated move {name} (id {i})")
            if row.get("id") != name:
                raise ValueError(f"move table is not vocabulary ordered at id {i}: row {row.get('id')!r}, "
                                 f"vocabulary {name!r}")
            raw = row.get("pp")
            if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
                raise ValueError(f"move metadata for {name} (id {i}) has no valid pp: {raw!r}")
            pp = raw
        if not empty and name not in NO_PP_BOOSTS and pp % 5:
            raise ValueError(f"fractional Gen 3 maxpp for {name}: pp {pp}")
        base.append(pp)
        boosts.append(name in NO_PP_BOOSTS)
        maximum.append(pp if name in NO_PP_BOOSTS else pp * (5 + PP_UPS) // 5)
    return BerryTable(jnp.asarray(mask, jnp.int32), jnp.asarray([n in CONFUSION_CURES for n in items]),
                      jnp.asarray([n in LEPPA for n in items]), jnp.asarray(base, jnp.int32),
                      jnp.asarray(boosts), jnp.asarray(maximum, jnp.int32))


def slot_max_pp(table, moves, transformed=None, own_moves=None, *, pp_ups=None):
    """Each slot's Showdown maxpp ([..., 4] int32) for the active's current `moves` ([..., 4]).

    pp_ups ([..., 4], keyword; Gen 3 batch W26, P6): the immutable constructor PP Ups of each slot (BattleState.pp_ups,
    written once at team build by copy_moves.constructor_pp_ups). When given it is the ONLY PP-Up source:
    calculatePP(current move, pp_ups[slot]) for every slot kind (ordinary, sketched, mimicked, transformed), and
    `transformed` / `own_moves` are ignored. WIRE-RULINGS M13.R3 / R8 and the W09 row: the inference below (from the
    current or saved move ids) is NOT a valid substitute once Sketch or Transform can rewrite a slot; the Leppa wire
    (W09) must pass pp_ups. No engine call site exists yet (only tests call this function).

    Legacy path (pp_ups None), kept bit-for-bit for its existing callers: transformed ([...] bool) / own_moves ([..., 4],
    the saved original moves, state.transform_moves of the side): a transformed slot i takes calculatePP(copied move,
    ppUps[i] || 0), ppUps[i] = 3 when own_moves[i] is a move that is not noPPBoosts, else 0 (sim/pokemon.ts:1341, :382).
    The empty id gives 0."""
    moves = jnp.asarray(moves, jnp.int32)
    if pp_ups is not None:
        ups = jnp.asarray(pp_ups, jnp.int32)
        return jnp.where(table.no_pp_boosts[moves], table.base_pp[moves], table.base_pp[moves] * (5 + ups) // 5)
    plain = table.max_pp[moves]
    if transformed is None:
        return plain
    own = jnp.asarray(own_moves, jnp.int32)
    ups = jnp.where((own != 0) & ~table.no_pp_boosts[own], PP_UPS, 0)
    copied = jnp.where(table.no_pp_boosts[moves], table.base_pp[moves], table.base_pp[moves] * (5 + ups) // 5)
    return jnp.where(jnp.asarray(transformed, bool)[..., None], copied, plain)


def consume_status_berry(table, item, status, counter, confusion, volatile, hp, *, eligible=True):
    """One Update for the status berries and Persim on active holders ([...] lanes, one item each).

    eligible: the holder is the side's active and this Update site runs for it (the caller's _lum_update gating).
    A berry eats when the holder has HP and its condition holds, and its onEat then cures (the cure's own 0-HP and
    no-status refusals cannot fire: eatItem already required HP, and the condition required the status)."""
    item, status = jnp.asarray(item, jnp.int32), jnp.asarray(status, jnp.int32)
    confusion = jnp.asarray(confusion, jnp.int32)
    live = jnp.asarray(eligible) & (jnp.asarray(hp) > 0)
    cures_status = ((table.cure_mask[item] >> status) & 1).astype(bool) & (status != m.NONE)
    cures_confusion = table.confusion[item] & (confusion > 0)
    eat_status, eat_confusion = live & cures_status, live & cures_confusion
    eaten = eat_status | eat_confusion
    volatile = jnp.asarray(volatile, jnp.uint32)
    nightmare = eat_status & (status == m.SLP)
    return StatusBerryResult(jnp.where(eaten, 0, item), jnp.where(eat_status, m.NONE, status),
                             jnp.where(eat_status, 0, jnp.asarray(counter, jnp.int32)),
                             jnp.where(eat_confusion, 0, confusion),
                             jnp.where(nightmare, volatile & ~jnp.uint32(NIGHTMARE), volatile), eaten)


def consume_leppa(table, item, moves, pp, max_pp, hp, *, eligible=True):
    """One Update for Leppa on active holders. moves/pp/max_pp are the active's [..., 4] slots (max_pp from
    slot_max_pp); a slot exists where its move id is nonzero (the pool pads empty slots with id 0 and pp 0, which
    Showdown's moveSlots do not contain)."""
    item = jnp.asarray(item, jnp.int32)
    moves, pp, max_pp = (jnp.asarray(x, jnp.int32) for x in (moves, pp, max_pp))
    exists = moves != 0
    empty = exists & (pp == 0)
    eaten = jnp.asarray(eligible) & (jnp.asarray(hp) > 0) & table.leppa[item] & jnp.any(empty, axis=-1)
    below = exists & (pp < max_pp)
    first = lambda mask: jnp.where(jnp.any(mask, axis=-1), jnp.argmax(mask, axis=-1), -1)
    slot = jnp.where(jnp.any(empty, axis=-1), first(empty), first(below))
    slot = jnp.where(eaten, slot, -1).astype(jnp.int32)
    hit = jnp.arange(4) == slot[..., None]
    restored = jnp.where(hit, jnp.minimum(pp + LEPPA_PP, max_pp), pp)
    return LeppaResult(jnp.where(eaten, 0, item), restored, eaten, slot)


# ------------------------------------------------------------------------------------------------------------------------
# Gen 3 batch W19 (I2): Oran, Sitrus and the five flavour berries. Binding rules: docs/gen3/WIRE-RULINGS.md "W19: I2"
# (eighth pass); design docs/gen3/g13_nature_quick_claw.md sections 1.1, 2, 3.1.
#
# Simulator (Showdown 24c80eef), READ for this batch: data/mods/gen3/items.ts aguavberry :2-12, oranberry :269-279,
# sitrusberry :358-371 (onEat this.heal(30)). Each removes onUpdate and eats at onResidualOrder 10, onResidualSubOrder 4
# when `pokemon.hp <= pokemon.maxhp / 2`. Figy :91-101, Iapapa :127-137, Mago :214-224, Wiki :417-427 as WIRE-RULINGS cites
# them (not re-read here). Heal amounts and the minus-stat mappings are the module reviewer's confirmed values (WR W19
# "Required behaviour at the pin"): Oran 10, Sitrus 30, flavour max(1, floor(maxhp/8)); Figy atk, Wiki spa, Mago spe,
# Aguav spd, Iapapa def. Natures: data/natures.ts:1-117 (READ): the `minus` stat of each nature, neutral natures none.
#
# These eat ONLY at the residual 10/4 item event (the engine's existing "heal" pair, shared with Leftovers and the pinch
# berries; residual_order.py:30-40), never at an Update site. One held item per holder, so at most one of Leftovers, a
# pinch berry and an I2 berry acts for a holder at that event.
# ------------------------------------------------------------------------------------------------------------------------

I2_IDS = ("oranberry", "sitrusberry", "figyberry", "wikiberry", "magoberry", "aguavberry", "iapapaberry")
I2_FIXED_HEAL = {"oranberry": 10, "sitrusberry": 30}
# The flavour berries' minus stat (confusion when the holder's nature lowers it).
FLAVOUR_MINUS = {"figyberry": "atk", "wikiberry": "spa", "magoberry": "spe", "aguavberry": "spd", "iapapaberry": "def"}
# Stat codes for the minus-stat columns; 0 means "no minus stat" (neutral nature / not a flavour berry).
MINUS_STAT_CODE = {"atk": 1, "def": 2, "spa": 3, "spd": 4, "spe": 5}
# data/natures.ts:1-117 (READ at the pin): each nature id and its minus stat; None for the five neutral natures.
NATURE_MINUS = {
    "adamant": "spa", "bashful": None, "bold": "atk", "brave": "spe", "calm": "atk", "careful": "spa", "docile": None,
    "gentle": "def", "hardy": None, "hasty": "def", "impish": "spa", "jolly": "spa", "lax": "spd", "lonely": "def",
    "mild": "def", "modest": "atk", "naive": "spd", "naughty": "spd", "quiet": "spe", "quirky": None, "rash": "spd",
    "relaxed": "spe", "sassy": "spe", "serious": None, "timid": "atk",
}
# W24 retrofits its last_item write HERE (WIRE-RULINGS W19 restriction 1; M10.R3): the one named I2 eat site. The step
# calls transition._w19_i2_eat_site_hook with this name and the I2Result; until W24 that hook writes nothing.
I2_EAT_SITE = "w19.residual_10_4.i2_berry_eat"
# Named refusals of the constructor's nature-provenance check (WR W19 State: missing / unknown metadata is rejected).
NATURE_PROVENANCE_MISSING = "I2_NATURE_PROVENANCE_MISSING"
NATURE_UNKNOWN = "I2_NATURE_UNKNOWN"


class I2Columns(NamedTuple):
    i2_heal: jax.Array       # [I] int32, Oran 10 / Sitrus 30; 0 for every other item (flavour berries use i2_flavour)
    i2_flavour: jax.Array    # [I] int32, the flavour berry's MINUS_STAT_CODE (1..5); 0 for every other item
    nature_minus: jax.Array  # [N] int32, MINUS_STAT_CODE of each nature vocabulary id; 0 neutral and for id 0 (no record)


def i2_columns(vocab):
    """The I2 item columns and the nature minus table, keyed by NAME (item and nature vocabularies).

    The nature table is checked at table build against the `natures` vocabulary: every id other than '_none' at index 0
    must be a known Gen 3 nature (NATURE_MINUS), else ValueError. A vocabulary without `natures` gives a one-entry table
    (only id 0, no record): any battle with an I2 berry then fails the constructor's provenance check, never a silent
    neutral nature."""
    items = vocab["items"]
    natures = vocab.get("natures")
    if natures is None:
        minus = [0]
    else:
        minus = []
        for index, name in enumerate(natures):
            if index == 0 and name == "_none":
                minus.append(0)
                continue
            if name not in NATURE_MINUS:
                raise ValueError(f"{NATURE_UNKNOWN}: nature vocabulary id {index} {name!r} is not a Gen 3 nature")
            stat = NATURE_MINUS[name]
            minus.append(0 if stat is None else MINUS_STAT_CODE[stat])
    return I2Columns(jnp.asarray([I2_FIXED_HEAL.get(name, 0) for name in items], jnp.int32),
                     jnp.asarray([MINUS_STAT_CODE[FLAVOUR_MINUS[name]] if name in FLAVOUR_MINUS else 0 for name in items],
                                 jnp.int32),
                     jnp.asarray(minus, jnp.int32))


class I2Result(NamedTuple):
    item: jax.Array       # item after the residual (0 where eaten; the existing residual item write stores it)
    hp: jax.Array         # HP after the heal (capped at max_hp)
    confusion: jax.Array  # confusion_counter after the Start (2 + item_pick % 4 where it ran)
    eaten: jax.Array      # bool: -enditem|X|<Berry>|[eat] then -heal|X|<hp>|[from] item: <Berry>
    started: jax.Array    # bool: the flavour-berry confusion Start ran (-start|X|confusion); item_pick was READ
    berry: jax.Array      # int32: the eaten item id (W24's last_item value at I2_EAT_SITE); 0 where nothing was eaten


def consume_i2_berry(table, item, hp, max_hp, nature, confusion, own_tempo, item_pick, *, eligible=True):
    """One residual 10/4 I2 item handler for one side's active ([...] lanes, one item each).

    table: an object with the I2Columns fields (items.ItemTable carries them). eligible: the caller's residual mask (the
    battle continues, this lane's heal event, the side's active). The holder eats when it has HP, holds an I2 berry and
    hp*2 <= max_hp (integer cross-multiplication of `hp <= maxhp / 2`; exact for odd max HP); never at 0 HP (a lethal
    earlier residual leaves it uneaten: eatItem refuses at 0 HP, sim/pokemon.ts:1791-1829 as WR W19 cites it).

    Heal: Oran 10, Sitrus 30, flavour max(1, max_hp // 8), capped at max_hp. A flavour berry whose minus stat is the
    holder's nature's minus stat starts confusion through the existing confusion start: the Start runs iff
    `eaten & disliked & ~already_confused & ~own_tempo`; Safeguard does NOT block it (self-inflicted). Only then is
    item_pick read, as 2 + item_pick % 4. Oran and Sitrus read nothing."""
    item = jnp.asarray(item, jnp.int32)
    hp, max_hp = jnp.asarray(hp, jnp.int32), jnp.asarray(max_hp, jnp.int32)
    confusion = jnp.asarray(confusion, jnp.int32)
    fixed, flavour = table.i2_heal[item], table.i2_flavour[item]
    eaten = jnp.asarray(eligible) & (hp > 0) & ((fixed > 0) | (flavour > 0)) & (hp * 2 <= max_hp)
    amount = jnp.where(flavour > 0, jnp.maximum(1, max_hp // 8), fixed)
    healed = jnp.where(eaten, jnp.minimum(max_hp, hp + amount), hp)
    size = table.nature_minus.shape[0]
    nature = jnp.asarray(nature, jnp.int32)
    disliked = (flavour > 0) & (nature > 0) & (nature < size) & (table.nature_minus[jnp.clip(nature, 0, size - 1)] == flavour)
    started = eaten & disliked & (confusion == 0) & ~jnp.asarray(own_tempo, bool)
    confusion = jnp.where(started, 2 + jnp.asarray(item_pick, jnp.int32) % 4, confusion)
    return I2Result(jnp.where(eaten, 0, item), healed, confusion, eaten, started, jnp.where(eaten, item, 0))


def verify_nature_provenance(table, items, natures):
    """Host-side constructor check (WR W19 State; g13 section 2). `items` [B,2,6] item ids of the battles being built,
    `natures` [B,2,6] nature ids or None when the pool carries no nature metadata.

    A battle with an I2 berry anywhere in it (held by either side, so receivable by any member through Trick) requires a
    verified nature for EVERY member: missing metadata raises NATURE_PROVENANCE_MISSING; an id that is 0 (no record) or
    outside the table's checked nature vocabulary raises NATURE_UNKNOWN. A battle with no I2 berry is a legacy inactive
    fixture for this purpose and is not checked. Never assigns a neutral nature.

    Returns the [B] bool mask of battles that hold an I2 berry (the battles whose nature the constructor loads)."""
    items = np.asarray(items)
    heal, flavour = np.asarray(table.i2_heal), np.asarray(table.i2_flavour)
    i2 = (heal > 0) | (flavour > 0)
    none = np.zeros(items.shape[:1], bool)
    if items.size == 0 or not i2.any():
        return none
    inside = (items >= 0) & (items < i2.shape[0])
    holders = np.where(inside, i2[np.clip(items, 0, i2.shape[0] - 1)], False)
    battles = holders.reshape(items.shape[0], -1).any(axis=-1)
    if not battles.any():
        return battles
    if natures is None:
        raise ValueError(f"{NATURE_PROVENANCE_MISSING}: a battle holds an I2 berry but the pool has no nature metadata")
    natures = np.asarray(natures)
    if natures.shape != items.shape:
        raise ValueError(f"{NATURE_PROVENANCE_MISSING}: nature metadata must be shaped like the items {items.shape}")
    size = int(np.asarray(table.nature_minus).shape[0])
    chosen = natures[battles]
    if np.any(chosen <= 0) or np.any(chosen >= size):
        raise ValueError(f"{NATURE_UNKNOWN}: a battle with an I2 berry has a member without a known nature")
    return battles


def i2_columns_from_pool(pool):
    """The I2 columns from a packed pool's own metadata (team_pool's `metadata_utf8`), or None when the pool carries no
    metadata (an authored fixture). Used by the constructor when it is not given the engine table."""
    if "metadata_utf8" not in pool:
        return None
    import json
    metadata = json.loads(bytes(np.asarray(pool["metadata_utf8"], np.uint8)).decode())
    vocab = metadata.get("vocabulary") if isinstance(metadata, dict) else None
    if not isinstance(vocab, dict) or "items" not in vocab:
        return None
    return i2_columns(vocab)
