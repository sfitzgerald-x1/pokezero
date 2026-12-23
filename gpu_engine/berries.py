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


def slot_max_pp(table, moves, transformed=None, own_moves=None):
    """Each slot's Showdown maxpp ([..., 4] int32) for the active's current `moves` ([..., 4]).

    transformed ([...] bool) / own_moves ([..., 4], the saved original moves, state.transform_moves of the side): a
    transformed slot i takes calculatePP(copied move, ppUps[i] || 0), ppUps[i] = 3 when own_moves[i] is a move that is
    not noPPBoosts, else 0 (sim/pokemon.ts:1341, :382). The empty id gives 0."""
    moves = jnp.asarray(moves, jnp.int32)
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
