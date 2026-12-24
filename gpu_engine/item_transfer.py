"""Gen 3 Thief, Covet, Recycle, Mail and the held-item rules of the shared no-effect id (batch M10-mod): table builder
and pure functions. Wired by Gen 3 batch W24 (PROVISIONAL write-ahead): the step reads these rules through
items.ItemTable's appended M10 columns (items.from_metadata takes them from from_metadata below), and every real eat /
use site writes BattleState.last_item through record_at / record_consumption.

State (supersedes docs/gen3/g09_item_state.md where they differ): one leaf `last_item` of shape [B,2],
ONE value PER ACTIVE POSITION (side), NOT [B,2,6] per Pokemon. It is Showdown's `pokemon.lastItem` of whichever Pokemon
holds that position, as an item vocabulary id, default 0 (no item). The position's value is KEPT through a faint, an
ordinary switch, phazing (Roar / Whirlwind) and Baton Pass: every Gen 3 switch-in hands the old active's lastItem to
the new one (sim/battle-actions.ts:147-150), so no faint, switch, drag or Baton Pass handler resets the leaf. Callers
pass it explicitly, so this module does not read BattleState.

Item vocabulary: the FROZEN engine mapping (supersedes g09's model-only mapping and its `_noopitem` proposal):
0 = no item; 1 = the shared no-effect item, a REAL held item; Mail has its own id; each of the 60 effect items has its
own id. A stolen or swapped no-effect item stays id 1, blocks its new holder's Thief / Covet, can be swapped by Trick,
and is not recyclable merely because it was stolen (takeItem never writes lastItem).

Simulator (Pokemon Showdown at the pinned commit; Gen 3 view = data/mods/gen3 over gen4, gen5, ... and the base):
- Thief: data/moves.ts:19309-19337 (accuracy 100, contact, onAfterHit :19318-19333) with data/mods/gen5/moves.ts:926-930
  (basePower 40, pp 10). Dark, so Special in Gen 3 (data/mods/gen3/scripts.ts:4-14).
- Covet: data/moves.ts:3102-3131 (accuracy 100, onAfterHit :3111-3127) with data/mods/gen5/moves.ts:158-161 (pp 40),
  data/mods/gen4/moves.ts:252-255 (basePower 40) and data/mods/gen3/moves.ts:184-187 (flags {protect, mirror, noassist}:
  no contact in Gen 3). Normal, so Physical.
- The take rule both share: nothing if the user holds an item (:19319 / :3112); target.takeItem(source)
  (sim/pokemon.ts:1874-1889) returns undefined for an empty target (:1877) and false when the TakeItem event refuses
  (:1879); then the item's own TakeItem single event and source.setItem (sim/pokemon.ts:1891-1912, fails only at 0 HP or
  off the field) must pass, else the item goes back (:19326-19330 / :3119-3125).
- AfterHit runs only for a target that took numeric damage (a Substitute hit sets the target to null) and only while the
  attacker has HP (sim/battle-actions.ts:1122-1126, :1171-1188). The target's own HP is not checked there, in takeItem,
  or in the Gen 4 Sticky Hold, so a target KO'd by the hit still loses its item. Gen 3 runs AfterHit before DamagingHit
  (:1184-1191).
- Sticky Hold, Gen 3 view data/mods/gen4/abilities.ts:479-487: onTakeItem refuses (with -activate) whenever the taker is
  another Pokemon or the move is Knock Off; no HP check (the base's hp check, data/abilities.ts:4635, is overridden).
- Mail: data/items.ts:3763-3773, legal in Gen 3 by data/mods/gen5/items.ts:263-266. Its onTakeItem (:3766-3769) refuses
  unless the active move is Knock Off, Thief or Covet. It is the only Gen 3 item with a TakeItem handler, and Sticky Hold
  the only Gen 3 ability with one (input research: the item census, section 4; not re-derived here).
- Trick: data/moves.ts:19872-19918. onHit takes the target's item, then the user's (:19885-19886); either takeItem
  returning false fails the move (:19887-19891), and so does a refused TakeItem single event (:19892-19899). Mail on
  either side therefore fails Trick.
- Recycle: data/moves.ts:14826-14846 (accuracy true, pp 10, target self) with data/mods/gen4/moves.ts:1122-1125 (flags
  {metronome}: not snatchable in Gen 3). onHit (:14835-14841) fails if the user holds an item or has no lastItem;
  otherwise lastItem is cleared and the item is set back through setItem.
- lastItem is written only by eatItem (sim/pokemon.ts:1823) and useItem (:1864); takeItem (Knock Off, Thief, Covet,
  Trick) never writes it (:1874-1889). Fling and Natural Gift also write it (data/moves.ts:5782, :12598) but are not
  Gen 3 moves.
- lastItem belongs to the battle POSITION in Gen 3: on every switch-in that replaces an active (a fainted one included),
  `if (this.battle.gen <= 4) { pokemon.lastItem = oldActive.lastItem; oldActive.lastItem = ''; }`
  (sim/battle-actions.ts:89, :137-150). So the leaf is per position, [B,2], and no switch, faint, Baton Pass or
  phazing handler touches it. (docs/gen3/g09_item_state.md section 2 proposes [B,2,6] kept per mon; the simulator
  disagrees, and the reviewer ruled for [B,2] by position.)

The shared no-effect item id (engine id 1; "no item" is 0) is an ordinary held item to every rule here: each function
compares an item id only with 0 and reads the Mail column, so id 1 is taken, swapped and blocks a Thief user exactly
like any other item, and it is never Mail. Its 54 names have no handler at all, so nothing eats or uses them and Recycle
can never restore one (INFERRED from the census: only `onEat: false` berries and handler-free items).

WIRE CONTRACTS (reviewer verdict, M10 item 3 and the wiring parts of items 1-2; not implemented here, W24 must honour
them):
1. Add `last_item` as a [B,2] leaf; on every switch-in that replaces an active (faint replacement, switch, drag, Baton
   Pass) leave the position's value as it is (the simulator moves it to the new active, :147-150).
2. Record consumption (record_consumption) at each ACTUAL eat / use site (eatItem / useItem), never on an arbitrary
   item disappearance (Knock Off, Thief, Covet and Trick removals leave lastItem alone).
3. A received item's Start runs immediately (setItem, sim/pokemon.ts:1908-1910). Choice Band's lock is taken at
   AfterMove. Placing the Thief / Covet take after the engine's Knock Off site fits Gen 3 AfterHit-before-DamagingHit
   (sim/battle-actions.ts:1184-1191), but the existing Choice lock site is earlier, so lock the original caller where
   appropriate.
4. The ids are the frozen vocabulary above; id 1 is never remapped or treated as "no item".
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

TAKE_MOVES = ("thief", "covet")                          # data/moves.ts:19318-19333, :3111-3127
MAIL_ALLOWED_MOVES = ("knockoff", "thief", "covet")      # data/items.ts:3768
MAIL_ITEM = "mail"                                       # data/items.ts:3763, legal by data/mods/gen5/items.ts:263-266
# Gen 3 batch W24: every Gen 3 item that some handler eats (eatItem) or uses (useItem), so that a position's lastItem can
# hold it. Used ONLY as provenance for historical layouts without last_item (a vocabulary naming none of these can never
# have written lastItem) and by the planners' over-declaring item audits; never as a consumption mask (each real site
# passes its own mask to record_consumption). Members: Lum (data/items.ts:3557-3580), the five pinch berries
# (data/mods/gen3/items.ts:13-23, :102-112, :176-186, :280-290, :307-317), White Herb (data/items.ts:7653-7707, useItem),
# Mental Herb (data/mods/gen4/items.ts:313-317, useItem), the I1 berries (gpu_engine/berries.py), the I2 berries
# (berries.I2_IDS), and, conservatively, the eaten / used items this composition still refuses: Lansat and Starf (W20)
# and Berry Juice (useItem, data/mods/gen3/items.ts:24-37; refused by B00).
CONSUMED_ITEMS = ("lumberry", "apicotberry", "ganlonberry", "liechiberry", "petayaberry", "salacberry", "whiteherb",
                  "mentalherb", "cheriberry", "chestoberry", "pechaberry", "rawstberry", "aspearberry", "persimberry",
                  "leppaberry", "oranberry", "sitrusberry", "figyberry", "wikiberry", "magoberry", "aguavberry",
                  "iapapaberry", "lansatberry", "starfberry", "berryjuice")


class ItemTransferTable(NamedTuple):
    thief: jax.Array        # [M] bool, Thief
    covet: jax.Array        # [M] bool, Covet
    recycle: jax.Array      # [M] bool, Recycle
    trick: jax.Array        # [M] bool, Trick (its existing row is items.ItemTable.trick; repeated so this module stands alone)
    mail_allows: jax.Array  # [M] bool, the moves Mail's onTakeItem lets through (Knock Off, Thief, Covet)
    mail: jax.Array         # [I] bool, Mail
    sticky_hold: jax.Array  # [A] bool, Sticky Hold (same cells as items.ItemTable.sticky_hold)


def from_metadata(metadata):
    vocab = metadata["vocabulary"]
    moves = vocab.get("moves", ["_none"])
    abilities = vocab.get("abilities", ["_none"])
    flag = lambda names, wanted: jnp.asarray([name in wanted for name in names])
    return ItemTransferTable(flag(moves, {"thief"}), flag(moves, {"covet"}), flag(moves, {"recycle"}),
        flag(moves, {"trick"}), flag(moves, set(MAIL_ALLOWED_MOVES)), flag(vocab["items"], {MAIL_ITEM}),
        flag(abilities, {"stickyhold"}))


def _item_refuses(table, move, item):
    """The item's own TakeItem handler refuses `move`: in Gen 3 only Mail's (data/items.ts:3766-3769)."""
    return table.mail[item] & ~table.mail_allows[move]


class TakeResult(NamedTuple):
    user_item: jax.Array       # the user's item after the effect
    target_item: jax.Array     # the target's item after the effect
    taken: jax.Array           # bool, the item moved (Thief: -enditem [silent] then -item; Covet: -item)
    sticky_blocked: jax.Array  # bool, Sticky Hold refused (-activate|target|ability: Sticky Hold)


def take(table, move, user_item, target_item, target_ability, user_hp, *, after_hit):
    """Thief's and Covet's onAfterHit (data/moves.ts:19318-19333, :3111-3127).

    `after_hit` is the caller's AfterHit gate (sim/battle-actions.ts:1171-1188): the move executed and hit, the target
    was not type-immune, and the hit did not land on a Substitute; the same gate as the engine's Knock Off. `user_hp` is
    the attacker's HP after the hit (AfterHit needs pokemon.hp, :1184; setItem needs hp, sim/pokemon.ts:1892). The
    target's HP is not read: a target KO'd by this hit still loses its item.
    """
    user_item, target_item = jnp.asarray(user_item), jnp.asarray(target_item)
    attempt = (jnp.asarray(after_hit) & (table.thief[move] | table.covet[move]) & (jnp.asarray(user_hp) > 0)
        & (user_item == 0) & (target_item > 0))
    sticky = attempt & table.sticky_hold[target_ability]
    taken = attempt & ~sticky & ~_item_refuses(table, move, target_item)
    return TakeResult(jnp.where(taken, target_item, user_item), jnp.where(taken, 0, target_item), taken, sticky)


def trick_fails(table, move, user_item, target_item):
    """Trick's onHit failure from a refused TakeItem (data/moves.ts:19885-19899): Mail on either side (data/items.ts:3768).

    Only this item rule. The caller keeps the existing gates (Sticky Hold's onTryImmunity, a Substitute, both sides
    empty). True only for Trick; Knock Off, Thief and Covet are let through by Mail (TAKE_MOVES, `take`).
    """
    return table.trick[move] & (_item_refuses(table, move, user_item) | _item_refuses(table, move, target_item))


class TrickResult(NamedTuple):
    user_item: jax.Array    # the user's item after Trick
    target_item: jax.Array  # the target's item after Trick
    swapped: jax.Array      # bool, -activate|user|move: Trick, then the -item / -enditem lines
    failed: jax.Array       # bool, onHit returned false (-fail): both empty, or Mail on either side


def trick_swap(table, move, user_item, target_item, *, hits):
    """Trick's onHit item exchange (data/moves.ts:19884-19913) for a Trick that reaches onHit.

    `hits` is the caller's gate: Trick executed, passed accuracy and Protect, and the target is not immune through
    Sticky Hold's onTryImmunity (:19881-19883) or a Substitute. Then: both sides empty fails (:19887); Mail on either side
    fails (its onTakeItem refuses Trick, data/items.ts:3766-3769, via takeItem :19885-19886 or the TakeItem single
    event :19892-19899); otherwise the two ids are exchanged, an empty side included (:19901-19912). The user's own
    Sticky Hold does not refuse (data/mods/gen4/abilities.ts:482: the user takes its own item, no Knock Off). Item id 1
    (the shared no-effect item) swaps like any held item. lastItem is untouched (takeItem, sim/pokemon.ts:1874-1889);
    each received item's Start (setItem :1908-1910) is the caller's.
    """
    user_item, target_item = jnp.asarray(user_item), jnp.asarray(target_item)
    runs = jnp.asarray(hits) & table.trick[move]
    failed = runs & (((user_item == 0) & (target_item == 0)) | trick_fails(table, move, user_item, target_item))
    swapped = runs & ~failed
    return TrickResult(jnp.where(swapped, target_item, user_item), jnp.where(swapped, user_item, target_item),
                       swapped, failed)


class RecycleResult(NamedTuple):
    item: jax.Array       # the user's item after Recycle
    last_item: jax.Array  # the user's position's lastItem after Recycle
    restored: jax.Array   # bool, -item|user|<item>|[from] move: Recycle
    failed: jax.Array     # bool, Recycle executed and onHit returned false (-fail)


def recycle(table, move, item, last_item, *, eligible):
    """Recycle's onHit (data/moves.ts:14835-14841) for a user that executes it (`eligible`: past BeforeMove and PP;
    accuracy true and target self, so nothing else gates it).

    Fails if the user holds an item or lastItem is empty; otherwise item = lastItem and lastItem = 0. The restored
    item's Start handler (setItem, sim/pokemon.ts:1908-1910; White Herb's) is the caller's.
    """
    item, last_item = jnp.asarray(item), jnp.asarray(last_item)
    runs = jnp.asarray(eligible) & table.recycle[move]
    restored = runs & (item == 0) & (last_item > 0)
    return RecycleResult(jnp.where(restored, last_item, item), jnp.where(restored, 0, last_item), restored,
        runs & ~restored)


def record_consumption(last_item, item_before, *, consumed):
    """eatItem / useItem write lastItem = the item before clearing it (sim/pokemon.ts:1823-1824, :1864-1865).

    `consumed` marks an eat or a use only (Lum, the pinch berries, White Herb and the later berries); never a Knock Off,
    Thief, Covet or Trick removal (takeItem, sim/pokemon.ts:1874-1889, leaves lastItem alone).
    """
    item_before = jnp.asarray(item_before)
    return jnp.where(jnp.asarray(consumed) & (item_before > 0), item_before, jnp.asarray(last_item))


def record_at(last_item, side, item_before, *, consumed):
    """record_consumption on ONE active position of the [B,2] last_item leaf (Gen 3 batch W24).

    `side` is an int or a [B] side index; `item_before` [B] is that active's item immediately before the site's own item
    write and `consumed` [B] that site's own eaten / used mask for this side. Returns the whole [B,2] leaf; the other
    position is unchanged."""
    last_item = jnp.asarray(last_item)
    rows = jnp.arange(last_item.shape[0])
    return last_item.at[rows, side].set(record_consumption(last_item[rows, side], item_before, consumed=consumed))
