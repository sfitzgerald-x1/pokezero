# G9: item state, Thief / Covet / Recycle / Mail, and the shared no-op item id

Design note for M10-mod (wave 7), W24-M10-wire (wave 25, includes I7), and the item-consumption sites of I1 (Leppa) and I3 (Lansat, Starf). Markings: see `README.md`. Primary research input: the item research note `input/ITEMS-SHARED-ID.md` supplied with the Gen 3 plan (not in this repository). Its findings are restated here with the simulator lines I re-opened.

---

## 1. Simulator behaviour

| Member | Gen 3 view (READ) | Behaviour |
|---|---|---|
| Thief | `data/mods/gen5/moves.ts:926-930` (BP 40, PP 10) over `data/moves.ts:19309-19337` | `onAfterHit`: nothing if the user holds an item (`:19319-19321`). Otherwise `target.takeItem(source)`. If the item's `TakeItem` single event refuses or `source.setItem` fails, the item goes back (`:19322-19330`). Prints `-enditem [silent]` and `-item` |
| Covet | `data/mods/gen3/moves.ts:184-187` (flags `{protect, mirror, noassist}`: **no contact in Gen 3**) + `data/mods/gen4/moves.ts:252-255` (BP 40) over `data/moves.ts:3102-3131` | the same take rule (`:3111-3127`). Prints `-item [from] move: Covet` |
| Recycle | `data/mods/gen4/moves.ts:1122-1125` (flags) over `data/moves.ts:14826-14846` | fails if the user holds an item or has no `lastItem`. Otherwise it restores `lastItem` through `setItem` and clears `lastItem` (`:14835-14841`) |
| Mail | `data/mods/gen5/items.ts:263-266` (legal) over `data/items.ts:3763-3773` | `onTakeItem`: refuses unless the active move is Knock Off, Thief or Covet (`:3766-3769`). So Trick fails whenever either side holds Mail |
| Trick (existing) | `data/moves.ts:19872-19916` | Sticky Hold blocks it (`:19881-19883`). It fails if either `takeItem` returns false, or both are empty, or either `TakeItem` refuses (`:19885-19899`) |

Item-state facts (READ `sim/pokemon.ts`):
- `lastItem` is set only by `eatItem` (`:1823`) and `useItem` (`:1864`). `takeItem` does not set it (`:1874-1889`). So Knock Off, Thief and Trick never make an item recyclable.
- `lastItem` is initialised in the constructor (`:448`). `clearVolatile` does not touch it (READ `:1530-1583`). ~~So it persists across switches and faint.~~ **Amended (review of M10, item 1):** that inference was wrong for Gen 3. On every switch-in that replaces an active Pokémon, a fainted one included, `if (this.battle.gen <= 4) { pokemon.lastItem = oldActive.lastItem; oldActive.lastItem = ''; }` (READ `sim/battle-actions.ts:145-150`). So in Gen 3 `lastItem` belongs to the **active position**: the incoming Pokémon inherits it and the departing one loses it. The value stays with the position through faint replacement, switching, phazing and Baton Pass.
- `takeItem` has a Gen 4-only Knock Off lock (`:1876`). Gen 3 has none, so a mon whose item was knocked off can receive one through Thief or Trick (INFERRED).
- `setItem` fails if the receiver has 0 HP or is inactive (`:1892`).

Shared no-op id (owner decision, TASK.md; evidence in `input/ITEMS-SHARED-ID.md` sections 2, 3, 7):
- 54 Gen 3 items have no handler (45 legal, 9 unobtainable). They share ONE id that differs from `_none`.
- Mail keeps its own id. The 60 effect items stay distinct.
- Berry Juice and the 13 Past items stay refused (B00).

---

## 2. New engine state

| Leaf | Shape / dtype | Default | Meaning | Switch-out | Faint |
|---|---|---|---|---|---|
| `last_item` | **[B,2] int32, by active position** (amended; was [B,2,6]) | 0 (no item) | Showdown `pokemon.lastItem` of the Pokémon in that active position, as a frozen engine item id (section 3) | **kept by the position**: the switch-in installs it on the incoming Pokémon (READ `sim/battle-actions.ts:145-150`). No reset in `entry.depart` | **kept by the position**: the faint replacement inherits it (same lines). No reset in the faint block |

Amendment (review of M10, item 1): the leaf is `[B,2]`, indexed by side, because Gen 3 moves `lastItem` to the incoming Pokémon on every replacement (READ `sim/battle-actions.ts:145-150`). Baton Pass and phazing do not touch it, and neither does `baton.copy_to_recipient`. `gpu_engine/item_transfer.py:36-39` (M10-mod) already uses this shape. The earlier `[B,2,6]` "kept per mon" design is withdrawn.

No "berry consumed" flag is needed. Gen 3 reads consumption only through `lastItem`: Recycle. Harvest, Belch, Pickup's later handler and `ateBerry` readers do not exist in Gen 3 (INFERRED from `input/ITEMS-SHARED-ID.md` section 2 last paragraph; `data/mods/gen4/abilities.ts:347-352` removes Pickup's residual per that note).

The existing `item_knocked` (READ `gpu_engine/state.py:93`, "never reset") stays as it is. Gen 3 does not use it to block Thief or Trick (READ `sim/pokemon.ts:1876` is `gen === 4` only).

Model inputs: item identity is already observed; the last consumed item is public (GEN3-PLAN section 5, G9).

---

## 3. The item vocabulary (DECIDED; supersedes the earlier proposal)

**Amendment (review of M10, item 2).** This note first proposed a model-only mapping: the engine vocabulary unchanged, a new `gpu_engine/item_ids.py` with `SHARED_NOOP = '_noopitem'` and an `index_map` at the model boundary, and an alternative "option A". That proposal is **superseded and withdrawn**. W24 does not create `item_ids.py`, `_noopitem` or a model-boundary `index_map`.

The decided, frozen engine item vocabulary:

| Engine id | Meaning |
|---|---|
| 0 | no item |
| 1 | the **one shared no-effect item**: the 54 handler-free Gen 3 items share this id. It is a **real held item** |
| Mail's own id | Mail (it has its own `onTakeItem`, READ `data/items.ts:3766-3769`) |
| one id each | each of the 60 effect items |

Rules every batch follows with this vocabulary:
- **Id 1 is an ordinary held item.** It is nonzero, so every take, swap and refusal rule treats it like any other item. Thief or Covet can take it. A user holding it cannot steal. Trick can swap it. It is never Mail. A stolen no-effect item stays **1**.
- **Id 1 is never recyclable just because it moved.** It has no handler, so nothing eats or uses it, and `last_item` is written only by eat and use (READ `sim/pokemon.ts:1823,1864` per section 1). A theft or Knock Off of id 1 does not make it recyclable.
- The M10 module already follows this: it compares item ids only with 0 and reads the Mail column (READ `gpu_engine/item_transfer.py:41-44`).
- The reviewer cites the decision as `v6_run_inputs.md:266-282`. That file is not in this repository and was not opened for this amendment.

---

## 4. Rules the step must apply (W24)

1. **Thief / Covet**, after a damaging hit that left the user alive and active, when the user holds no item and the target holds one, take it unless:
   - the target has Sticky Hold (the existing `TakeItem` refusal used by Knock Off, READ GEN3-PLAN section 1 row 57, `items.py:50`), or
   - the target's item refuses: in Gen 3 only Mail's handler exists, and it allows Thief and Covet.
   
   Covet has no contact in Gen 3, so contact abilities must not trigger (READ `data/mods/gen3/moves.ts:186`).
2. **Trick** fails if either side holds Mail (a new `mail` flag column in `items.py`). This is the engine change for the existing Trick row (`items.py:51`).
3. **Recycle** fails if `item != 0` or `last_item == 0`. Otherwise `item = last_item` and `last_item = 0`.
4. **Every actual eat or use site writes the active position's `last_item[side] = item` before zeroing the item.** An item that merely disappears does not write it (review of M10, item 3). The sites:
   - Lum (`transition._lum_update`, READ `transition.py:157-191`);
   - the pinch berries;
   - White Herb (`transition._white_herb`, READ `:194-217`);
   - I1 status berries and Leppa, I2 HP berries, I3 Lansat and Starf.
   
   Knock Off, Thief and Trick do **not** write it.

---

## 5. Engine files, in order

1. **M10-mod**: `gpu_engine/item_transfer.py` (`take_rule`, `trick_fails`, `recycle`) with unit tests (take rules, Mail and Trick, Sticky Hold).
2. **I1, I2, I3 wire batches** (earlier waves) write `last_item` at their consumption sites only if W24 has already appended the leaf. Otherwise W24 retrofits all sites. Recommendation: W24 appends the leaf and retrofits the sites, so earlier batches do not touch `state.py`.
3. **W24-M10-wire**:
   1. `gpu_engine/state.py`: append `last_item` as `[B,2]` int32, default 0 (section 2, amended).
   2. `gpu_engine/items.py`: `mail` column, Thief and Covet rows.
   3. `gpu_engine/transition.py`: after-hit take, Recycle, `last_item` writes. Also the switch-in transfer: none is needed beyond keeping the leaf per position, because the position value stays (section 2).
   4. ~~`gpu_engine/item_ids.py` and the observation-boundary mapping~~. Withdrawn (section 3, amended): the vocabulary is the frozen engine vocabulary.
   5. `gpu_engine/move_proof_contract.py` / `move_proof.py`: compare `lastItem` against `last_item`.
   6. Module lists, `ported/m10.json`, and its retirement of the B00 Mail refusal.
   7. `src/pokezero/damage_calc.py`: state "unchanged" (GEN3-PLAN section 1 note f).

---

## 6. Open questions

1. ~~Which observation encoders and catalogs embed the item id?~~ Closed by the amended section 3: no model-boundary `index_map` exists.
2. Thief against a Substitute: does `onAfterHit` run when the hit lands on the Substitute? Not traced.
3. Thief when the target faints from the hit: `takeItem` on a fainted target. Not traced.
4. Leppa (I1) restores PP. Its Gen 3 trigger and amount were not read for this note (`data/mods/gen5/items.ts:242` per GEN3-PLAN; not opened).
5. ~~Owner sign-off: recommendation (section 3) versus option A.~~ Closed: the frozen vocabulary in section 3 is decided.

Wire-time rulings for M10 and I1 (Choice Band lock at AfterMove, received-item Start, eat/use sites): `WIRE-RULINGS.md`.
