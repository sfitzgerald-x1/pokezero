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
- `lastItem` is initialised in the constructor (`:448`). `clearVolatile` does not touch it (READ `:1530-1583`). So it **persists across switches and faint** (INFERRED from both).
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
| `last_item` | [B,2,6] int32 | 0 (`_none`) | Showdown `pokemon.lastItem` as an item vocabulary id | **kept** | **kept** |

No "berry consumed" flag is needed. Gen 3 reads consumption only through `lastItem`: Recycle. Harvest, Belch, Pickup's later handler and `ateBerry` readers do not exist in Gen 3 (INFERRED from `input/ITEMS-SHARED-ID.md` section 2 last paragraph; `data/mods/gen4/abilities.ts:347-352` removes Pickup's residual per that note).

The existing `item_knocked` (READ `gpu_engine/state.py:93`, "never reset") stays as it is. Gen 3 does not use it to block Thief or Trick (READ `sim/pokemon.ts:1876` is `gen === 4` only).

Model inputs: item identity is already observed; the last consumed item is public (GEN3-PLAN section 5, G9).

---

## 3. Where the shared no-op id lives (DN1 decision, delegated by GEN3-PLAN W24 "generate_teams.cjs (or a vocabulary mapping layer, per DN1)")

**Recommendation: the engine vocabulary and pool metadata stay unchanged. The shared id is a model-facing mapping.**

Reasons:
1. In the engine the 54 items are already mechanically identical and differ from `_none`. Knock Off, Trick and Thief treat any nonzero item generically (INFERRED, GEN3-PLAN section 3.3 B00, from `gpu_engine/items.py:49-51`). No table row names any of them. So no engine rule needs the merge.
2. Distinct engine ids keep the simulator comparison exact. `move_proof` compares item identity per mon (READ `move_proof_contract.py:1016`). The `-item` / `-enditem` names in the protocol match Showdown with no many-to-one step (`input/ITEMS-SHARED-ID.md` "Answer", last paragraph).
3. Changing `generate_teams.cjs` (READ `:65`) changes the stream header, so it changes every pool's metadata, catalog bindings and model input size (GEN3-PLAN risk 7). This design avoids that engine-side churn. The model-input size still changes when the observation vocabulary gains the shared token. That part needs the owner's timing sign-off either way.

The mapping:
- **New stdlib module `gpu_engine/item_ids.py`** (W24). It holds:
  - `NOOP_ITEMS`: the 54 names, each with the citation from `input/ITEMS-SHARED-ID.md` section 7;
  - `SHARED_NOOP = '_noopitem'`;
  - `model_item_vocabulary(engine_items) -> (names, index_map)`. It keeps `_none`, maps the 54 to `SHARED_NOOP` and keeps Mail and the 60 effect items.
  
  It raises if a vocabulary item is in no class (fail closed).
- **Observation encoders** that embed `state.item`, revealed items or the item catalog apply `index_map` at the model boundary. W24 must list them (open question 1).
- **Log readers** map protocol item names through the same table.
- **B00's refusal list** already marks the 54 as `noop` (GEN3-PLAN section 3.3 B00). They are admitted because they have no mechanics.

If the owner prefers the merge inside the engine vocabulary (option A), W24 instead:
1. edits `generate_teams.cjs:65` to emit `_noopitem` in place of the 54;
2. regenerates pools;
3. maps team items at generation;
4. accepts that the protocol comparison needs a name map.

That is the plan's original wording. It is not recommended here.

---

## 4. Rules the step must apply (W24)

1. **Thief / Covet**, after a damaging hit that left the user alive and active, when the user holds no item and the target holds one, take it unless:
   - the target has Sticky Hold (the existing `TakeItem` refusal used by Knock Off, READ GEN3-PLAN section 1 row 57, `items.py:50`), or
   - the target's item refuses: in Gen 3 only Mail's handler exists, and it allows Thief and Covet.
   
   Covet has no contact in Gen 3, so contact abilities must not trigger (READ `data/mods/gen3/moves.ts:186`).
2. **Trick** fails if either side holds Mail (a new `mail` flag column in `items.py`). This is the engine change for the existing Trick row (`items.py:51`).
3. **Recycle** fails if `item != 0` or `last_item == 0`. Otherwise `item = last_item` and `last_item = 0`.
4. **Every consumption site writes `last_item = item` before zeroing the item:**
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
   1. `gpu_engine/state.py`: append `last_item`.
   2. `gpu_engine/items.py`: `mail` column, Thief and Covet rows.
   3. `gpu_engine/transition.py`: after-hit take, Recycle, `last_item` writes.
   4. `gpu_engine/item_ids.py` (new, stdlib) and the observation-boundary mapping.
   5. `gpu_engine/move_proof_contract.py` / `move_proof.py`: compare `lastItem` against `last_item`.
   6. Module lists, `ported/m10.json`, and its retirement of the B00 Mail refusal.
   7. `src/pokezero/damage_calc.py`: state "unchanged" (GEN3-PLAN section 1 note f).

---

## 6. Open questions

1. Which observation encoders and catalogs embed the item id? I did not read the observation or v6 modules (GEN3-PLAN section 7 lists them as unread too). W24 must enumerate them before wiring `index_map`.
2. Thief against a Substitute: does `onAfterHit` run when the hit lands on the Substitute? Not traced.
3. Thief when the target faints from the hit: `takeItem` on a fainted target. Not traced.
4. Leppa (I1) restores PP. Its Gen 3 trigger and amount were not read for this note (`data/mods/gen5/items.ts:242` per GEN3-PLAN; not opened).
5. Owner sign-off: recommendation (section 3) versus option A.
