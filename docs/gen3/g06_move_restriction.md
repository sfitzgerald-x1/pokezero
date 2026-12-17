# G6: move restriction (Taunt, Torment, Disable, Imprison, Spite, Grudge)

Design note for M08-mod (wave 4) and its wire batch. The move mask is a pinned, shared surface, so read section 3 first. Markings: see `README.md`. Bits and counters are fixed in `g07_volatile_bits.md` section 1.

---

## 1. Simulator behaviour (Gen 3 merged view)

### Taunt
- Sources (READ): base `data/moves.ts:18981-19023`; Gen 4 `data/mods/gen4/moves.ts:1401-1430`; Gen 3 `data/mods/gen3/moves.ts:622-634`.
- Gen 3 flags: `{protect, bypasssub, metronome}`, no `reflectable` (Gen 3 `:624`). Accuracy 100.
- The condition:
  - **`duration: 2`**, with `durationCallback` removed (Gen 3 `:627-628`);
  - `onStart` from Gen 4 prints only, so there is no duration extension (Gen 4 `:1410-1412`; the base extension at `:18994-18996` is overridden);
  - residual order 10 / subOrder 15 (Gen 4 `:1413-1414`);
  - `onEnd` is silent (Gen 3 `:629-631`);
  - `onDisableMove` disables every slot whose move is Status (Gen 4 `:1415-1421`);
  - `onBeforeMove` makes a chosen Status move fail with `cant ... Taunt` (Gen 4 `:1423-1428`). Its priority is reset to the default (Gen 3 `:632`).
- Trace (INFERRED): taunted in turn T, the counter is 2. After the T residual it is 1, and after the T+1 residual it ends. So turns T (if the target has not moved yet) and T+1 are restricted.

### Torment
- Sources (READ): base `data/moves.ts:19708-19739`; Gen 4 flags `data/mods/gen4/moves.ts:1436-1439`.
- Volatile `torment`, `noCopy`. No duration: it lasts until the target switches.
- `onDisableMove` disables `lastMove` unless it is Struggle (`:19731-19733`).
- **No `onBeforeMove`.** Only the request is restricted (INFERRED from its absence).

### Disable
- Sources (READ): base `data/moves.ts:3651-3720`; Gen 4 `data/mods/gen4/moves.ts:297-330`; Gen 3 `data/mods/gen3/moves.ts:201-213`.
- Gen 3 values: accuracy **55**, flags `{protect, mirror, bypasssub, metronome}`.
- `onTryHit` fails if the target's `lastMove` is null or Struggle (base `:3661-3668`).
- The condition:
  - `noCopy`;
  - duration from Gen 3 `random(2,6)`, so 2..5; the Gen 4 `duration: undefined` drops the base 5;
  - Gen 4 `onStart`: **+1 if the target will not move again this turn** (`!queue.willMove`, `:308-310`). It fails if there is no `lastMove`, if no slot has the `lastMove` id (`:325`), or if the FIRST such slot has 0 PP. It records `effectState.move = lastMove.id` (`:311-325`);
  - **Draw consumption versus success** (READ `sim/pokemon.ts:2006-2035`): `onTryHit` (no `lastMove`, Struggle) runs before `addVolatile`, so it consumes no draw; `addVolatile` returns on an existing Disable (`:2006-2007`, no `onRestart`) before `durationCallback`, so no draw; `durationCallback` draws `random(2,6)` (`:2029-2030`) **before** `onStart` (`:2032`), so a Start failure on a missing slot or 0 PP **consumes the draw** without starting Disable. The module returns `draw_consumed` and `succeeded` separately. No Gen 3 `TryAddVolatile` handler matches `disable` (the only one, Aroma Veil `data/abilities.ts:235`, is Gen 6);
  - residual order and subOrder set to `undefined` by Gen 3 (`:210-211`), so the duration ticks in the unnumbered tail (INFERRED, as for `mustrecharge`, READ comment `gpu_engine/transition.py:3126-3128`);
  - base `onBeforeMove` (priority 7) fails a move whose id equals the disabled move (`:3703-3709`);
  - base `onDisableMove` disables every slot with that id (`:3710-3716`).
- **The disabled id can outlive every matching slot, and come back (READ, reachable).** Both the BeforeMove check (`:3705`) and the request term (`:3711-3713`) compare against `effectState.move`, not against slots. `transformInto` replaces `moveSlots` and keeps volatiles (`sim/pokemon.ts:1326-1347`). It refuses a transformed *user* only for `gen >= 5` (`:1295`), so in Gen 3 a transformed Pokémon may Transform again (Transform is base `data/moves.ts:19844-19846`; Gen 4 changes only flags, `data/mods/gen4/moves.ts:1466-1469`). Sequence: Disable on X; the holder Transforms into a foe without X (no slot holds X); that foe is replaced by one that knows X; the holder Transforms again while Disable lasts, and X is disabled again. The `disabled` slot mask is all false after the first Transform, so it cannot rebuild X. Hence the `disable_move` payload in section 2 (**NEEDS ALLOCATION IN g07**). Mimic and Sketch (Gen 4 `onHit`, inherited by Gen 3: `data/mods/gen4/moves.ts:884-904`, `:1204-1225`) fail for a transformed user (`:885`, `:1205`) and replace only the `mimic`/`sketch` slot (`:891-902`, `:1211-1223`). So they cannot be the second step after a Transform. Transform alone is enough to make the case reachable. **Not settled:** whether a *called* Mimic or Sketch (through Sleep Talk or Metronome, which run no BeforeMove) can overwrite a slot that is itself the disabled `mimic`/`sketch` id. The `disable_move` payload covers that case too, if it exists. A Disable attempt right after a successful Mimic or Sketch reaches the "no slot with `lastMove`" failure (and consumes the draw): `lastMove` is then `mimic`/`sketch`, and that slot has been replaced (INFERRED from the same lines).

### Imprison
- Sources (READ): base `data/moves.ts:9494-9528`; Gen 4 `data/mods/gen4/moves.ts:687-698`.
- Gen 4 `onTryHit`: it fails unless some foe knows a move the user knows.
- The condition (on the user, `noCopy`):
  - `onFoeDisableMove` disables, for each foe, every move id in the user's move slots (`:9509-9515`);
  - `onFoeBeforeMove` (priority 4) fails a foe's move that the user `hasMove` (`:9516-9522`).
- It lasts until the user switches.
- **Private legal mask versus observed request (READ).** `onFoeDisableMove` calls `disableMove(id, true)` (`:9512`), which marks the slot `'hidden'` (`sim/pokemon.ts:1648-1660`), and sets `maybeDisabled` on every call (`:9514`), shared move or not. The request uses `getMoves(lockedMove, isLastActive)` (`sim/pokemon.ts:1116`). A `'hidden'` slot is shown **enabled** when `restrictData` is true (`:1046-1048`), and `isLastActive` is true for the singles active (`:1213-1220`). The request then carries `maybeDisabled`, and `maybeLocked` with it, unless the Pokémon is hard-locked (`:1133-1147`). The validator calls `getMoves()` without `restrictData` (`sim/side.ts:629`), so the hidden slot is disabled there. Choosing it is a choice error (`:741-756`), after which the player's request marks that move disabled (`:756-771`). If no slot is legal, any move choice becomes Struggle (`:709-720`).
- The module therefore returns `legal_private` (the validator's set, for dispatch and choice acceptance) and `observed_request`/`maybe_disabled` (what the player sees), plus `rejected_choice` and `forced_struggle`. **Feeding `legal_private` (or the `imprison` term) to anything the model or a player observes leaks the imprisoner's moves.**

### Spite
- Sources (READ): Gen 3 `data/mods/gen3/moves.ts:580-590`; Gen 4 flags `data/mods/gen4/moves.ts:1277-1280`.
- `random(2,6)` gives 2..5 PP taken from the target's `lastMove`.
- It fails if there is no `lastMove` or `deductPP` returns 0.
- `deductPP` hits the first slot with that id and clamps at 0 (READ `sim/pokemon.ts:909-923`).
- **The roll is drawn before the `lastMove` check** (Gen 3 `:583` precedes `:584`). So the draw is consumed whenever `onHit` runs, including on failure. The `-activate` message reports the original `roll` (`:585`), not the clamped deduction. The module returns `pp_removed`, `reported`, `draw_consumed` and `succeeded` separately.

### Grudge
- Sources (READ): base `data/moves.ts:7889-7928`; Gen 8 `data/mods/gen8/moves.ts:328-331` (isNonstandard only).
- Volatile `grudge`. `onFaint`: if the source is alive, the effect is a Move without `futuremove`, and the source has a `lastMove`, set PP to 0 on every slot of the source with that id (`:7904-7917`).
- It is removed at the holder's next BeforeMove (priority 100, `:7918-7922`).
- **Per faint event (READ `sim/battle.ts:2609-2615`).** The Faint event runs when each faint-queue entry is processed (Gen ≤ 4: before the `faint` message), with that entry's source and effect. The hook checks `!source?.hp || !effect` first (`:7905`). The module's `grudge_on_faint` takes the actual cause (`FAINT_DIRECT_MOVE`, `FAINT_PURSUIT_INTERCEPT` trigger; `FAINT_RESIDUAL`, `FAINT_FUTURE_ATTACK`, `FAINT_SELF`, `FAINT_OTHER` do not), the source's HP at that moment, and the source's then-current `lastMove`. Destiny Bond's `source.faint()` passes no effect (`data/moves.ts:3511`), so it is `FAINT_OTHER`. A source already at 0 HP, for example after Explosion, does not trigger it. The PP loss is final: a later faint of the source does not restore it.

### Shared facts (INFERRED)
- Re-applying an active Taunt, Torment, Disable or Imprison fails: no `onRestart`.
- `disableMove` removes a slot from the request. If every slot is removed, the request offers Struggle. The engine already does this (READ `gpu_engine/state.py:240`).

---

## 2. New engine state

| Leaf / bit | Shape | Owner meaning | Switch-out | Faint |
|---|---|---|---|---|
| `taunt_counter` (new) | [B,2,6] int32, 0 | taunt `duration` (2, 1, then 0) | 0 | 0 |
| `disable_counter` (new) | [B,2,6] int32, 0 | disable `duration` (2..6) | 0 | 0 |
| `disable_move` (**proposed, NEEDS ALLOCATION IN g07**) | [B,2,6] int32, 0 | Disable's `effectState.move`, the canonical id (all Hidden Power ids fold to one) recorded at Start; 0 = none. Required because the id can outlive every matching slot (section 1, Disable). Set by `disable_start`, cleared by `disable_tick` at expiry. Not copied by Baton Pass (Disable is `noCopy`, `data/moves.ts:3671`) | 0 | 0 |
| `disabled` (**existing**, `gpu_engine/state.py:50`) | [B,2,6,4] bool | the slots disabled by Disable: `disable_mask(move_ids, disable_move, disable_counter)`, recomputed from the id at every request and after any slot change (Transform). Read by `usable_moves` today (READ `state.py:184-187`); written only by Transform as all-false today (READ `gpu_engine/transform.py:101,121`), which the wire replaces with `disable_mask` | all false | all false |
| `TORMENT` bit 20 | volatile | torment | cleared (mask zeroed) | cleared |
| `IMPRISON` bit 21 | volatile, on the user | imprison | cleared | cleared |
| `GRUDGE` bit 22 | volatile | grudge | cleared | consumed at faint |

**`disabled` is reserved for Disable alone.** Taunt, Torment and Imprison must **not** write into it: their masks are derived in `usable_moves` from their own leaves at request time. This keeps each restriction's lifetime separate (Disable's ends on its counter, Torment's at switch, Imprison's when the user leaves).

Chance:
- Disable duration = 2 + `draws[s][7]` (+1 per the `willMove` rule). The draw is **consumed** (`draw_consumed`) when Disable reaches `durationCallback`: TryHit passed and no Disable is active. This holds even if Start then fails on a missing slot or 0 PP. It is not consumed on a miss, a TryHit failure or an existing Disable.
- Spite amount = 2 + `draws[s][7]`. It is consumed whenever `onHit` runs, success or failure. The message reports the roll, not the clamped deduction.
- Taunt is fixed. No new stream (`g01_multi_hit.md` 3.3).

Model inputs: flags and turns are public; the disabled slot is public (GEN3-PLAN section 5, G6).

---

## 3. The request mask (shared, pinned)

The mask is `state.usable_moves` (READ `gpu_engine/state.py:177-207`), called by `legal_actions` (`:236-254`) and by dispatch. `request_law.py` builds seat requests only. `state` and `request_law` are pinned domain modules (READ `chance_consumers.py:62`). Add, in this order and after the existing PP, Disable and Choice terms but before the Encore and charge overrides (so a hard lock still wins, as at `:194-206`):
1. `& ~(taunt_counter > 0 & is_status[move_ids])`. `is_status` is a new `[M]` table from metadata `category == "Status"` (the emitted row carries `category`, READ `gpu_engine/generate_teams.cjs:79`).
2. `& ~(TORMENT & (move_ids == last_used) & (last_used != struggle))`. Here `last_used` must equal Showdown's `pokemon.lastMove.id`; see open question 1.
3. `& ~(foe IMPRISON & move_ids ∈ foe_active_moves)`. **This term goes into the PRIVATE legal mask only** (`MaskTerms.legal_private`: dispatch and choice acceptance). The observed request (`MaskTerms.observed_request`) leaves imprisoned slots enabled for the last active and exposes `maybe_disabled` instead (section 1, Imprison). Do not use the same Imprison mask for the public request and for actual dispatch: exposing the private mask leaks the imprisoner's moves. `rejected_choice` gives the choices the request offers but the validator refuses with a choice error. `forced_struggle` covers the case where nothing is legal and any move choice becomes Struggle.

`mask_terms` takes the existing mask as `base_usable` and returns both final masks. Empty slots are never legal or shown.

`usable_moves` takes only `state`. Items 1 and 3 need tables (`is_status`, Struggle id). Either pass the table (signature change at every caller), or add a `state`-only precomputed leaf. Recommendation: pass an optional table argument with default `None` (meaning "no new restrictions"), the way `getattr(state, 'recharge_counter', None)` keeps old fixtures working (READ `state.py:203-206`).

---

## 4. Rules the step must apply

1. **BeforeMove checks** at the existing BeforeMove site (sleep, freeze, paralysis, confusion, flinch; READ only as grep hits at `transition.py:1136-1156`, not opened as a block):
   - Taunt: the chosen move is Status, so fail.
   - Disable: the move id equals the recorded `disable_move` (not a slot test).
   - Imprison: the foe imprisoner knows the move.
   - Grudge clears at the holder's BeforeMove (priority 100, so first).

   **Reviewer ruling (binding contract, stated in the module docstring; the wire batch implements it):** install Disable/Imprison inside BeforeMove after flinch and before confusion; Taunt after paralysis, Grudge clear before recharge. Do not bypass MoveAborted cleanup. Reuse bits 20–22 and the two specified counters, reset disabled slots on departure/faint; copy only Taunt and Grudge.

   Showdown priorities (READ): Grudge 100 (`data/moves.ts:7918`), mustrecharge 11 (`data/conditions.ts:367`), slp 10 (`data/mods/gen3/conditions.ts:24`), frz 10 (`data/conditions.ts:96`), flinch 8 (`:201`), Disable 7 (`data/moves.ts:3703`), Imprison 4 (`:9516`), confusion 3 (`data/conditions.ts:179`), par 1 (`:39`), Taunt 0 (Gen 3 `:632`, `sim/battle.ts:970`). This corrects the earlier version of this note, which placed Taunt before Imprison. A `false` from Disable, Imprison or Taunt is followed by `MoveAborted` (`sim/battle-actions.ts:312-321`). Its handlers remove twoturnmove (`data/conditions.ts:320-322`), Destiny Bond (`data/moves.ts:3520-3522`), Charge for an Electric move (`:2299-2303`) and Bide (`:1326-1328`). No PP is deducted and `lastMove` is not set.
2. **Set sites:** each move's onHit. Disable and Spite report `draw_consumed` separately from `succeeded`, for chance accounting.
3. **Residual:**
   - Taunt at 10/15 through a new `residual_order.py` kind (READ `residual_order.py:30-40`) with a tie pair from `residual_ties`;
   - Disable in the unnumbered tail. At 0, `disable_move` clears, so `disable_mask` is all false.
4. **Grudge, at each faint event** (not end-of-turn cleanup), including the Pursuit intercept before the target departs. Pass the actual cause, the source's HP when the faint is processed and its then-current last move. Direct moves and the Pursuit intercept trigger. Residual, future-attack, self and other KOs do not. A source dying later does not undo the PP loss.
5. **Spite:** subtract from the target's first slot equal to its last move. Fail at 0 PP.

---

## 5. Engine files, in order

1. **M08-mod** (amended by M08 fix 3): `gpu_engine/restrictions.py` (tables `is_status`, `canon`; pure `mask_terms` returning `legal_private` / `observed_request` / `maybe_disabled` / `rejected_choice` / `forced_struggle`, `disable_mask`, `before_move_block`, `disable_start` and `spite` with `draw_consumed` / `succeeded`, `disable_tick`, `grudge_on_faint` taking the `FAINT_*` cause) with unit tests.
2. **Wire**:
   1. `gpu_engine/state.py`: append `taunt_counter`, `disable_counter`; extend `usable_moves`.
   2. `gpu_engine/transition.py`: set sites, BeforeMove, residual, faint hook, `action_mask` (READ `:501-516`) passing the table.
   3. `gpu_engine/entry.py` `depart`: resets.
   4. `gpu_engine/residual_order.py`: Taunt kind.
   5. `gpu_engine/move_proof_contract.py`: map `taunt`, `torment`, `disable`, `imprison`, `grudge` (all in `NOT_COMPARED` today, READ `:1028-1029`).
   6. Module lists, `ported/m08.json`.
   7. Revisit the pin-gate Grudge exemption (GEN3-PLAN risk 8, `pin_gate_unreachable.json:3-9`).

---

## 6. Open questions

1. **`last_move` semantics.** `BattleState.last_move` is documented "diagnostic caller identity; not action-slot history" (READ `state.py:52`). Torment, Spite, Disable, Grudge, Mimic and Sketch all read Showdown's `pokemon.lastMove`, which `moveUsed` sets (READ `sim/pokemon.ts:925-936`) and `clearVolatile` resets (READ `:1564`). M08 must establish whether `last_move` equals `lastMove.id` in every case, including a called move, Struggle and a charge turn. If it does not, add a leaf `last_used_move` [B,2,6] int32 (default 0, zeroed at switch and faint) and amend `g07_volatile_bits.md` 1.2.
2. `queue.willMove(pokemon)` for Disable's +1: the engine knows whether the target's action is still pending this turn (the queued-action leaves, READ `state.py:74-76`). Confirm the mapping.
3. ~~The order of the new BeforeMove gates~~: resolved by the reviewer's ruling, section 4.1. The engine-side split of the existing BeforeMove call is wire work.
4. Does Taunt pass by Baton Pass? **Yes** (READ): there is no `noCopy` in `data/moves.ts:18981-19023`, and `copyVolatileFrom` skips only `noCopy` (`sim/pokemon.ts:1272`).
5. ~~Imprison's hidden flag~~: resolved (section 1, Imprison). **The masks differ.** The observed request shows the slot enabled; the validator refuses it.
6. **`disable_move` allocation.** The payload in section 2 needs a slot in `g07_volatile_bits.md` 1.2 (NEEDS ALLOCATION IN g07; this note does not edit g07).
