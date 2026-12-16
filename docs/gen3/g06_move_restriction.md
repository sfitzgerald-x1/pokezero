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
  - Gen 4 `onStart`: **+1 if the target will not move again this turn** (`!queue.willMove`, `:308-310`). It fails if there is no `lastMove` or that slot has 0 PP. It records `effectState.move = lastMove.id` (`:311-325`);
  - residual order and subOrder set to `undefined` by Gen 3 (`:210-211`), so the duration ticks in the unnumbered tail (INFERRED, as for `mustrecharge`, READ comment `gpu_engine/transition.py:3126-3128`);
  - base `onBeforeMove` (priority 7) fails a move whose id equals the disabled move (`:3703-3709`);
  - base `onDisableMove` disables every slot with that id (`:3710-3716`).

### Imprison
- Sources (READ): base `data/moves.ts:9494-9528`; Gen 4 `data/mods/gen4/moves.ts:687-698`.
- Gen 4 `onTryHit`: it fails unless some foe knows a move the user knows.
- The condition (on the user, `noCopy`):
  - `onFoeDisableMove` disables, for each foe, every move id in the user's move slots (`:9509-9515`);
  - `onFoeBeforeMove` (priority 4) fails a foe's move that the user `hasMove` (`:9516-9522`).
- It lasts until the user switches.

### Spite
- Sources (READ): Gen 3 `data/mods/gen3/moves.ts:580-590`; Gen 4 flags `data/mods/gen4/moves.ts:1277-1280`.
- `random(2,6)` gives 2..5 PP taken from the target's `lastMove`.
- It fails if there is no `lastMove` or `deductPP` returns 0.
- `deductPP` hits the first slot with that id and clamps at 0 (READ `sim/pokemon.ts:909-923`).

### Grudge
- Sources (READ): base `data/moves.ts:7889-7928`; Gen 8 `data/mods/gen8/moves.ts:328-331` (isNonstandard only).
- Volatile `grudge`. `onFaint`: if the source is alive, the effect is a Move without `futuremove`, and the source has a `lastMove`, set PP to 0 on every slot of the source with that id (`:7904-7917`).
- It is removed at the holder's next BeforeMove (priority 100, `:7918-7922`).

### Shared facts (INFERRED)
- Re-applying an active Taunt, Torment, Disable or Imprison fails: no `onRestart`.
- `disableMove` removes a slot from the request. If every slot is removed, the request offers Struggle. The engine already does this (READ `gpu_engine/state.py:240`).

---

## 2. New engine state

| Leaf / bit | Shape | Owner meaning | Switch-out | Faint |
|---|---|---|---|---|
| `taunt_counter` (new) | [B,2,6] int32, 0 | taunt `duration` (2, 1, then 0) | 0 | 0 |
| `disable_counter` (new) | [B,2,6] int32, 0 | disable `duration` (2..6) | 0 | 0 |
| `disabled` (**existing**, `gpu_engine/state.py:50`) | [B,2,6,4] bool | the slots disabled by Disable (every slot whose id equals the recorded move). Read by `usable_moves` today (READ `state.py:184-187`); written only by Transform as all-false (READ `gpu_engine/transform.py:101,121`) | all false | all false |
| `TORMENT` bit 20 | volatile | torment | cleared (mask zeroed) | cleared |
| `IMPRISON` bit 21 | volatile, on the user | imprison | cleared | cleared |
| `GRUDGE` bit 22 | volatile | grudge | cleared | consumed at faint |

**`disabled` is reserved for Disable alone.** Taunt, Torment and Imprison must **not** write into it: their masks are derived in `usable_moves` from their own leaves at request time. This keeps each restriction's lifetime separate (Disable's ends on its counter, Torment's at switch, Imprison's when the user leaves).

Chance:
- Disable duration = 2 + `draws[s][7]` (+1 per the `willMove` rule).
- Spite amount = 2 + `draws[s][7]`.
- Taunt is fixed. No new stream (`g01_multi_hit.md` 3.3).

Model inputs: flags and turns are public; the disabled slot is public (GEN3-PLAN section 5, G6).

---

## 3. The request mask (shared, pinned)

The mask is `state.usable_moves` (READ `gpu_engine/state.py:177-207`), called by `legal_actions` (`:236-254`) and by dispatch. `request_law.py` builds seat requests only. `state` and `request_law` are pinned domain modules (READ `chance_consumers.py:62`). Add, in this order and after the existing PP, Disable and Choice terms but before the Encore and charge overrides (so a hard lock still wins, as at `:194-206`):
1. `& ~(taunt_counter > 0 & is_status[move_ids])`. `is_status` is a new `[M]` table from metadata `category == "Status"` (the emitted row carries `category`, READ `gpu_engine/generate_teams.cjs:79`).
2. `& ~(TORMENT & (move_ids == last_used) & (last_used != struggle))`. Here `last_used` must equal Showdown's `pokemon.lastMove.id`; see open question 1.
3. `& ~(foe IMPRISON & move_ids ∈ foe_active_moves)`.

`usable_moves` takes only `state`. Items 1 and 3 need tables (`is_status`, Struggle id). Either pass the table (signature change at every caller), or add a `state`-only precomputed leaf. Recommendation: pass an optional table argument with default `None` (meaning "no new restrictions"), the way `getattr(state, 'recharge_counter', None)` keeps old fixtures working (READ `state.py:203-206`).

---

## 4. Rules the step must apply

1. **BeforeMove checks** at the existing BeforeMove site (sleep, freeze, paralysis, confusion, flinch; READ only as grep hits at `transition.py:1136-1156`, not opened as a block):
   - Taunt: the chosen move is Status, so fail.
   - Disable: the move id equals the disabled id.
   - Imprison: the foe imprisoner knows the move.
   - Grudge clears at the holder's BeforeMove (priority 100, so first).
   
   Order by Showdown priority: Grudge 100, sleep 10 (Gen 3), Disable 7, Taunt (default), Imprison 4. W must place them against the existing gates (open question 3).
2. **Set sites:** each move's onHit.
3. **Residual:**
   - Taunt at 10/15 through a new `residual_order.py` kind (READ `residual_order.py:30-40`) with a tie pair from `residual_ties`;
   - Disable in the unnumbered tail. At 0, set `disabled` all false.
4. **Faint by move with Grudge:** zero the attacker's PP slots equal to its last move. Skip future moves (G5).
5. **Spite:** subtract from the target's first slot equal to its last move. Fail at 0 PP.

---

## 5. Engine files, in order

1. **M08-mod**: `gpu_engine/restrictions.py` (tables `is_status`; pure `mask_terms`, `before_move_block`, `disable_start`, `spite`, `grudge_on_faint`) with unit tests.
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
3. The order of the new BeforeMove gates against the existing sleep, freeze, paralysis, confusion and flinch gates must follow Showdown's priorities. I did not read the engine's BeforeMove ordering code.
4. Does Taunt pass by Baton Pass? There is no `noCopy` (INFERRED yes). It is shared with `g07_volatile_bits.md` open question 1.
5. Imprison's `disableMove(id, true)` hidden flag: does the request hide the slot or show it as disabled? Only the presentation differs. The mask is the same (INFERRED).
