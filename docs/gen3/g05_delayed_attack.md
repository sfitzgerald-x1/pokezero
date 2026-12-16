# G5: delayed attacks (Future Sight, Doom Desire)

Design note for M07-mod (wave 3) and W08-M07-wire. Markings: see `README.md`.

---

## 1. Simulator behaviour

| Member | Gen 3 view (READ) | At use | At hit |
|---|---|---|---|
| Future Sight | `data/mods/gen4/moves.ts:553-588` | accuracy 90, BP 80, PP 15. `onTry`: fails if the target slot already holds `futuremove` (`:559`). Computes `damage = getDamage(source, target, {BP 80, Special, type '???', willCrit: false}, true)` **now** (`:560-568`). Stores a slot condition with `duration: 3`, `move`, `source` and `moveData {accuracy 90, damage, Special, type '???', flags {futuremove}}` (`:569-584`). Prints `-start source 'Future Sight'`. Returns null | `trySpreadMoveHit([target], source, hitMove, true)` with the stored fixed damage (READ `data/conditions.ts:417-419`) |
| Doom Desire | `data/mods/gen3/moves.ts:218-250` (overrides Gen 4 `:331-365`) | the same, but **Physical**, BP 120, `moveData.accuracy 85` | the same |

The `futuremove` slot condition (READ `data/conditions.ts:379-427`; Gen 4 order, `data/mods/gen4/conditions.ts:134-137`):
- `onStart`: `endingTurn = (turn − 1) + 2`.
- `onRestart`: returns false.
- **Residual order 11** (Gen 4; base was 3): when `getOverflowedTurnCount() >= endingTurn`, remove the condition, which triggers `onEnd`.
- `getOverflowedTurnCount()` is `turn − 1` before Gen 8 (READ `sim/battle.ts:3393-3395`). `turn` is incremented in `nextTurn` (READ `:1657`).
- So a use in turn T hits at the end of turn T+2. `duration: 3` agrees: T→2, T+1→1, T+2→0 (INFERRED).
- `onEnd`:
  - no hit if the slot's mon has fainted or is the source;
  - otherwise print `-end`, then call `trySpreadMoveHit`;
  - then `checkWin` (READ `:400-426`).

Consequences (INFERRED from the cited lines):
1. **Damage is fixed at use.** It uses the user's SpA (Future Sight) or Atk (Doom Desire, Physical in Gen 3), the target's SpD or Def, both sides' stages, the damage roll and the target side's screens **at use time**:
   - Light Screen for Future Sight, Reflect for Doom Desire, through `ModifyDamagePhase1` (READ `data/mods/gen3/scripts.ts:64`);
   - burn halves Doom Desire (`:59`).
   
   Type `???` gets no STAB (`:97`) and no type effectiveness (INFERRED: `???` has no chart row). Weather gives no change (it keys on type). There is no crit.
2. **The slot persists across switches.** The hit lands on whichever mon occupies the target slot at T+2 (the slot is `target.getSlot()`, `:383`). Stats at hit time do not matter. Only accuracy, immunity, Protect and Substitute apply at hit time.
3. **Accuracy is rolled at hit time** (90 or 85). `hitMove` has no `protect` flag (`flags: {metronome, futuremove}`), so Protect does not block it (INFERRED from the flags; the Protect check reads `flags.protect`).
4. Endure ignores future moves (READ `data/mods/gen4/moves.ts:435`: `!effect?.flags['futuremove']`).
5. Grudge ignores future moves (READ `data/moves.ts:7906`).

---

## 2. New engine state

Slot conditions are per side in singles, like `wish_counter` / `wish_amount` (READ `gpu_engine/state.py:84-85`, "slot condition; persists across switches"). Append:

| Leaf | Shape / dtype | Default | Meaning | Reset |
|---|---|---|---|---|
| `future_counter` | [B,2] int32 | 0 | `duration` of the `futuremove` condition on side s's slot (3 at set; the hit when the residual reaches 0) | not reset by switch or faint; cleared after the hit |
| `future_move` | [B,2] int32 | 0 | `futuresight` or `doomdesire` id (picks accuracy 90 or 85) | cleared with the counter |
| `future_damage` | [B,2] int32 | 0 | stored fixed damage | cleared with the counter |
| `future_source` | [B,2] int32 | -1 | `source` as a party index on the opposing side (kept for the comparator and for `target === source`, which cannot happen in singles) | cleared with the counter |

- **Chance.**
  - Use time: the user's existing damage roll `draws[s][5]` (crit forced off).
  - Hit time: `delayed_accuracy[target side]`, a new stream saved in `delayed_accuracy_draws` [B,2] for suspended residuals (`g01_multi_hit.md` 3.3).
  - When both sides hit in the same residual, the two order-11 events are speed-ordered with a tie bit from `residual_ties`.
- **Model inputs**: the per-side counter is public (`-start`, `-end`). The stored damage is hidden (GEN3-PLAN section 5, G5).

---

## 3. Rules the step must apply (W08)

1. **Use.** If `future_counter[target side] > 0`, the move fails. Otherwise set the counter to 3, the move id and the source, and store `future_damage = gen3_damage(...)`:
   - Special for Future Sight, Physical for Doom Desire, BP 80 or 120;
   - typeless (`typeless=True`, READ `gpu_engine/mechanics.py:40,85`);
   - `critical=False`, `screen` from G4, `burned` applying for Doom Desire;
   - `effectiveness 1/1`, `roll = 85 + draws[s][5]`.
2. **Residual, order 11.** After the order-10 list (`gpu_engine/residual_order.py`) and before Perish Song (order 12, READ `transition.py:3080`). Decrement the counter. At 0:
   - if the slot's mon is alive, roll accuracy (`delayed_accuracy < acc`);
   - on a hit, apply `future_damage` through the fixed-damage path (Substitute absorbs it; the path that Seismic Toss uses today; INFERRED);
   - then clear the leaves;
   - then the usual faint, replacement and win checks.
3. Nothing at switch or faint.

---

## 4. Engine files, in order

1. **M07-mod**: `gpu_engine/future_attack.py`. Table (move → category, BP, accuracy), `start`, `tick`, `hit`. Unit tests: two-turn delay, fixed damage independent of hit-time stats, accuracy at hit, no hit into an empty (fainted) slot.
2. **W08-M07-wire**:
   1. `gpu_engine/state.py`: append four leaves and `delayed_accuracy_draws`.
   2. `gpu_engine/transition.py`: `ChanceInputs.delayed_accuracy`, use site, order-11 residual, saved draws for suspended residuals.
   3. `gpu_engine/fidelity.py`, `v2e_regress.py` mirrors.
   4. `gpu_engine/move_proof_contract.py:1048`: add `futuremove` to `COMPARED_SLOT` and remove "Future Sight" from `NOT_COMPARED` (`:1028`). `move_proof._compare_full` mapping.
   5. Module lists, `ported/m07.json`.

---

## 5. Open questions

1. `trySpreadMoveHit` with fixed damage (`sim/battle-actions.ts`, not opened): does Substitute take it? Does Wonder Guard block a `???` move? Does the hit print `-miss` on a failed accuracy roll?
2. If the source has fainted or switched out, `data.source` is still passed. Does anything at hit time read the source's current state? I found nothing for Gen 3 beyond Infiltrator and Normalize (`gen >= 6`), but I did not read `trySpreadMoveHit`.
3. Does the residual at T+2 also run when that residual is suspended by a replacement? It follows the engine's existing suspended-residual mechanism (`pending_residual`, READ `state.py:77`). Confirm the order-11 event is inside the resumed block.
4. Does the engine's existing typeless path (`typeless=True`) also skip type effectiveness? `gen3_damage` applies `effectiveness_num/den` separately (READ `mechanics.py:86`), so the caller passes 1/1.
