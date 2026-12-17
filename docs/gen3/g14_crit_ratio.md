# G14: crit-ratio representation (Focus Energy, Scope Lens, Lucky Punch, Stick)

Design note for W18-F-CRIT. It retires B00's Stick conditional. Markings: see `README.md`. *(eighth pass)* W18's binding rules are `WIRE-RULINGS.md` section "W18" (the module reviewer's AMEND ruling on proposal H, with G8). Where this note disagrees, that section governs; the amendments are applied below and tagged *(eighth pass)*. W18 retires **both** `B00:stick` and `B00:trick`.

---

## 1. Simulator behaviour

- **Crit chance (Gen ≤ 5)** (READ `sim/battle-actions.ts:1681-1705`):
  1. `critRatio = runEvent('ModifyCritRatio', ..., move.critRatio)`;
  2. clamp the ratio to 0..5;
  3. crit with `randomChance(1, [0,16,8,4,3,2][ratio])`;
  4. then the `CriticalHit` event (Battle Armor, Shell Armor).
  
  The default `move.critRatio` is 1 (READ `sim/dex-moves.ts:486`).
- **Gen 3 sources of ratio:**

  | Source | Gen 3 view (READ) | +ratio |
  |---|---|---|
  | High-crit move | `critRatio: 2` in move data (e.g. Razor Wind `data/moves.ts:14806`, Sky Attack `:16664`) | base 2 |
  | Focus Energy | `data/moves.ts:5977-6006`, `onModifyCritRatio` | +2 |
  | Scope Lens | `data/items.ts:5580-5590` | +1 |
  | Lucky Punch | `data/mods/gen4/items.ts:279-286`, when `user.species.name === 'Chansey'` | +2 |
  | Stick | `data/mods/gen4/items.ts:431-438`, when `user.species.id === 'farfetchd'` | +2 |

- **Reachable ratios** (INFERRED from the table): 1 to 5. Examples:
  - ratio 4 (1/3) comes from Stick + a high-crit move, Focus Energy + a high-crit move, Focus Energy + Scope Lens + a normal move, or Lucky Punch + a high-crit move;
  - ratio 5 (1/2) comes from Focus Energy + Scope Lens + a high-crit move, among others.
  - *(eighth pass; corrected example)* **Scope Lens alone plus a high-crit move is ratio 3 (1/4), not 4** (high-crit base 2, +1). A ratio-4 example must add Focus Energy, Lucky Punch or Stick, as above. (The module reviewer corrected proposal H's G8 example, which had called this combination ratio 4.)
- The species check uses the **current** species (`user.species`), so it follows Transform (INFERRED from `species` being the transformed species object).
- Focus Energy is not cleared by Gen 3 Haze (READ `data/mods/gen3/moves.ts:339-347`). Transform does not copy it in Gen 3 (READ `sim/pokemon.ts:1352`). Its bit and Baton rule: `g07_volatile_bits.md` bit 9.
- *(eighth pass; module reviewer, [NV] here)* Focus Energy targets **`self`**: it follows the ordinary `tryMoveHit` after Try (`data/mods/gen3/scripts.ts:306-322`), and accuracy `true` means **no accuracy draw**.
- *(eighth pass; module reviewer, [NV] here)* **One actual crit roll per eligible hit**, even when Battle Armor / Shell Armor then vetoes it. **No crit roll** for a fixed callback, an OHKO move, a zero / null BP return, a `willCrit` override or a stopped hit.
- *(eighth pass; module reviewer)* **Beat Up:** the executing attacker supplies the item, species and Focus Energy on each eligible hit, not the contributing teammate (`data/mods/gen3/moves.ts:31-55`).

---

## 2. The engine today

- `critical.py` draws from `draws[s][4]` with bound 16. The thresholds are `CRIT_THRESHOLD = (0,1,2,4,5,8)`, so ratio 4 is read as 5/16, not 1/3. The exact-chance planners refuse it (`CRIT_RATIO_UNREPRESENTABLE`) (READ `gpu_engine/critical.py:16-21`). *(eighth pass)* **The 5/16 approximation is replaced everywhere, including the simulator adapter** (`chance_hooks.cjs:301-305`, module reviewer's citation), not just the two planners.
- *(eighth pass; module reviewer's citations)* The switch-time Pursuit interception (`pursuit.py:81-83`) and its two device re-derivations (`transition.py:824-826,839-841`) pass no item or species today (the `None` = no-Stick shortcut). That shortcut cannot be retained once W18 lands (section 5).
- Represented today: high-crit moves (`:13-15`) and Stick (`:27-30`, `:41-47`).
- The second hit uses `effect[s][0]`, also bound 16 (READ `transition.py:1430-1433`).

---

## 3. Representation decision

**Recommendation: keep the [0,16) columns for ratios 1, 2, 3 and 5. Add an appended stream `crit_third` [B,2,6], bound 3, salt 3605551 (`g01_multi_hit.md` 3.3), and use it only when the ratio is 4. Then `crit = (ratio == 4) ? (crit_third[s][hit] == 0) : (roll16 < CRIT_THRESHOLD[ratio])`.**

*(eighth pass)* **Accepted by the module reviewer, with G8:** `crit_third` gets the mandatory saved copy `crit_third_draws [B,2,6] int32` (saved on suspension, preserved through replacement / hazard chains, restored before resumed execution); ratio 4 reads `crit_third[actor, hit−1] == 0`; both planners and conditional-law replay use the saved draw or refuse (binding text in `WIRE-RULINGS.md` W18; subject to the reviewer's wire-chance review).

Why:
- ~~Every trajectory that never reaches ratio 4 stays bit-identical. Today that is all of them, because no pool reaches ratio 4 (READ `critical.py:18-20`).~~ *(eighth pass; narrowed by the module reviewer)* **Previously admitted trajectories with unchanged resolved crit ratio and no corrected dispatch defect retain their original draw coordinates and results.** New Scope Lens and Focus Energy intentionally change ratios other than 4 too, and the corrected Pursuit sites change the ratio a Stick or Focus Energy holder resolves there. Widening `draws[s][4]` to bound 48 (the lcm of 16, 8, 4, 3 and 2; GEN3-PLAN F-CRIT) would change every existing crit trajectory, the CUDA chance kernel and every exact-chance enumeration.
- Each crit event still reads exactly one uniform draw, so the probability is exact: 1/3 for ratio 4 and k/16 otherwise (INFERRED).
- The `crit_third` index is the hit index: 0 for the single or first hit, 1 for the second hit, 2..5 for multi-hit hits 3..6 (G1). That covers Beat Up's maximum of 6 (READ `data/mods/gen3/moves.ts:37-38`).

Exact-chance planners must add `crit_third` as a coordinate that is live only when ratio == 4. They currently refuse ratio 4, so this is a strict widening. *(eighth pass)* **They must emit cuts for every reachable ratio at each hit index, including later hits**, not merely a new hit-one `<8` cut (module reviewer).

---

## 4. New engine state

- Bit `FOCUS_ENERGY` (bit 9, `g07_volatile_bits.md`): set by Focus Energy (fails if already set; there is no `onRestart`, INFERRED) and by Lansat (I3). Cleared on switch-out and faint. Copied by Baton Pass.
- `CriticalTable` appended columns: `scope_lens [I]`, `lucky_punch [I]`, `chansey [S]`, the same shape as `stick` / `farfetchd` (READ `critical.py:24-30`). `ratio(...)` gains `focus_energy: bool` and uses the attacker's current item and species. For a transformed attacker, use `transform_species` in place of `species` (READ `state.py:104-105`).
- ~~No other leaf.~~ *(eighth pass, G8)* One other leaf: the saved `crit_third_draws [B,2,6] int32` (section 3).

---

## 5. Engine files, in order (W18)

1. `gpu_engine/critical.py`:
   - appended columns;
   - `ratio(...)` with Focus Energy, Scope Lens and Lucky Punch;
   - `is_critical(..., third_roll)` choosing between the two draws;
   - remove the 5/16 approximation, with `CRIT_THRESHOLD[4]` unused.
2. `gpu_engine/state.py`: nothing beyond the bit constant, if the constant lives there.
3. `gpu_engine/transition.py`:
   - `ChanceInputs.crit_third`; *(eighth pass)* the saved `crit_third_draws` (save on suspension, restore before resumed execution);
   - every `crits.is_critical` call (`:1401`, `:1432`, and G1's loop);
   - *(eighth pass)* **all three Pursuit sites use the full ratio**: prefer computing the crit once in `pursuit.intercept` and returning the resolved result to both device consumers; otherwise all three use the identical pre-interception state, item, effective species, Focus Energy, target ability and roll (`pursuit.py:81-83`, `transition.py:824-826,839-841`);
   - *(eighth pass)* **W17's failed-kick `getDamage`** (`data/mods/gen3/moves.ts:360-364,375-379`) uses the same crit function;
   - the Focus Energy set site;
   - Baton mask (`baton.py:42`), faint clear, depart.
4. `fidelity.py` / `v2e_regress.py` mirrors; exact-chance planners (`chance_consumers.py`, `phase_d_chance.py`, `conditional_law.py`), which are pinned. *(eighth pass)* Also the simulator adapter `chance_hooks.cjs:301-305` (the 5/16 approximation). The CUDA chance-kernel gap gains `crit_third`.
5. `move_proof_contract.py`: map `focusenergy`.
6. `ported/fcrit.json` with `retires: ["B00:stick"]` *(eighth pass: and `"B00:trick"`)*.
7. `src/pokezero/damage_calc.py`: its `HIGH_CRIT` lacks Razor Wind (GEN3-PLAN section 1 note f). Say whether it changes. *(eighth pass)* The module reviewer confirms `damage_calc.py:77-78` omits Razor Wind: correct any enabled mirror claiming those crit probabilities, or explicitly retain its unsupported boundary.
8. *(eighth pass)* **Public consequences:** preserve the public Focus Energy start and the silent Baton transfer; no automatic Scope Lens, Lucky Punch or Stick reveal from a crit; audit the actual model-facing fields and live-world reconstruction (`device_set_posterior.py:465`, `device_set_posterior_out.py:176` condition damage on the observed crit; no crit-frequency likelihood was found there).

---

## 6. Open questions

1. Lucky Punch's check is `species.name === 'Chansey'`, while Stick's is `species.id === 'farfetchd'`. With Transform, `species` is the donor's. Confirm `user.species` is the transformed species object in Gen 3 `transformInto`.
2. Does `ModifyCritRatio` from Focus Energy apply to a move called by Metronome or Sleep Talk? Yes, as a volatile handler (INFERRED). No special case is expected. *(eighth pass)* Separately, **Focus Energy as the called move:** Sleep Talk is already admitted (`b00_baseline.json:151`, module reviewer), and Focus Energy lacks `nosleeptalk` and `charge`. W18 wires and proves successful called Focus Energy and the zero-PP nonexecution case, or explicitly refuses the combination until W25. Other unadmitted callers remain refused.
3. The planners' `CRIT_RATIO_UNREPRESENTABLE` refusal (READ `critical.py:19`): W18 must find and retire every site that raises it. I did not grep for them.
