# G14: crit-ratio representation (Focus Energy, Scope Lens, Lucky Punch, Stick)

Design note for W18-F-CRIT. It retires B00's Stick conditional. Markings: see `README.md`.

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
- The species check uses the **current** species (`user.species`), so it follows Transform (INFERRED from `species` being the transformed species object).
- Focus Energy is not cleared by Gen 3 Haze (READ `data/mods/gen3/moves.ts:339-347`). Transform does not copy it in Gen 3 (READ `sim/pokemon.ts:1352`). Its bit and Baton rule: `g07_volatile_bits.md` bit 9.

---

## 2. The engine today

- `critical.py` draws from `draws[s][4]` with bound 16. The thresholds are `CRIT_THRESHOLD = (0,1,2,4,5,8)`, so ratio 4 is read as 5/16, not 1/3. The exact-chance planners refuse it (`CRIT_RATIO_UNREPRESENTABLE`) (READ `gpu_engine/critical.py:16-21`).
- Represented today: high-crit moves (`:13-15`) and Stick (`:27-30`, `:41-47`).
- The second hit uses `effect[s][0]`, also bound 16 (READ `transition.py:1430-1433`).

---

## 3. Representation decision

**Recommendation: keep the [0,16) columns for ratios 1, 2, 3 and 5. Add an appended stream `crit_third` [B,2,6], bound 3, salt 3605551 (`g01_multi_hit.md` 3.3), and use it only when the ratio is 4. Then `crit = (ratio == 4) ? (crit_third[s][hit] == 0) : (roll16 < CRIT_THRESHOLD[ratio])`.**

Why:
- Every trajectory that never reaches ratio 4 stays bit-identical. Today that is all of them, because no pool reaches ratio 4 (READ `critical.py:18-20`). Widening `draws[s][4]` to bound 48 (the lcm of 16, 8, 4, 3 and 2; GEN3-PLAN F-CRIT) would change every existing crit trajectory, the CUDA chance kernel and every exact-chance enumeration.
- Each crit event still reads exactly one uniform draw, so the probability is exact: 1/3 for ratio 4 and k/16 otherwise (INFERRED).
- The `crit_third` index is the hit index: 0 for the single or first hit, 1 for the second hit, 2..5 for multi-hit hits 3..6 (G1). That covers Beat Up's maximum of 6 (READ `data/mods/gen3/moves.ts:37-38`).

Exact-chance planners must add `crit_third` as a coordinate that is live only when ratio == 4. They currently refuse ratio 4, so this is a strict widening.

---

## 4. New engine state

- Bit `FOCUS_ENERGY` (bit 9, `g07_volatile_bits.md`): set by Focus Energy (fails if already set; there is no `onRestart`, INFERRED) and by Lansat (I3). Cleared on switch-out and faint. Copied by Baton Pass.
- `CriticalTable` appended columns: `scope_lens [I]`, `lucky_punch [I]`, `chansey [S]`, the same shape as `stick` / `farfetchd` (READ `critical.py:24-30`). `ratio(...)` gains `focus_energy: bool` and uses the attacker's current item and species. For a transformed attacker, use `transform_species` in place of `species` (READ `state.py:104-105`).
- No other leaf.

---

## 5. Engine files, in order (W18)

1. `gpu_engine/critical.py`:
   - appended columns;
   - `ratio(...)` with Focus Energy, Scope Lens and Lucky Punch;
   - `is_critical(..., third_roll)` choosing between the two draws;
   - remove the 5/16 approximation, with `CRIT_THRESHOLD[4]` unused.
2. `gpu_engine/state.py`: nothing beyond the bit constant, if the constant lives there.
3. `gpu_engine/transition.py`:
   - `ChanceInputs.crit_third`;
   - every `crits.is_critical` call (`:1401`, `:1432`, and G1's loop);
   - the Focus Energy set site;
   - Baton mask (`baton.py:42`), faint clear, depart.
4. `fidelity.py` / `v2e_regress.py` mirrors; exact-chance planners (`chance_consumers.py`, `phase_d_chance.py`, `conditional_law.py`), which are pinned.
5. `move_proof_contract.py`: map `focusenergy`.
6. `ported/fcrit.json` with `retires: ["B00:stick"]`.
7. `src/pokezero/damage_calc.py`: its `HIGH_CRIT` lacks Razor Wind (GEN3-PLAN section 1 note f). Say whether it changes.

---

## 6. Open questions

1. Lucky Punch's check is `species.name === 'Chansey'`, while Stick's is `species.id === 'farfetchd'`. With Transform, `species` is the donor's. Confirm `user.species` is the transformed species object in Gen 3 `transformInto`.
2. Does `ModifyCritRatio` from Focus Energy apply to a move called by Metronome or Sleep Talk? Yes, as a volatile handler (INFERRED). No special case is expected.
3. The planners' `CRIT_RATIO_UNREPRESENTABLE` refusal (READ `critical.py:19`): W18 must find and retire every site that raises it. I did not grep for them.
