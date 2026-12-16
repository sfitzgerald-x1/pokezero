# G4: side conditions (Reflect, Light Screen, Safeguard, Mist) and Brick Break

Design note for M05-mod (wave 2) and W04-M05-wire (wave 5). This batch retires B00's Brick Break conditional (GEN3-PLAN section 4). Markings: see `README.md`.

---

## 1. Simulator behaviour

| Member | Gen 3 view (READ) | Behaviour |
|---|---|---|
| Reflect | `data/mods/gen4/moves.ts:1126-1143` over `data/moves.ts:14847-14887` | `sideCondition: 'reflect'`, `duration: 5` (Light Clay does not exist in Gen 3). Gen 4 replaces `onAnyModifyDamage` with `onAnyModifyDamagePhase1`: if `target !== source`, the target is on the screen's side, `getCategory(move) === 'Physical'`, the hit is not a crit and does not infiltrate, then ×0.5 in singles (×2/3 with allies). Side residual order 1, no subOrder |
| Light Screen | `data/mods/gen4/moves.ts:745-762` over `data/moves.ts:10322-10361` | The same for `'Special'`. Side residual order 2 |
| Safeguard | `data/mods/gen4/moves.ts:1174-1181` over `data/moves.ts:15579-15633` | `duration: 5` (Persistent does not exist in Gen 3). `onSetStatus`: returns null (blocks) when there are an effect and a source, the effect is not `yawn`, and `target !== source`. A message prints only for Synchronize or a non-secondary move (`:15598-15609`). `onTryAddVolatile`: blocks `confusion` and `yawn` when `target !== source` (`:15610-15617`). Side residual order 4 |
| Mist | `data/mods/gen4/moves.ts:934-941` over `data/moves.ts:12081-12122` | `duration: 5`. `onTryBoost`: when there is a source and `target !== source`, deletes every negative stage. A message prints only for non-secondary effects (`:12093-12108`). Side residual order 3 |
| Brick Break | `data/mods/gen3/moves.ts:107-115` over `data/moves.ts:1825-1843` | `onTryHit`: removes `reflect` and `lightscreen` from `source.side.foe`. Gen 3 replaces the base handler, which also removed Aurora Veil. BP 75, Fighting |

Consequences (INFERRED from the cited lines):
1. **Screens act in Gen 3's ModifyDamagePhase1**, after burn and before weather (READ `data/mods/gen3/scripts.ts:58-76`). Crits ignore them (Gen 4 `:752`, `:1133`). Fixed-damage moves do not run `modifyDamage`, so screens do not affect them. A confusion self-hit has `target === source`, so it is unaffected. Category is Gen 3's type-based category, and Hidden Power's comes from its type (READ `data/mods/gen3/moves.ts:348-356`).
2. **Duration 5 including the setting turn.** Counter 5 at set, −1 at each side residual, removed at 0 (INFERRED from `duration` semantics; the engine's other counters follow the same rule, READ `gpu_engine/state.py:96-99`).
3. **Re-use while active fails.** None of the four defines `onSideRestart`, so `addSideCondition` returns false (INFERRED; not read in `sim/side.ts`).
4. **Safeguard** blocks every major status a foe causes: primary status moves, secondaries (silently), and contact-ability statuses, where the attacker is the target and the defender the source (INFERRED from `target !== source`). It also blocks foe-caused confusion (Swagger and Flatter still raise the stat) and the Yawn volatile. It does **not** block a holder's self-caused confusion (the Thrash family's end, G2) or Rest. It does not block the sleep that a Yawn applied before Safeguard was set later causes (`effect.id === 'yawn'` returns early).
5. **Mist** blocks every foe-caused drop: primary (Growl and the like), secondary (Acid and the like, silently), Memento, Tickle, Intimidate (an ability effect with a source; INFERRED). It does not block self-drops (Overheat, Superpower-like effects, non-Ghost Curse's Spe −1), where `target === source`.
6. **Brick Break order.** TryHit runs only after the accuracy roll passes and **before** the natural-immunity check (READ `data/mods/gen3/scripts.ts:390-401`). So:
   - a hit against a Ghost still shatters screens, then prints `-immune`;
   - a miss or a semi-invulnerable target (Invulnerability, `:322-327`) does not shatter them;
   - the removal comes before damage, so Brick Break's own hit is not halved.

---

## 2. New engine state

Side-owned, like `spikes` (READ `gpu_engine/state.py:83`). Append to `BattleState`:

| Leaf | Shape / dtype | Default | Meaning | Reset |
|---|---|---|---|---|
| `reflect_counter` | [B,2] int32 | 0 | Reflect turns left on side s | only by expiry or Brick Break; **not** by switching or fainting (side conditions persist) |
| `light_screen_counter` | [B,2] int32 | 0 | Light Screen turns left | the same |
| `safeguard_counter` | [B,2] int32 | 0 | Safeguard turns left | expiry only |
| `mist_counter` | [B,2] int32 | 0 | Mist turns left | expiry only |

- No chance stream.
- The side residuals of the two sides share an order. They differ only in message order: the decrement is independent per side (INFERRED). So no tie draw is needed for state.
- Model inputs: per-side flags and turns, public through `-sidestart` / `-sideend` (GEN3-PLAN section 5, G4).

---

## 3. Rules the step must apply (W04)

1. **Set** at move dispatch: counter = 5 if it is 0, else the move fails.
2. **Damage.** `mechanics.gen3_damage` already has an unused `screen` argument, composed with the Phase1 chain and skipped on crits (READ `gpu_engine/mechanics.py:44`, `:69-78`). No caller passes it today (READ: grep `screen=` finds only the definition). Pass `screen = (physical & reflect_counter[foe] > 0) | (~physical & light_screen_counter[foe] > 0)` at every `gen3_damage` call. That includes the second hit (`transition.py:1428-1467`, READ) and the future multi-hit loop (G1).
3. **Status gate.** Every site that sets a major status on a mon from the opposing side checks `safeguard_counter[target side] > 0`:
   - `effects` primary status;
   - `secondary` secondaries;
   - contact abilities (Static, Poison Point, Flame Body, Effect Spore);
   - Tri Attack (G1);
   - Synchronize, if present.
   The site list is INFERRED; W04 must grep every status write.
4. **Confusion and Yawn gate.** The same check at every foe-caused confusion and Yawn start.
5. **Boost gate.** Every foe-caused negative stage change checks `mist_counter[target side] > 0` and drops only the negative entries:
   - `effects.TARGET_BOOSTS`;
   - `secondary.TARGET_DROPS` / `SPEED_DROP_MOVES` / `spd_drop`;
   - Intimidate in `entry.py`;
   - Memento (G7) and Tickle.
6. **Brick Break.** After the accuracy pass and before the immunity outcome, zero the foe's `reflect_counter` and `light_screen_counter`. Then compute damage.
7. **Residual.** Decrement side counters at side-residual orders 1 (Reflect), 2 (Light Screen), 3 (Mist), 4 (Safeguard). That is before the order-10 list and before Wish (order 7, READ `data/mods/gen4/moves.ts:1518-1525`).

---

## 4. Engine files, in order

1. **M05-mod**: `gpu_engine/side_conditions.py`. Table (which moves set which condition, Brick Break), `set_condition`, `screen_flag`, `status_blocked`, `boosts_after_mist`, `residual_tick`. Unit tests: 5-turn counters, ×0.5 through `gen3_damage(screen=True)`, the crit bypass, Brick Break removal.
2. **W04-M05-wire**:
   1. `gpu_engine/state.py`: append the four leaves.
   2. `gpu_engine/transition.py`: set site, every `gen3_damage` call, status / confusion / boost gates, Brick Break hook, residual.
   3. `gpu_engine/entry.py`: the Intimidate gate.
   4. `gpu_engine/move_proof_contract.py:1047`: add `reflect`, `lightscreen`, `safeguard`, `mist` to `COMPARED_SIDE` and remove them from `NOT_COMPARED` (`:1028`, READ). `move_proof._compare_full` gets the side-leaf mapping.
   5. Module lists, `ported/m05.json` with `retires: ["B00:brickbreak"]`.

---

## 5. Open questions

1. Does a second Reflect fail, or refresh? I inferred "fails" because there is no `onSideRestart`. I did not read `addSideCondition` (`sim/side.ts`).
2. `this.effectState.target.hasAlly(target)` for a side condition: I assumed `effectState.target` is the side, so `hasAlly` means "is on this side". I did not read `Side.hasAlly`.
3. Safeguard and the Yawn-caused sleep: `effect.id === 'yawn'` returns before the block (READ `data/moves.ts:15600`). The Yawn volatile itself is blocked at application. A Yawn already pending when Safeguard goes up still puts the target to sleep (INFERRED). A proof scenario should cover it.
4. Whether Mist blocks Intimidate: INFERRED from `onTryBoost` having a source and `target !== source`. Confirm against the simulator.
