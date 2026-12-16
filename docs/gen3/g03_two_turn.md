# G3: two-turn and semi-invulnerable moves

Design note for M04-mod (wave 3) and W07-M04-wire (wave 8). Markings: see `README.md`.

---

## 1. Simulator behaviour

### 1.1 Shared charge machinery
Each member's `onTryMove` follows one pattern (READ: Fly `data/moves.ts:5912-5922`, Dig `:3600-3610`, Dive `:3765-3779`, Bounce `:1718-1728`, Skull Bash `:16639-16650`, Razor Wind `:14795-14805`, Sky Attack `:16665-16675`):
- If `attacker.removeVolatile(move.id)` succeeds, this is the release turn and the move proceeds.
- Otherwise:
  1. print `-prepare`;
  2. run the `ChargeMove` event (Power Herb only; it does not exist in Gen 3: INFERRED from the item's generation);
  3. add `twoturnmove`;
  4. return null, which ends the turn's move.

The `twoturnmove` condition (READ `data/conditions.ts:287-323`):
- `duration: 2`;
- `onStart` adds the move's own volatile (e.g. `fly`);
- `onEnd` removes it;
- `onLockMove` returns the move, so the next request offers only that move and the side is trapped (`sim/pokemon.ts:965-1000`, READ);
- `onMoveAborted` removes `twoturnmove`, so a full paralysis, sleep or similar on the release turn cancels the charge (INFERRED from the handler).

PP is paid on the charge turn only. The release turn is locked, so it deducts no PP (READ `sim/battle-actions.ts:336-347`).

Invulnerability is checked before accuracy for every targeted move (READ `data/mods/gen3/scripts.ts:322-327`), including accuracy-`true` moves. Field and side moves bypass it (`:306-320`).

### 1.2 Members

| Move | Gen 3 view (READ) | Values | Semi-invulnerable kind and exceptions |
|---|---|---|---|
| Fly | `data/mods/gen3/moves.ts:299-302` (BP 70) over `data/moves.ts:5900-5940` | acc 95, PP 15, target any | **air**: hit only by Gust, Twister, Sky Uppercut, Thunder (`:5925-5930`; Hurricane, Smack Down and Thousand Arrows do not exist in Gen 3). Gust and Twister ×2 via `onSourceModifyDamage` (`:5931-5935`) |
| Bounce | `data/mods/gen5/moves.ts:84-87` (flags) over `data/moves.ts:1706-1750` | BP 85, acc 85, PP 5; 30% par (`:1743-1746`) | **air**, same list (`:1731-1736`). Gust and Twister ×2 via **`onSourceBasePower`** (`:1737-1741`), a different stage from Fly |
| Dig | `data/mods/gen3/moves.ts:197-200` (BP 60) over `data/moves.ts:3588-3630` | acc 100, PP 10 | **ground**: hit only by Earthquake and Magnitude (`:3616-3621`), ×2 via `onSourceModifyDamage` (`:3622-3626`). Immune to sandstorm and hail damage (`onImmunity`, `:3613-3615`) |
| Dive | `data/mods/gen3/moves.ts:214-217` (BP 60) over `data/moves.ts:3753-3800` | acc 100, PP 10 | **water**: hit only by Surf and Whirlpool (`:3785-3790`), ×2 via `onSourceModifyDamage` (`:3791-3794`). Sand and hail immunity (`:3782-3784`). The Cramorant branch is unreachable in Gen 3 |
| Skull Bash | `data/mods/gen5/moves.ts:766-770` (BP 100, PP 15) over `data/moves.ts:16629-16654` | acc 100 | none; **Def +1 on the charge turn** (`:16644`) |
| Razor Wind | `data/mods/gen7/moves.ts:777-780` (isNonstandard only) over `data/moves.ts:14785-14810` | BP 80, acc 100, PP 10, `critRatio: 2`, target allAdjacentFoes | none |
| Sky Attack | `data/moves.ts:16655-16683` | BP 140, acc 90, PP 5, `critRatio: 2`, 30% flinch (`:16676-16679`) | none |
| Solar Beam | existing (`gpu_engine/solar_beam.py`) | skips the charge in sun (READ `solar_beam.py:30`) | none |

Stage of each ×2 in Gen 3 damage (READ `data/mods/gen3/scripts.ts:51-137`):
- `onSourceModifyDamage` (Fly, Dig, Dive) runs in the final `ModifyDamage` event (`:127`), after type effectiveness (INFERRED from the event name).
- `onSourceBasePower` (Bounce) multiplies base power before the formula (INFERRED from the event name).
- These give different rounding. The proof scenarios must cover Gust against Fly **and** against Bounce.

The hitting moves are already implemented or ported elsewhere:
- Gust, Twister (R1 adds its flinch), Thunder, Sky Uppercut, Earthquake, Surf (Gen 3 target allAdjacentFoes, READ `data/mods/gen3/moves.ts:618-621`): I did not check each for IMPL status.
- Whirlpool (R2) and Magnitude (M11c).

---

## 2. New engine state

**No new leaf.** Generalise the existing Solar Beam pair:
- `charge_move` [B,2,6] holds "selected Solar Beam hard lock" (READ `gpu_engine/state.py:57`).
- `charge_counter` [B,2,6] "includes charging turn's residual" (READ `:58`).

Their semantics already match `twoturnmove` (`duration 2`, decremented by the residual): `solar_beam.residual` (READ `gpu_engine/solar_beam.py:44-47`), with the request lock and trap (READ `state.py:194-199`, `:249-250`).

- **Semi-invulnerable kind** is a static `[M]` table on `charge_move` (0 none, 1 air, 2 ground, 3 water) in `two_turn.py`. No leaf is needed because the kind is a function of the move.
- **Resets** already exist:
  - faint: `transition.py:3137-3138` (READ);
  - Baton copy: `baton.py:38` (READ);
  - departure: `solar_beam.clear` / `depart` (INFERRED from `solar_beam.py:18-22`; the depart call site was not opened).
- **Model inputs**: charging move and kind, public through `-prepare` (GEN3-PLAN section 5, G3).

---

## 3. Rules the step must apply (W07)

1. **Charge start / release.** `two_turn.try_move` generalises `solar_beam.try_move` (READ `solar_beam.py:25-36`):
   - release when `charge_move == move`;
   - otherwise start: `charge_move = move`, `charge_counter = 2`, except Solar Beam in sun.
   - Skull Bash applies Def +1 at start (boost cap rules as existing self-boosts).
2. **Invulnerability gate.** Before the accuracy roll, a move whose target holds a nonzero kind misses, unless:
   - the move is in that kind's hit list (section 1.2), or
   - the attacker holds `LOCK_ON` on that target (open question 1).
   
   It prints `-miss`. The hit lists are static tables.
3. **Doubling.**
   - Fly and Dig/Dive pairs: final-stage ×2 (needs the final-stage multiplier that G7 also adds to `mechanics.gen3_damage`, READ `gpu_engine/mechanics.py:87`).
   - Bounce/Gust and Bounce/Twister: base power ×2.
4. **Weather immunity.** Dig and Dive holders take no sand or hail residual. The weather residual reads the kind.
5. **Abort.** Wherever the step aborts a move (sleep, freeze, full paralysis, confusion self-hit, flinch, Truant, Taunt, Disable), it clears `charge_move` / `charge_counter` if the aborted move is the charge release (`onMoveAborted`).
6. **Secondaries.** Bounce's 30% par uses `secondary[s]`. Sky Attack's 30% flinch uses `secondary[s]` (R1's flinch path). Razor Wind and Sky Attack are already high-crit (READ `gpu_engine/critical.py:13-15`).

---

## 4. Engine files, in order

1. **M04-mod**: `gpu_engine/two_turn.py` (kind table, hit lists, doubling stage table, `try_move`, `invulnerable`). Unit tests for each table against section 1.2.
2. **W07-M04-wire**, in this order:
   1. `gpu_engine/solar_beam.py`: delegate to `two_turn` or keep it and add a parallel path. The batch decides; Solar Beam's trajectories must stay identical.
   2. `gpu_engine/state.py`: no field changes; check the `usable_moves` charge branch still holds.
   3. `gpu_engine/transition.py`: try-move site, invulnerability gate, damage stage, weather residual immunity, abort clears.
   4. `gpu_engine/move_proof_contract.py` / `move_proof.py`: two-turn charge volatiles leave `NOT_COMPARED` (READ `move_proof_contract.py:1030-1031`). `filler_allowed` refuses charge moves (READ `:1067`) and must allow them once compared.
   5. Module lists, `ported/m04.json`.
   6. Retire the PARTIAL status of Razor Wind and Sky Attack (GEN3-PLAN section 3.3 counts).

---

## 5. Open questions

1. Lock-On against a semi-invulnerable target: `onSourceInvulnerability` returns 0 (READ `data/moves.ts:10420-10423`). The Gen 3 check is `hitResult === false` (READ `data/mods/gen3/scripts.ts:322-323`). If `runEvent` returns 0 and 0 is not `=== false`, Lock-On hits through Fly/Dig/Dive. I did not read `runEvent`'s return handling. M04 and M09a must settle it with a simulator scenario.
2. A two-turn move called by Metronome or Sleep Talk: Sleep Talk excludes charge moves (READ `data/mods/gen3/moves.ts:565`). For Metronome, `twoturnmove.onStart` handles called moves with a random target (READ `data/conditions.ts:299-308`). G10 must decide how `charge_move` records a called move the user does not know. `state.py:197-198` already maps an unknown charge to slot 0 (READ).
3. Does Dig/Dive's sand and hail immunity also cover the user while charging Solar Beam? No: only the `dig` / `dive` volatiles carry `onImmunity` (INFERRED).
4. Whether Gust and Twister are implemented today (they are needed for the Fly proof): not checked.
