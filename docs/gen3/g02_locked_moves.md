# G2: locked moves (Thrash family, Rollout family, Uproar, Bide)

Design note for M03-mod (wave 3) and W06-M03-wire (wave 7). Markings: see `README.md`. Leaf names are fixed by `g07_volatile_bits.md` section 1.2. Chance columns are fixed by `g01_multi_hit.md` section 3.3.

---

## 1. Simulator behaviour

### 1.1 Shared lock machinery
- **Request.** A volatile with `onLockMove` makes `getLockedMove()` return its move. Then `getMoves` offers only that slot (READ `sim/pokemon.ts:970-1003`). The comment says it "remove[s] all choice (no dynamax, switching, etc)" (READ `:965-969`), so the side is trapped as well (INFERRED from that comment; the engine treats `mustrecharge` the same way, READ `gpu_engine/state.py:210-215`).
- **PP.** While `getLockedMove()` is set, `runMove` deducts no PP (READ `sim/battle-actions.ts:336-347`).
- **Struggle.** If the locked turn falls back to Struggle, the residual drops the lock (Rollout `data/moves.ts:15421-15426`, Ice Ball `:9296-9301`, Uproar `:20248-20251`, READ).

### 1.2 Thrash family: `lockedmove`
| Move | Gen 3 view (READ) | BP / PP / target |
|---|---|---|
| Thrash | `data/mods/gen4/moves.ts:1431-1435` over `data/moves.ts:19380-19395` | 90 / 20 / randomNormal; `self.volatileStatus: 'lockedmove'` (`:19389-19391`) |
| Outrage | `data/mods/gen3/moves.ts:466-469` (BP 90) + `data/mods/gen4/moves.ts:999-1002` (PP 15) over `data/moves.ts:13087-13102` | 90 / 15 / randomNormal; same `self` (`:13096-13098`) |
| Petal Dance | `data/mods/gen3/moves.ts:474-477` (BP 70) + `data/mods/gen4/moves.ts:1026-1030` (PP 20) over `data/moves.ts:13296` | 70 / 20; same `self` (INFERRED: base entry not opened beyond its line) |

The `lockedmove` condition (READ `data/conditions.ts:253-286`; Gen 4 removes `onAfterMove`, READ `data/mods/gen4/conditions.ts:115-118`):
- `duration: 2`.
- `onStart`: `trueDuration = random(2,4)`, so 2 or 3.
- `onRestart`: if `trueDuration >= 2`, set `duration = 2`.
- `onResidual`: if the holder is asleep, delete the volatile with no confusion. Then `trueDuration--`.
- `onEnd`: if `trueDuration <= 1`, add confusion.

Trace (INFERRED from those lines):
- `self` effects apply only when the move hits.
- trueDuration 2: the move runs on turns T and T+1, then confusion at the T+1 residual.
- trueDuration 3: turns T, T+1 and T+2, then confusion.
- A miss or failure skips `self`, so there is no restart. The lock then ends at the next residual. Confusion follows only if `trueDuration` has already fallen to 1 or below.
- Gen 4 Protect: if the attacker is locked and `trueDuration >= 2`, Protect resets `duration = 2` (READ `data/mods/gen4/moves.ts:1045-1056`). Gen 3 inherits this.

### 1.3 Rollout family
| Move | Gen 3 view (READ) |
|---|---|
| Rollout | `data/moves.ts:15368-15427` |
| Ice Ball | `data/mods/gen7/moves.ts:468-471` (isNonstandard only) over `data/moves.ts:9241-9302` |

Both behave the same way:
- `onModifyMove`: if there is no volatile, the user is not asleep and a target exists, add the volatile (`duration: 1`, `hitCount = 0`).
- `basePowerCallback`:
  - BP = 30 × 2^`contactHitCount` when `hitCount > 0`.
  - Then, if not asleep: `hitCount++`, `contactHitCount++`, and `duration = 2` while `hitCount < 5`.
  - ×2 if the user has `defensecurl` (`:15372-15390`, `:9245-9263`).
- `rolloutstorage` is unreachable in Gen 3 (comment at `:15406-15407`).

Trace (INFERRED):
- Consecutive hits give BP 30, 60, 120, 240, 480 (×2 after Defense Curl).
- A miss means the callback never runs (accuracy comes first, READ `data/mods/gen3/scripts.ts:386-410`), so `duration` stays 1 and the lock ends at that residual.
- After the 5th hit there is no reset, so the lock ends.
- In Gen 3, `contactHitCount == hitCount` always (INFERRED: only gen7 Disguise / Ice Face desynchronise them).

### 1.4 Uproar
- Sources (READ): base `data/moves.ts:20217-20274`; Gen 5 flags `data/mods/gen5/moves.ts:943-946`; Gen 4 BP 50 and residual 10/11 `data/mods/gen4/moves.ts:1478-1490`; Gen 3 `durationCallback random(2,6)` `data/mods/gen3/moves.ts:643-651`.
- `self.volatileStatus: 'uproar'`.
- `onTryHit` wakes every sleeping active (`:20229-20237`).
- The condition:
  - `onLockMove: 'uproar'`;
  - `onAnySetStatus` blocks `slp` for every Pokemon (`:20260-20269`);
  - residual 10/11: drop the lock on Struggle, then print the upkeep message;
  - `duration` = 2..5.
- No `onRestart`, so re-adding on later turns does nothing (INFERRED: `addVolatile` on an existing volatile without `onRestart` changes nothing).

### 1.5 Bide
- Sources (READ): base `data/moves.ts:1264-1333`; Gen 4 `data/mods/gen4/moves.ts:103-151`; Gen 3 `data/mods/gen3/moves.ts:57-102`.
- Gen 3 values: accuracy 100, priority 0, and `onAfterSetStatus` removed (sleep and freeze do not cancel it, `:58-63`).
- `volatileStatus: 'bide'`, `duration: 3`, `onLockMove: 'bide'`.
- `beforeMoveCallback` returns true while the volatile exists. The middle turn therefore ends before PP deduction (READ `data/moves.ts:1276-1278`, `sim/battle-actions.ts:328-334`).
- `onDamage` (priority -101) adds each move damage to `totalDamage` and records `lastDamageSource` (`data/moves.ts:1286-1291`).
- Gen 3 `onBeforeMove` when `duration === 1` (`data/mods/gen3/moves.ts:64-100`):
  - It fails if `totalDamage` is 0 or there is no source.
  - If the source is inactive, it retargets at random (singles: the foe active).
  - It then calls `tryMoveHit` with a Physical Normal move: `damage = 2 × totalDamage`, accuracy 100, priority 0, **no `ignoreImmunity`**, so a Ghost is immune (INFERRED from the Gen 4 entry setting `ignoreImmunity: true` at `data/mods/gen4/moves.ts:140` and the Gen 3 entry omitting it).
  - Then it removes the volatile.
- `onMoveAborted` removes Bide (`data/moves.ts:1326-1328`).

---

## 2. New engine state

All per-mon, [B,2,6] int32, appended to `BattleState` (`gpu_engine/state.py`). Names are fixed in `g07_volatile_bits.md` 1.2.

| Leaf | Thrash family | Rollout / Ice Ball | Uproar | Bide |
|---|---|---|---|---|
| `locked_move` | move id | move id | move id | move id |
| `locked_counter` | `duration` (2/1) | `duration` (2/1) | `duration` (2..5 down to 1) | `duration` (3, 2, 1) |
| `locked_aux` | `trueDuration` | `hitCount` (0..5) | 0 | 0 |
| `bide_damage` | 0 | 0 | 0 | `totalDamage` |
| `bide_source` | -1 | -1 | -1 | opposing party index |

- **One lock per mon** (INFERRED: each lock comes from executing its own move, and a locked mon can only execute that move). The lock kind is a static `[M]` table in `locked_moves.py`.
- **Defense Curl**: bit `DEFENSE_CURL` (bit 11, `g07_volatile_bits.md`).
- **Reset at switch-out**: all five leaves are zeroed, `bide_source` set to -1, in `entry.depart` (READ `gpu_engine/entry.py:66`; `clearVolatile` empties volatiles, READ `sim/pokemon.ts:1557`).
- **Reset at faint**: the same, in the faint block (READ `transition.py:3137-3138` clears `charge_move` / `charge_counter` there; add these next to them).
- **Turn end**: decrement `locked_counter` in the residual at the simulator's position. When it reaches 0, run the end rule (confusion for the Thrash family when `locked_aux <= 1`) and zero the leaves. Positions:
  - lockedmove, rollout and iceball have **no `onResidualOrder`**, so they sort after every numbered handler. That is the same position as the engine's `mustrecharge` tick (READ comment `transition.py:3126-3132`).
  - Uproar is order 10 / subOrder 11. It goes into `gpu_engine/residual_order.py` as a new kind with a tie pair from `residual_ties` (READ `residual_order.py:30-40`; `g01_multi_hit.md` 3.3).
  - Bide has no residual handler. Its duration decrements in the unnumbered tail (INFERRED, as for lockedmove).
- **Baton Pass.** Baton Pass is a move, and a locked mon cannot select it, so the copy never meets a live lock (INFERRED). Leave the leaves out of `baton.py`.
- **Chance.**
  - `trueDuration` = 2 + (`draws[s][7] & 1`) on the start turn.
  - The end-of-lock confusion length = 2 + `draws[s][7]` of the last locked turn. A locked move has no other `[7]` consumer (INFERRED).
  - Uproar duration = 2 + `draws[s][7]`.
- **Model inputs** (GEN3-PLAN section 5): locked move and turns (the start is public, the length hidden), Rollout index (public), Bide stored damage (private).

---

## 3. Request mask

GEN3-PLAN says "`request_law.py`". The move mask actually lives in `state.usable_moves` / `state.legal_actions` (READ `gpu_engine/state.py:177-254`). `request_law.py` builds seat requests only (READ grep `request_law.py:23-86`). The wire batch extends `usable_moves` the way `charge_move` does (READ `state.py:194-199`):
- slots equal to `locked_move` only, ignoring PP, Disable, Choice and Encore;
- slot 0 if the move is no longer known.

It also extends `legal_actions` the way `charge` traps (READ `state.py:249-252`). Both functions are pinned modules (`state` and `request_law` are in `DOMAIN_MODULES`, READ `chance_consumers.py:62`).

---

## 4. Engine files, in order (W06)

1. `gpu_engine/state.py`: append the leaves; extend `usable_moves` and `legal_actions`.
2. `gpu_engine/locked_moves.py` (from M03-mod): the kind table, `start`, `continue`, `bp_multiplier` (Rollout, Defense Curl), `residual_tick`, `bide_accumulate`, `bide_release`.
3. `gpu_engine/transition.py`:
   - PP skip on locked turns;
   - `self` lock application after a hit;
   - the Bide middle turn ends before PP;
   - damage accumulation for Bide (every move-damage write on the holder);
   - Uproar's wake and sleep block (every sleep-setting site: `secondary`, `effects`, Yawn, Rest);
   - residual ticks;
   - faint clears.
4. `gpu_engine/entry.py` `depart`: the resets.
5. `gpu_engine/residual_order.py`: the Uproar kind.
6. `gpu_engine/move_proof_contract.py:1025-1048` / `move_proof.py`: map `lockedmove`, `rollout`, `iceball`, `uproar`, `bide` and `defensecurl`.
7. Module lists, ported fragment `m03.json`.

---

## 5. Open questions

1. A locked move whose target faints: Gen 3 `useMoveInner` gives `-notarget` (READ `data/mods/gen3/scripts.ts:255-266`). Does the lock continue or end? M03 must trace whether `self` runs.
2. Rest or Sleep Talk while Uproar is active: every sleep-setting path must consult the block. I listed the sites I know (INFERRED). M03 greps every `SLP` write.
3. Bide `onDamage` counts damage from any `Move` effect, including confusion self-hits? Confusion damage's effect type: not read.
4. Thrash's end-of-lock confusion uses `draws[s][7]` of the final locked turn, but confusion is added in the residual. If a replacement suspends that turn, the saved block (`residual_draws`, READ `state.py:78`) must carry it. Confirm the saved block includes column 7.
5. Petal Dance's base entry lines were not opened. M03 reads them.
