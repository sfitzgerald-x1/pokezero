# G2: locked moves (Thrash family, Rollout family, Uproar, Bide)

Design note for M03-mod (wave 3), amended by M03-amend, and for W06-M03-wire (wave 7). Markings: see `README.md`. Leaf names come from `g07_volatile_bits.md` section 1.2. This amendment changes their shapes and adds two leaves; those changes are marked **NEEDS ALLOCATION IN g07**. Chance columns are fixed by `g01_multi_hit.md` section 3.3. One new draw is proposed and marked **NEEDS ALLOCATION IN g01**.

---

## 1. Simulator behaviour

### 1.1 Shared lock machinery
- **Request.** A volatile with `onLockMove` makes `getLockedMove()` return its move. Then `getMoves` offers only the **first** slot with that id, or the move by name if it is not in the moveset (READ `sim/pokemon.ts:994-1005`: the loop returns on the first match). The comment says it "remove[s] all choice (no dynamax, switching, etc)" (READ `:965-969`), and `getMoveRequestData` sets `trapped = true` (READ `:1105-1108`). The queued action carries the locked id itself (READ `sim/side.ts:683-698`).
- **PP.** While `getLockedMove()` is set, `runMove` deducts no PP, whatever move actually runs (READ `sim/battle-actions.ts:336-347`).
- **Struggle.** If the locked turn falls back to Struggle, the residual drops the lock (READ: Rollout `data/moves.ts:15421-15426`, Ice Ball `:9296-9301`, Uproar `:20248-20251`).

### 1.1a Concurrent lock volatiles (M03-amend item 1)
The earlier "one lock per mon" assumption was wrong. Showdown keys volatiles independently. `lockedmove`, `rollout`, `iceball`, `uproar` and `bide` are five separate keys, and `addVolatile` writes only its own key (READ `sim/pokemon.ts:2006-2031`). Here is a reachable sequence, verified line by line:
1. Metronome calls Uproar, and Uproar's `self` adds `uproar` (READ `data/moves.ts:20226-20228`). Metronome is `lastMove`, because `moveUsed` records the runMove move (READ `sim/pokemon.ts:925-935`).
2. The slower foe uses Encore. Gen 3 Encore fails only on `failencore`, a missing slot or 0 PP (READ `data/mods/gen4/moves.ts:405-411`). Gen 3 Metronome's flags have no `failencore` (READ `data/mods/gen4/moves.ts:859-861`). So Encore locks Metronome.
3. Next turn, `LockMove` returns `uproar`. Encore's `onOverrideAction` turns the forced Uproar back into Metronome (READ `data/moves.ts:4760-4762`; `sim/battle-actions.ts:284-292`). No PP is paid (1.1).
4. Metronome calls Rollout, which adds `rollout` in onModifyMove (READ `data/moves.ts:15396-15398`), or Thrash, which adds `lockedmove` through `self` (READ `:19389-19391`). Both carry the `metronome` flag (READ `:15395`, `:19388`; Uproar `data/mods/gen5/moves.ts:945`). The `uproar` volatile is not removed.

Ice Ball and Rollout are also separate keys (READ `data/moves.ts:9271-9272` vs `:15397-15398`), so they can coexist. Bide, with the `metronome` flag (READ `data/moves.ts:1273`), can be called the same way.

**Which lock decides the forced move.**
- `getLockedMove()` is `priorityEvent('LockMove')` (READ `sim/pokemon.ts:970-973`), that is, `runEvent` with `fastExit` (READ `sim/battle.ts:960-965`).
- Its handlers are sorted with `compareRedirectOrder` (READ `sim/battle.ts:808-809`). That sort compares priority, then the holder's speed, then an ability-only term (READ `:428-434`). No `onLockMovePriority` exists anywhere in `data/` (READ grep). All handlers sit on the same holder, so every comparison ties.
- The sort is stable (INFERRED: JavaScript `Array.prototype.sort` is stable). So handlers keep `findPokemonEventHandlers` order, which walks `pokemon.volatiles` in key insertion order (READ `sim/battle.ts:1131-1140`). A new key is appended (READ `sim/pokemon.ts:2022`).
- The first handler that returns a value ends the event (READ `sim/battle.ts:929-937`).

**Rule:** the oldest present LockMove volatile decides. Besides the five here, `twoturnmove` (READ `data/conditions.ts:317-319`) and `mustrecharge` (READ `:377`) answer LockMove too. The engine keeps those as `charge_move` / `recharge_counter`.

Further consequences, all INFERRED from the lines above:
- An Uproar older than a later lockedmove keeps forcing Uproar (or the Encore override) until the Uproar ends. After that the lockedmove decides (test `test_encore_metronome_concurrent_lock_counterexample`).
- The Thrash family's Protect reset reads `source.volatiles['lockedmove']` only (READ `data/mods/gen4/moves.ts:1048-1054`). So it applies even when another lock decides the move.
- lockedmove's `onRestart` does not change `effectState.move` (READ `data/conditions.ts:264-272`). A called Outrage restarts a Thrash lock, and LockMove still returns Thrash.
- Bide's `onBeforeMove` sits on the volatile, so it runs for whatever move the holder is about to run (an overridden Metronome included). `beforeMoveCallback` belongs to the Bide move only (READ `data/moves.ts:1276-1278`), so a charging turn does not stop Metronome.
- Several unnumbered residual handlers on one holder tie exactly, and `speedSort` shuffles ties (READ `sim/battle.ts:444-472, 522`). Each handler touches only its own volatile, so the resulting state does not depend on the order. Only the log order and the simulator's PRNG consumption do.
- **Baton Pass.** None of the five conditions has `noCopy` (READ `data/conditions.ts:253-286`; `data/moves.ts:15414-15427, 9289-9302, 20238-20270, 1279-1332`), and `copyVolatileFrom` copies every non-`noCopy` volatile in key order (READ `sim/pokemon.ts:1267-1274`). Baton Pass has the `metronome` flag (READ `data/moves.ts:1100`). So an Encore-overridden Metronome that calls Baton Pass while locked hands the whole lock to the replacement. Encore itself is `noCopy` (READ `data/moves.ts:4742`). This supersedes the earlier "a locked mon cannot select Baton Pass" (INFERRED reachable; this is not a reviewer contract and is flagged for the reviewer).

### 1.2 Thrash family: `lockedmove`
| Move | Gen 3 view (READ) | BP / PP / target |
|---|---|---|
| Thrash | `data/mods/gen4/moves.ts:1431-1435` over `data/moves.ts:19380-19395` | 90 / 20 / randomNormal; `self.volatileStatus: 'lockedmove'` (`:19389-19391`) |
| Outrage | `data/mods/gen3/moves.ts:466-469` (BP 90) + `data/mods/gen4/moves.ts:999-1002` (PP 15) over `data/moves.ts:13087-13102` | 90 / 15 / randomNormal; same `self` (`:13096-13098`) |
| Petal Dance | `data/mods/gen3/moves.ts:474-477` (BP 70) + `data/mods/gen4/moves.ts:1026-1030` (PP 20) over `data/moves.ts:13296-13311` | 70 / 20; same `self` (`:13305-13307`) |

The `lockedmove` condition (READ `data/conditions.ts:253-286`; Gen 4 removes `onAfterMove`, READ `data/mods/gen4/conditions.ts:115-118`):
- `duration: 2`.
- `onStart`: `trueDuration = random(2,4)`, so 2 or 3; `move = effect.id`.
- `onRestart`: if `trueDuration >= 2`, set `duration = 2`.
- `onResidual`: if the holder is asleep, delete the volatile with no confusion. Then `trueDuration--`.
- `onEnd`: if `trueDuration <= 1`, add confusion.

Trace (INFERRED from those lines):
- `self` effects apply only when the move hits.
- trueDuration 2: the move runs on turns T and T+1, then confusion comes at the T+1 residual.
- trueDuration 3: turns T, T+1 and T+2, then confusion.
- A miss or failure skips `self`, so there is no restart. The lock then ends at the next residual. Confusion follows only if `trueDuration` has already fallen to 1 or below.
- Gen 4 Protect: if the attacker holds lockedmove and `trueDuration >= 2`, Protect resets `duration = 2` (READ `data/mods/gen4/moves.ts:1045-1056`). Gen 3 inherits this.

### 1.3 Rollout family
| Move | Gen 3 view (READ) |
|---|---|
| Rollout | `data/moves.ts:15368-15427` |
| Ice Ball | `data/mods/gen7/moves.ts:468-471` (isNonstandard only) over `data/moves.ts:9241-9302` |

Both behave the same way, each on its own key:
- `onModifyMove`: if there is no volatile **of its own id**, the user is not asleep and a target exists, add it (`duration: 1`, `hitCount = 0`).
- `basePowerCallback`:
  - BP = 30 × 2^`contactHitCount` when `hitCount > 0`.
  - Then, if not asleep: `hitCount++`, `contactHitCount++`, and `duration = 2` while `hitCount < 5`.
  - ×2 if the user has `defensecurl` (`:15372-15390`, `:9245-9263`).
- `rolloutstorage` is unreachable in Gen 3 (comment at `:15406-15407`).
- No `onResidualOrder`, so the residual runs in the unnumbered tail (READ `:15414-15427`; this resolves `WIRE-RULINGS.md` X12's "UNCONFIRMED" row for Rollout).

Trace (INFERRED):
- Consecutive hits give BP 30, 60, 120, 240, 480 (×2 after Defense Curl).
- A miss means the callback never runs (accuracy comes first, READ `data/mods/gen3/scripts.ts:386-410`), so `duration` stays 1 and the lock ends at that residual.
- After the 5th hit there is no reset, so the lock ends.
- In Gen 3, `contactHitCount == hitCount` always (INFERRED: only gen7 Disguise / Ice Face desynchronise them).

### 1.4 Uproar
- Sources (READ): base `data/moves.ts:20217-20274`; Gen 5 flags `data/mods/gen5/moves.ts:943-946`; Gen 4 BP 50 and residual 10/11 `data/mods/gen4/moves.ts:1478-1490`; Gen 3 `durationCallback random(2,6)` `data/mods/gen3/moves.ts:643-651`.
- `self.volatileStatus: 'uproar'`.
- **Wake site.** `onTryHit` wakes every sleeping active (`:20229-20237`). It is the move's own `singleEvent('TryHit')` inside `moveHit` (READ `sim/battle-actions.ts:1104-1106`). That comes after the accuracy roll, the `TryHit` event (Protect, Soundproof) and the natural-immunity return (READ `data/mods/gen3/scripts.ts:386-410`), and **before** the Substitute check (READ `sim/battle-actions.ts:1115-1120`) and damage (`:1133`). A Substitute does not stop the wake. A miss, Protect, Soundproof or a Ghost target does.
- The condition:
  - `onLockMove: 'uproar'`;
  - `onAnySetStatus` blocks `slp` for every Pokemon (`:20260-20269`). The setters all go through `setStatus`: Rest (READ `data/moves.ts:14989`), Yawn's end (READ `:21168`, `trySetStatus`), Effect Spore (READ `data/mods/gen3/abilities.ts:48-49`, `trySetStatus`) and the sleep moves (INFERRED: status moves set status through `setStatus`). No other `uproar` reference exists in `data/moves.ts`, `abilities.ts`, `conditions.ts` or the gen3/gen4/gen5 mods (READ grep);
  - residual 10/11: drop the lock on Struggle, then print the upkeep message;
  - `duration` = 2..5.
- No `onRestart`, so re-adding it on later turns does nothing (READ `sim/pokemon.ts:2006-2007`).

### 1.5 Bide
- Sources (READ): base `data/moves.ts:1264-1336`; Gen 4 `data/mods/gen4/moves.ts:103-151`; Gen 3 `data/mods/gen3/moves.ts:57-102`.
- Gen 3 values: accuracy 100, priority 0, and `onAfterSetStatus` removed (`:58-63`). Sleep and freeze therefore stop Bide only through MoveAborted.
- `volatileStatus: 'bide'`, `duration: 3`, `onLockMove: 'bide'`. No residual handler, but `fieldEvent` ticks any handler state that has a duration (READ `sim/battle.ts:502-504`, `:1135`). It is in the unnumbered tail.
- `beforeMoveCallback` (Bide move only) returns true while the volatile exists. The middle turn of a Bide move therefore ends before PP deduction (READ `data/moves.ts:1276-1278`, `sim/battle-actions.ts:328-334`).
- `onDamage` (priority -101) adds each Move-effect damage that has a source to `totalDamage` and records `lastDamageSource` (`data/moves.ts:1286-1291`).
- Gen 3 `onBeforeMove` (priority 0) when `duration === 1` (`data/mods/gen3/moves.ts:64-98`):
  - It fails (`-end`, `-fail`, return false) if `totalDamage` is 0 or there is no source.
  - If the source is inactive, it retargets with `getRandomTarget(pokemon, pound)`, which in singles is `foe.active[0]` (READ `sim/battle.ts:2542`). The release therefore always hits the current foe active.
  - It calls `tryMoveHit` with a Physical Normal move: `damage = 2 × totalDamage`, accuracy 100, priority 0, flags contact+protect, **no `ignoreImmunity`**. A Ghost is therefore immune: Gen 3 sets `ignoreImmunity = (category === 'Status')` (READ `data/mods/gen3/scripts.ts:330`).
  - It removes the volatile and returns false. BeforeMove is false, so `MoveAborted` runs for every volatile (READ `sim/battle-actions.ts:312-320`), and no PP is ever reached.
- `onMoveAborted` removes Bide (`data/moves.ts:1326-1328`).
- **Confusion self-hit (corrected).** Gen 3 confusion damages the holder with `effectType: 'Move'`, source = the holder (READ `data/mods/gen4/conditions.ts:77-83`). Bide's `onDamage` therefore adds it. But confusion's `onBeforeMove` (priority 3, READ `data/conditions.ts:179`; Gen 4 inherits it) runs before Bide's (priority 0) and returns false (READ `data/mods/gen4/conditions.ts:84`). BeforeMove is false, MoveAborted runs, and Bide is **removed** (READ `sim/battle-actions.ts:312-320`; `data/moves.ts:1326-1328`). The self-hit accumulation is never released. No self-source value is ever persisted. I found no other Move-effect damage a mon deals to itself (INFERRED: recoil uses the `recoil` effect; Substitute and Belly Drum use `directDamage`; not an exhaustive grep).

---

## 2. New engine state (NEEDS ALLOCATION IN g07)

Per mon `[B,2,6,...]`, appended to `BattleState` (`gpu_engine/state.py`). The module (`gpu_engine/locked_moves.py`) takes the active mon's values as `[B,5]` / `[B]`.

| Leaf | Shape (state) | Default | Meaning | Width change vs g07 1.2 |
|---|---|---|---|---|
| `locked_move` | [B,2,6,5] int32 | 0 | per slot: the volatile's move id; for lockedmove, its `effectState.move`; 0 = absent | was [B,2,6]: +4 per mon |
| `locked_counter` | [B,2,6,5] int32 | 0 | per slot: `duration` | +4 per mon |
| `locked_aux` | [B,2,6,5] int32 | 0 | lockedmove `trueDuration`; rollout / iceball `hitCount`; 0 for uproar / bide | +4 per mon |
| `locked_stamp` | [B,2,6,5] int32 | 0 | per slot: `lock_clock` value at insertion; 0 = absent | new: +5 per mon |
| `lock_clock` | [B,2,6] int32 | 0 | +1 per LockMove volatile added (including charge / recharge through `take_stamp`) | new: +1 per mon |
| `bide_damage` | [B,2,6] int32 | 0 | bide `totalDamage` | unchanged |
| `bide_source` | [B,2,6] int32 | -1 | opposing party index 0..5 or -1; **no self value** (g07 `:73` unchanged) | unchanged |

Slots: 0 lockedmove, 1 rollout, 2 iceball, 3 uproar, 4 bide (`SLOT_*`). That adds 18 int32 per mon, 216 per battle row (12 mons). These are counts from the table above. Compression options for the allocation review: `locked_aux` needs only slots 0-2 (−2). For slots 1-4 the move id is fixed by the slot, so `locked_move` could shrink to a lockedmove-only `[B,2,6]` leaf plus presence from `locked_counter > 0`; every present volatile has duration ≥ 1 (−4). The clock could instead be replaced by compacted ranks 1..7.

- **Selection rule.** `locked_choice(lock, external=…)` returns the smallest-stamp answerer. Stamps are unique because the clock strictly increases.
- **Charge and recharge ordering (proposed, NEEDS ALLOCATION IN g07):** `charge_stamp` [B,2,6] int32 and `recharge_stamp` [B,2,6] int32, default 0, set from `take_stamp` when the existing charge / recharge starts, and zeroed with them (+2 per mon). Without them, a charge started by a Metronome under an older Uproar would wrongly fire next turn: `transition.py:761-762` gives `charge_move` absolute precedence. In fact `twoturnmove` loses LockMove to the older uproar and expires (INFERRED from 1.1a and `data/conditions.ts:287-323`). For recharge the outcome is the same either way, because `mustrecharge`'s BeforeMove (priority 11) stops whatever runs. Only the request and log id differ (INFERRED).
- **Reset at switch-out**: every slot, the clock and the Bide payload are cleared in `entry.depart` (`clear`; `clearVolatile`, READ `sim/pokemon.ts:1557`). Baton Pass instead copies all seven leaves unchanged (1.1a). Defense Curl's bit 11 is not copied (`noCopy`, READ `data/moves.ts:3442`).
- **Reset at faint**: the same, in the faint block next to `charge_move` / `charge_counter`.
- **Per-slot removal**: a slot is zeroed when its volatile ends or deletes itself. Removing the bide slot resets `bide_damage = 0` and `bide_source = -1`. Removal does not touch other slots or the clock.
- **Turn end**: Uproar ticks at order 10 / subOrder 11 (`uproar_residual`). lockedmove, rollout, iceball and bide tick in the unnumbered tail (`tail_residual`), where the engine ticks `mustrecharge`. Each slot ticks independently.
- **Chance (NEEDS ALLOCATION IN g01).** The previous note said "A locked move has no other `[7]` consumer". That is false with concurrent locks. Example (INFERRED from 1.1a): lockedmove (trueDuration 1) older than an Encore on Metronome. The forced Thrash is overridden to Metronome, which calls Uproar (Uproar duration draw). The lockedmove was not restarted, so it expires at that residual and adds fatigue confusion (confusion length draw). Two consumers fall on one turn, and with the shared `draws[s][7]` they would be correlated. Proposal: keep `draws[s][7]` for the start draws (Thrash `trueDuration` = 2 + (`[7]` & 1), Uproar duration = 2 + `[7]`; only one move runs per action, so these two never meet). Give the fatigue confusion length a separate per-side draw, `lock_fatigue_draw`, bound 4 (2 + draw), saved through suspension with the residual block (+1 chance coordinate per side). The module already takes both as arguments (`after_hit(true_roll, uproar_roll)`, `fatigue_confusion(roll)`).
- **Model inputs** (GEN3-PLAN section 5): per slot, presence and turns (the start is public, the length hidden), the Rollout index (public), Bide stored damage (private), and which lock decides (public once it is shown).

---

## 3. Request mask and locked choice

The move mask lives in `state.usable_moves` / `state.legal_actions` (READ `gpu_engine/state.py:177-254`). The wire:
- computes `locked_choice` over the five slots plus charge / recharge (`external`);
- offers the **one** slot from `request_slots(choice.move, moves)`: the first slot with that id, or slot 0 as a transport index if the move is not known. It ignores PP, Disable, Choice and Encore;
- traps the side as `charge` does (READ `state.py:249-252`);
- executes `choice.move`, never the move in the transport slot.

---

## 4. Engine files, in order (W06)

1. `gpu_engine/state.py`: append the leaves (section 2); extend `usable_moves` and `legal_actions` (section 3).
2. `gpu_engine/locked_moves.py` (this module).
3. `gpu_engine/transition.py`, at the sites in section 6.
4. `gpu_engine/entry.py` `depart`: `clear`; `baton.py`: copy the lock leaves.
5. `gpu_engine/residual_order.py`: the Uproar kind.
6. `gpu_engine/move_proof_contract.py` / `move_proof.py`: map `lockedmove`, `rollout`, `iceball`, `uproar`, `bide` and `defensecurl`.
7. Module lists, ported fragment `m03.json`.

---

## 5. Open questions

1. A locked move whose target faints: Gen 3 `useMoveInner` gives `-notarget` (READ `data/mods/gen3/scripts.ts:255-266`). Whether `self` runs there is not traced in this amendment.
2. Bide release at a fainted, not-yet-replaced foe active: `getRandomTarget` returns `foe.active[0]` regardless (READ `sim/battle.ts:2542`). The resulting `tryMoveHit` path on a fainted target is not traced.
3. Thrash's fatigue confusion is added in the residual. If a replacement suspends that turn, the saved block (`residual_draws`, READ `state.py:78`) must carry the fatigue draw.

---

## 6. Wire contracts (binding on W06; M03 review items 3 and 4)

- **C1 Locked choice.** There is ONE locked choice, and it carries the actual locked move identity (`locked_choice.move`): not every duplicate slot, not slot 0. It is used **before** priority, target and Focus Punch preparation are decided; it is the queued move. It replaces `transition.py:758-776`'s `charge_move`-only substitution. A later Encore OverrideAction is respected. At runMove, if Encore is present and its move differs from the locked id, the Encore move executes with the locked move's priority and a random target (READ `sim/battle-actions.ts:282-291`).
- **C2 PP.** No PP is deducted while any LockMove volatile is present at the PP point (`pp_exempt`, plus charge / recharge), whatever move executes.
- **C3 Bide release** is a BeforeMove event, not a normal move run (`bide_before_move`):
  - It fires for any move the holder runs.
  - It pays no further PP.
  - It uses ordinary accuracy, Protect, Ghost immunity and Substitute through `tryMoveHit`.
  - Its target is the current foe active (`BideTurn.target`; an inactive source retargets).
  - It emits no ordinary AfterMoveSecondarySelf, no ModifyMove item effects (King's Rock) and no Shell Bell.
  - BeforeMove then returns false, so MoveAborted runs. A charging turn stops only a Bide move (`BideTurn.stops_move`). A confusion self-hit is `can_act=False`; it clears Bide, and nothing is released.
- **C4 Uproar wake** (`uproar_wakes(try_hit_passed)`) comes after a successful TryHit event and the natural-immunity check, and before Substitute and damage. On wake, cure SLP on both actives and clear Nightmare and the sleep bookkeeping.
- **C5 Uproar sleep block** (`holds_uproar`, `sleep_blocked`) applies at EVERY sleep setter: sleep moves, Rest, Yawn's end, Effect Spore and the holder itself.
- **C6 Chance.** The fatigue confusion length is not drawn from the `draws[s][7]` that a same-turn Uproar or Thrash start uses (section 2 "Chance").
