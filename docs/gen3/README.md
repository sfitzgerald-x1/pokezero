# Gen 3 engine design notes (batch DN1)

These notes record the design decisions that the Gen 3 module and wire batches build on. A later batch reads its group's note **instead of** re-deriving the design. If a note is wrong, the batch amends the note in its own review, with evidence, before coding against a different design.

The simulator is the source of truth: Pokemon Showdown at the engine's pinned commit (`gpu_engine/mechanics_pin.py:13`). Every behaviour below cites the simulator file and line it came from.

## Conventions

- **Paths.** `data/...` and `sim/...` are paths in the pinned Showdown tree. `gpu_engine/...`, `src/...`, `tests/...` and `scripts/...` are paths in this repository. `input/...` names research inputs supplied with the Gen 3 plan; they are not in this repository.
- **READ / INFERRED.** Every claim is marked. **READ** means the author opened the cited lines. **INFERRED** means deduced from the cited lines and not otherwise checked. A later batch must re-check an INFERRED claim before relying on it for a proof.
- **Gen 3 inheritance.** A Gen 3 entry resolves through `data/mods/gen3`, `gen4`, `gen5`, `gen6`, `gen7`, `gen8`, then base `data/`. With `inherit: true`, the nearest definition of each field wins, and `undefined` with `// no inherit` deletes the field (INFERRED from the pattern throughout `data/mods/gen3/moves.ts` and `data/mods/gen4/moves.ts`). Gen 3's damage and hit loop are its own (`data/mods/gen3/scripts.ts:51-500`), not `sim/battle-actions.ts`'s.
- **Nothing was run** to write these notes. No count here comes from executing code.

## Binding allocations (use unchanged)

| What | Where |
|---|---|
| Volatile bits 9-24 (bits 25-30 spare, bit 31 reserved) and every new per-mon counter leaf | `g07_volatile_bits.md` section 1 |
| New `ChanceInputs` streams, their shapes, bounds and salts, and which existing columns are reused | `g01_multi_hit.md` section 3 |
| Leaves registered by the module review: `active_move_actions` [B,2] (M11b) and `party_order` [B,2,6] (M11d; CLOSED: a completed permutation owned by W17, reused by W25) | `g07_volatile_bits.md` section 1.3 |
| `last_item` [B,2] by active position, and the frozen item vocabulary (0 none, 1 shared no-effect item, Mail, 60 effect items) | `g09_item_state.md` sections 2-3 (amended) |
| Wire-time rulings every WIRE batch must read (verdicts B and A, W01, and the third review M03/M13/I4 with the R1 ruling): the combined hook order (X7), the Baton/faint mask union (X8), the shared final-stage multiplier, random-power stream and item-aware accuracy (X9-X11), residual order numbers and ties (X12), the executed-move identity rule, shared locks and lifecycle (X16), independent nested draws (X17), no turn-cached held item (X18), I4's one shared accuracy/survival path (X19), "a success that changes a later draw is declared in both chance planners" (X20), and, from the module closure reviews, switch-time Pursuit through `useMove`, not `runMove` (X21), the accepted multi-hit per-hit coordinate layout (X22), Substitute storage (X23, **OWNER DECISION PENDING**), and the refusal-list delta test landing with Trace (X24); *(fifth pass)* the binding five-move W03 section, the M12 / W25 rules, Bide's self source (X25), Hidden Power identity and the facts-loader repair (X26), the R4 item rules (X27), and registration fixes (X28) | `WIRE-RULINGS.md` |
| Accepted by the module closure reviewer, **to be allocated by its wire batch**: `disable_move` [B,2,6] (W10-M08-wire) and the saved `multihit_draws` [B,2,20] (W05-M01-wire) | `g07_volatile_bits.md` section 5.0; `WIRE-RULINGS.md` X22, M08.R3 |
| *(fifth pass)* Also accepted by the module reviewer, **to be allocated by its wire batch**: P1-P4 (W06: lock slots, stamps, the charge/recharge stamps, and `lock_fatigue_draws` [B,2] with salt 4358898); P5 `mimic_restore` int8, P6 `pp_ups`, P7a `last_used_move`/`last_used_type`, P7b `conversion_type_draws` (W26; P6 at W09 if needed); P8 `quick_claw_draw` sentinel −1 and P9 `held_extra_draws` [B,2,15] int32 (W21); *(sixth pass)* P14 `prev_attacked_move` / `prev_attacker` [B,2,6] int32 (W25). `bide_source`'s domain gains 6 = the holder itself (X25) | `g07_volatile_bits.md` 1.2 and 5.0; `g01_multi_hit.md` 3.3; `WIRE-RULINGS.md` M03.R8, M13.R8, I4.R5 |

**Decision gates.** Before any wire batch starts, read `WIRE-RULINGS.md` "WHAT IS NEXT IN THE CHAIN" (at its top) and "DECISION GATES BY WIRE BATCH": the rulings each batch needs first. *(sixth pass)* **The next wire batch is W04-M05-wire** (side conditions); its gates are ruled and no owner decision binds it.

**W03 is written for five moves only**: Eruption, Water Spout, Endeavor, Super Fang and False Swipe, under the reviewer's six binding conditions (`WIRE-RULINGS.md` "W03 (five moves; Psywave deferred)" and "W03 as written"). In short: no Psywave anywhere; no new chance stream; the integer-only Substitute invariant; Focus Band and King's Rock refused on the five moves; the literal X24 delta test; X7 / X20. *(sixth pass)* `MoveTable` gains `formula_moves` after `ohko`, and `GEN3_W03_TRANSITION_DELTA` is the declared delta later `transition.py` batches compose with; W03's module-list / pin step (its report's section 0.3) is pending review. *(seventh pass)* **The owner has decided X23** (17 December 2026, item 71): whole-number Substitute HP is kept, Psywave's Substitute damage truncates with no minimum of one, and the named difference **G3-PSYWAVE-INTEGER-SUBSTITUTE** is registered; no Substitute storage is pending. Psywave goes in **W03b** (after W04 closes), which completes M11a; W03 remains the historical five-move batch. X10's `random_power` registration belongs to W03b or W15, whichever lands first. W04's early ruling (T0-T4, the proof comparison) and the W04b closure batch before W05 are in `WIRE-RULINGS.md` (M05, "W04 early ruling"). P9 is ruled at 15 columns (`held_extra_draws [B,2,15] int32`), saved.

Also new in the fifth pass:
- the M12 wire rules for W25;
- the Hidden Power facts-loader repair, its own batch before W25 (X26);
- Bide's self source, which needs a forced comparison (X25);
- the R4 item rules (X27). *(sixth pass)* The reviewer ruled on the pinch-berry event at +6: an explicit refusal is not acceptable for unrestricted FULL admission; the amendment implementing the zero-delta event is committed and awaits review.

*(sixth pass)* Also new: M12 and M03 ACCEPTED and frozen; P14 (`prev_attacked_move` / `prev_attacker`) ACCEPTED for W25; the W25 absent-member sentinel rule (M12.R9); the W06 / W07 zero-crash rule (M03.R9); the B00 operational-guard and lineage-2 rulings (X24).

**Not binding: proposals awaiting the reviewer.** Of the leaves, counters and chance coordinates proposed by the fix sessions since the module reviews, P1-P9, P11, P12 and P14 are accepted (each allocated by its wire batch) and P13 remains for review. They are listed in **one table**: `WIRE-RULINGS.md`, "Open design questions" → "Proposals awaiting the reviewer". Their collision check against the allocation is in `g07_volatile_bits.md` section 5. Nothing not accepted there is allocated, and no batch codes against it until a reviewer rules. *(seventh pass)* **Substitute storage (P10) is REJECTED, with zero added Substitute storage**: the owner decided `WIRE-RULINGS.md` X23 (whole-number Substitute HP under the named difference G3-PSYWAVE-INTEGER-SUBSTITUTE). The five-move W03 excluded Psywave and did not depend on X23; W03b wires Psywave.

## Index

| Note | Group (GEN3-PLAN section 5) | Members | Gates these batches | New state (summary) |
|---|---|---|---|---|
| `g01_multi_hit.md` | G1 multi-hit + chance streams | Arm Thrust, Barrage, Bone Rush, Bullet Seed, Comet Punch, Double Slap, Fury Attack, Fury Swipes, Icicle Spear, Pin Missile, Rock Blast, Spike Cannon, Twineedle, Triple Kick; Magnitude, Present, Tri Attack; Psywave; Beat Up | M01-mod, W05, M11c-mod, W15, (M11a Psywave, M11d Beat Up) | no persistent leaf; the chance registry |
| `g02_locked_moves.md` | G2 locked moves | Thrash, Outrage, Petal Dance, Rollout, Ice Ball, Uproar, Bide (+ Defense Curl bit) | M03-mod, W06 | `locked_move`, `locked_counter`, `locked_aux`, `bide_damage`, `bide_source` |
| `g03_two_turn.md` | G3 two-turn | Fly, Dig, Dive, Bounce, Skull Bash, Razor Wind, Sky Attack (+ Solar Beam) | M04-mod, W07 | none: generalises `charge_move` / `charge_counter` |
| `g04_side_conditions.md` | G4 side conditions | Reflect, Light Screen, Safeguard, Mist, Brick Break | M05-mod, W04 | `reflect_counter`, `light_screen_counter`, `safeguard_counter`, `mist_counter` [B,2] |
| `g05_delayed_attack.md` | G5 delayed attack | Future Sight, Doom Desire | M07-mod, W08 | `future_counter`, `future_move`, `future_damage`, `future_source` [B,2]; `delayed_accuracy_draws` |
| `g06_move_restriction.md` | G6 restriction | Taunt, Torment, Disable, Imprison, Spite, Grudge | M08-mod and wire | `taunt_counter`, `disable_counter`; existing `disabled`; bits 20-22 |
| `g07_volatile_bits.md` | G7 markers + G8 counters | Lock-On, Mind Reader, Foresight, Odor Sleuth, Minimize; Ingrain, Nightmare, Curse, Memento; Charge, Mud Sport, Water Sport, Rage; Stockpile, Spit Up, Swallow; Fury Cutter; Focus Energy; Defense Curl | M09a-d, M11b, M11d, F-CRIT, I3, M03, M08, M15 | the allocation table; 1.3 `active_move_actions` [B,2], `party_order` [B,2,6]; section 5.0 lists the two leaves accepted by the module closure reviewer (allocated by their wire batches); the rest of section 5 lists PROPOSED, NOT APPROVED leaves with a collision check (table: `WIRE-RULINGS.md` "Open design questions") |
| `g09_item_state.md` | G9 item state | Thief, Covet, Recycle, Mail; the shared no-op item id | M10-mod, W24 (I7), I1/I2/I3 consumption sites | `last_item` [B,2] by active position; frozen engine item vocabulary (the earlier `item_ids.py` model-boundary mapping is withdrawn) |
| `g10_callers_copy.md` | G10 callers / copy | Metronome, Assist, Mirror Move, Nature Power; Mimic, Sketch, Role Play, Skill Swap, Conversion, Conversion 2, Camouflage, Psych Up; Snatch, Magic Coat; Helping Hand, Follow Me | M12, M13, M15, M16 | `last_attacked_move`, `last_attacker`, `prev_attacked_move`, `prev_attacker`, `caller_pick_draws`, `metronome_draws` (W25); `mimic_slot`, `mimic_pp`; bits 23-24 |
| `g11_low_kick_weight.md` | G11 (Low Kick only) | Low Kick | M11d | none: generated `WEIGHT_HG` table in `special_damage.py` |
| `g13_nature_quick_claw.md` | G13 nature + Quick Claw | Figy, Wiki, Mago, Aguav, Iapapa; Quick Claw | W19-I2, I4 | `nature`, `quick_claw_draw` |
| `g14_crit_ratio.md` | G14 crit | Focus Energy, Scope Lens, Lucky Punch, Stick | W18-F-CRIT | bit 9; the `crit_third` stream |

Groups with no note, by the plan's own table:
- G8 is folded into G7.
- G11's formula moves other than Low Kick need no state.
- G12 (OHKO, M02) needs no note. Its accuracy and damage rules are in `data/mods/gen3/scripts.ts:368-377` and `sim/battle-actions.ts:1664` (READ).

## Rules every later batch follows

1. **State.** Append new `BattleState` fields at the end, with defaults in `empty_state` (the existing pattern, READ `gpu_engine/state.py:92-116`, `:119-168`). Only wire batches touch `state.py` and `transition.py`, one per wave (GEN3-PLAN section 3.1).
2. **Request mask.** Move legality lives in `state.usable_moves` / `state.legal_actions` (READ `gpu_engine/state.py:177-254`), not in `request_law.py`. `request_law.py` builds seat requests (READ grep `gpu_engine/request_law.py:23-86`). Both modules are pinned.
3. **Departure and faint.** `entry.depart` zeroes the volatile mask and restores ability and types (READ `gpu_engine/entry.py:66-97`). The faint block clears listed leaves (READ `gpu_engine/transition.py:3133-3148`). Each new per-mon leaf states its reset in its note.
4. **Baton Pass** copies only what `baton.copy_to_recipient` lists (READ `gpu_engine/baton.py:37-53`). Each passable bit or leaf is added there by its owning wire batch.
5. **Residual order.** New order-10 handlers become kinds in `gpu_engine/residual_order.py` (READ `:30-40`). Their tie bits come from the `residual_ties` stream (`g01_multi_hit.md` 3.3).
6. **Comparator.** A new state is compared, or declared turn-local, in `gpu_engine/move_proof_contract.py:1025-1048` and `move_proof._compare_full` before its move can be proven. Otherwise `move_proof` returns HARNESS_GAP (READ `move_proof_contract.py:1025-1031`, `:1051-1068`).
7. **Pins and module lists.** Workers never edit pin values. The runner runs `scripts/refresh_source_pins.py` after each merge (GEN3-PLAN section 0 item 3). A new mechanics module joins the three single-line module lists (READ `gpu_engine/chance_consumers.py:62`, `gpu_engine/phase_d_chance.py:82`, `gpu_engine/conditional_law.py:20`).
8. **Mirrors.** Each batch states whether it changes `src/pokezero/damage_calc.py` (GEN3-PLAN section 1 note f). Each new chance stream also updates `gpu_engine/fidelity.py` and `gpu_engine/v2e_regress.py` (READ `fidelity.py:42-49`, `v2e_regress.py:227-228`).
9. **Public repository.** No storage path, job name, node address or user name in any file, these notes included.

## Cross-group decisions recorded here

- **`last_move` semantics** (G6 open question 1, also G10): Torment, Spite, Disable, Grudge, Mimic, Sketch and Mirror Move need Showdown's `pokemon.lastMove`. Conversion 2 needs `lastMoveUsed`. Whichever of M08 and M12 lands first must settle whether `BattleState.last_move` (READ `gpu_engine/state.py:52`) is that value. If it is not, add `last_used_move` and amend `g07_volatile_bits.md` 1.2. *(fifth pass)* The reviewer ACCEPTED P7a (`last_used_move` / `last_used_type`, allocated by W26) and ruled that `lastMoveUsed` stays **separate** from W10's `lastMove` identity. The M12 verdict adds that `lastMove` / Choice follow the original selected caller, while `lastMoveUsed` follows each actual use (`WIRE-RULINGS.md` M12.R3).
- **Final-stage damage multiplier**: Minimize (G7), and the Fly / Dig / Dive ×2 (G3), need a `ModifyDamage`-stage multiplier that `mechanics.gen3_damage` lacks (READ `gpu_engine/mechanics.py:87`). Whichever of W07 and M09a's wire lands first adds it as an appended keyword with default 1/1.
- **Screens** use the existing, unused `screen` argument of `gen3_damage` (READ `gpu_engine/mechanics.py:44,69-78`).
