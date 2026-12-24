# Gen 3 wire rulings: what every WIRE batch must read

## WHAT IS NEXT IN THE CHAIN

*(eighth pass)* **The chain now runs in the 13 waves of section "Waves"** (wave-plan v3, accepted as G11 by the reviewer). **G10 is met**: W04 and W04b were closed at the reviewer's previous review, with no further W04-specific prerequisite to W05 authorship. **Wave 1 is the pilot W13 + W15**, cut from the immutable base that carries W03b's **amended** interfaces (G0; section "W03b", "Amendment rulings"). **W05, W08 and W12 may be written ahead** from that same authorship base, as provisional patches ("Waves", item 4). The proposal-H batches W18, W19, W20, W22 and W23 now have ruled sections (section "Eighth pass"), and gates G2, G3 and G7 are closed; G8 and G9 carry binding text pending the reviewer's wire-chance review. The sixth-pass paragraph and gate table below ("Next wire batch: W04") are **superseded** by this note and kept as history.

*(sixth pass, superseded: see the eighth-pass note above)* **Next wire batch: W04-M05-wire, side conditions** (Reflect, Light Screen, Brick Break, Safeguard, Mist). Wave 5, after W03 (batch order: "Batch ids" below). W03 is **written and committed for five moves** (section "W03 as written"); its review is not among this pass's inputs, so it is **pending the reviewer** [NV here].

Gates that bind W04, with their state:

| Gate | What W04 must do | State |
|---|---|---|
| M05.R1-R5 (section M05 below) | Mist on capped deltas; Light Screen on the Pursuit interception and Safeguard on its contact status; stolen setters on the snatcher's side; Brick Break shatters through Substitute but not on immunity, miss or Protect; four `[B,2]` counters mapped by name | **Ruled** (reviewer: M05 ACCEPT WITH NAMED CHANGES; module closure ACCEPT) |
| M09b.R2 / X7 (Mist versus Clear Body, White Smoke, Hyper Cutter) | At ordinary positive speed the ability sees the capped deltas first, then Mist; each ability's failure line names that ability with `[of] <target>` | **Ruled** (closure reviewers; final read) |
| X12 | Side residual orders Reflect 1, Light Screen 2, Mist 3, Safeguard 4, before Wish (7) and weather (8) | **Ruled** (reviewer) |
| X13 | Every setter writes to the effective user's side; no `caller_move == move` gate | **Ruled** (reviewer) |
| X15 / W01.R1-R4, X20 | Complete chance inventory in **both** planners; public reveals on every outcome; declared transition delta and anchors; merge gate | **Ruled** (reviewer) |
| W03's declared delta | W04's declared transition delta composes with `GEN3_W03_TRANSITION_DELTA` (latest batch undone first); `MoveTable` fields are appended **after** `formula_moves` | **Committed** with W03; W03's review **pending the reviewer** [NV here] |
| W03 section 0.3 (module lists and `'0'` pins for `formula_moves` and `ohko`) | A W04 module joining the three module lists lands on top of whatever 0.3 becomes | **PENDING REVIEW** (reviewer) |
| X24 | Literal fragment-delta test for W04's admissions; B00 / Trace co-landing; the four operational pool guards (X24, sixth pass) are B00's, not W04's | **Ruled** (reviewer); the B00 amendment's fixes are **PROPOSED, NOT YET REVIEWED** |
| X18 / X27 | The Pursuit interception's damage reads the current holder's item | **Ruled** (reviewer, R4 verdict) |

No owner decision binds W04. *(seventh pass)* **X23 is DECIDED by the owner** (17 December 2026, item 71): Substitute HP stays a whole number and the named difference **G3-PSYWAVE-INTEGER-SUBSTITUTE** is registered (X23). **No Substitute storage allocation is pending.** Psywave is wired by **W03b**, which may proceed **after W04 closes** (section "W03b: Psywave (completes M11a)"). W03 remains the historical five-move batch; W03b completes M11a. The reviewer's early W04 ruling (T0-T4 and the proof comparison) is recorded under M05, "W04 early ruling", and in "DECISION GATES BY WIRE BATCH".

> **Before starting any WIRE batch, read "DECISION GATES BY WIRE BATCH" (near the end, before "Open design questions"): the rulings that must be recorded before each batch may be written.**

Every Gen 3 WIRE batch, which connects a standalone module to `gpu_engine/transition.py`, reads this file before coding. Each section lists one module's wire-time requirements from a reviewer's verdict. They are numbered so that each can be tested. The list ends with the scenarios the batch owes as simulator comparisons (**Proof**). The **Cross-batch** section binds every wire batch.

Markings (see `README.md`):
- **[V]**: this author re-opened the cited simulator lines at the pinned commit and they say what the rule says.
- **[NV]**: cited by the reviewer but not re-opened for this note. The wire batch must re-check it before relying on it.
- **[NF]**: the cited file could not be found. Re-locate it before relying on it.
- Repository citations (`gpu_engine/...`, `tests/...`) give line numbers in the reviewed module versions. They were not re-verified unless marked [V].

Nothing was run to write this note.

**Batch ids.** The verdict-B sections were first written with INFERRED ids, because the plan's batch list could not be opened then. The verdict-A amendment READ the plan's batch list and **confirms** every id. The third-review amendment READ it again, whole, and found no wrong id. It replaced the remaining "INFERRED" labels on the verdict-B *Batch* lines with the full confirmed ids. Ids: W02-M02-wire, W03-M11a-wire, W04-M05-wire, W05-M01-wire, **W06-M03-wire**, W07-M04-wire, W08-M07-wire, **W09-I1-wire**, W10-M08-wire, W11-M09a-wire, W12-M11b-wire, W13-M09b-wire, W14-M09c-wire, W15-M11c-wire, W16-M09d-wire, W17-M11d-wire, W18-F-CRIT, W19-I2, W20-I3, **W21-I4-wire**, W22-I6, W23-A2, W24-M10-wire, **W25-M12-wire**, **W26-M13-wire**, W27-M15-wire. The central-step fix W01 (Soundproof by flag, Glare immunity) precedes them all. Wave order, earliest first: W01 (wave 2), W02 (3), W03 (4), W04 (5), W05 (6), W06 (7), W07 (8), W08 (9), W09 (10), W10 (11), W11 (12), W12 (13), W13 (14), W14 (15), W15 (16), W16 (17), W17 (18), W18 (19), W19 (20), W20 (21), W21 (22), W22 (23), W23 (24), W24 (25), W25 (26), W26 (27), W27 (28). R1 (rows-only, secondary rows) is a wave-1 batch, not a wire batch. Where a rule says "whichever batch lands first", this order decides it. *(eighth pass)* **The wave numbers in this paragraph, and the "(wave N)" numbers on individual *Batch* lines below (for example M03 "wave 7", I4 "wave 22", M12 "wave 26", M13 "wave 27"), are SUPERSEDED** by the 13-wave plan in section "Waves". For W05 onward, "whichever lands first" is decided by the wave order and integration order there (for example W13 and W15 in wave 1 now precede W05 in wave 2).

**Adding sections.** Each module has one `## <module>` section with the same four parts: *Batch*, *Rules*, *Proof*, *Notes*. Verdict A and the W01 verdict are appended under "Modules, verdict A ... and the W01 central-step verdict". Their cross-batch items are X7-X15. The third review (M03, M13, I4) and the R1 chance-planner ruling are appended under "Modules, third review ...". Their cross-batch items are X16-X20. The two module closure reviews (modules A and B, which CHECKED this document as of its second pass) and their two design rulings are applied **in place** where they correct an existing rule (each such change is tagged *(closure)*), and their new items are appended under "Closure reviews ...", as X21-X24. Any later verdict appends a new `##` section before "Open design questions" and continues from X25. *(final read)* The final read's corrections are applied in place and tagged *(final read)*; its batch gates are the section "DECISION GATES BY WIRE BATCH". It adds no X-item. *(fifth pass)* The fifth pass folds in the reviewer's W03-split and amendment-closure verdict, the M12 verdict, the R4 verdict and four module fix reports (M03 amend 2, M12 amend, R4 amend, M13/I4 registration fix). Its corrections are applied in place and tagged *(fifth pass)*. Its new material is under "Fifth pass ..." (before "DECISION GATES BY WIRE BATCH"): the binding section "W03 (five moves; Psywave deferred)", the module section M12, and the cross-batch items X25-X28. In text tagged *(fifth pass)*, [V] means this pass's author re-opened the simulator line at the pinned export, and repository lines marked READ were opened in this worktree. In text tagged *(final read)*, [V] means this amendment's author re-opened the simulator line at the pinned export, and repository lines were READ in this worktree. Do not renumber existing rules. In text tagged *(closure)*, [V] means the closure amendment's author re-opened the simulator line at the pinned export. Cite a rule as `<module>.R<n>`, for example `M11b.R1`. The rows-only batch R1's rules are cited `R1.R<n>`. *(sixth pass)* The sixth pass removes superseded wording at the reviewer's request (it no longer appends corrections after old gates), and records the M12 acceptance with P14 and the new W25 rule, the M03 closure with the new W06 / W07 rule, the R4 ruling on pinch berries at +6, the B00 operational-guard rulings, and W03 as written. Its text is tagged *(sixth pass)*. In it, [V] means this pass's author re-opened the simulator line at the pinned export; **[NV here]** means not re-opened in this pass; repository lines marked READ were opened in this worktree. Nothing was run for this pass. *(eighth pass)* The eighth pass records the module reviewer's verdict on proposal H (W18, W19, W20, W22, W23; gates G2, G3, G7, G8, G9), the reviewer's wave-plan-v3 verdict (G10, G11, the W11 ruling, the W13 duty, the `residual_ties` freeze, writing ahead), the relaxed wave-limit verdict, and the W03b amendment verdict. Its new sections are "Eighth pass ..." and "Waves" (both before "DECISION GATES BY WIRE BATCH"); its in-place changes are tagged *(eighth pass)*, and wording they overturn is marked superseded or removed. In eighth-pass text **every simulator citation is [NV here]**: it is the module reviewer's citation or proposal H's (whose author re-opened it at the pinned export); this pass re-opened no simulator line. Repository line citations are the reviewer's or proposal H's, at the revisions they read. Nothing was run for this pass. (The eighth pass adds no X-item.)

---

## Modules, verdict B (eight module batches)

### M09c: power markers (Charge, Mud Sport, Water Sport, Rage)

*Batch:* W14-M09c-wire (first INFERRED from the verdict's "W14 must use ..."; confirmed against the plan's batch list).

*Rules:*
1. **Lost focus clears Charge.** A Focus Punch that loses focus still reaches AfterMove, so Charge (bit 14) is cleared. Gen 3 inherits Gen 4's Focus Punch: `beforeMoveCallback` is removed and the lost-focus check moves to `onTry`, which returns null inside `useMove` (`data/mods/gen4/moves.ts:521-534` [V]). AfterMove runs after `useMove` whatever the result (`sim/battle-actions.ts:365-369` [V]). Charge's AfterMove and MoveAborted handlers remove it for any move id other than `charge` (`data/mods/gen8/moves.ts:59-73` [V]). *(closure)* The module fix corrected those comments and the module reviewer CLOSED this item (`power_markers.py:40-45,187-189`; test `:230-242`, which pins the supplied mask but would also pass against the old helper). The wire batch still owes the behaviour test: Charge, then Focus Punch hit during charge, then Charge is gone.
2. **Clear by the move actually executed.** `clear_after_move` receives the move that was actually executed. A Sleep Talk selection that could not execute does not count. `transition.py:1248-1255` [V] assigns `move = called` for every sleep-usable caller, even when `executes` is false. See Cross-batch X3. *(closure; this reverses the earlier "the switch-time Pursuit path also runs AfterMove")* **The switch-time Pursuit interception runs neither AfterMove nor MoveAborted, so it does not clear Charge.** Gen 3's interception calls `useMove` directly, not `runMove` (`data/mods/gen3/moves.ts:513-519` [V]); AfterMove and MoveAborted are fired only by `runMove` (`sim/battle-actions.ts:312-321,368-369` [V]). See X21. *(final read)* The module's comment already says this (`power_markers.py:193-195`: the intercepted Pursuit is a `useMove`, runs neither AfterMove nor MoveAborted, and does not clear Charge); no module correction is owed. The requirement stands for the wire.
3. **One BasePower rounding.** Charge, Mud Sport and Water Sport join the existing BasePower chain with pinch abilities and Thick Fat (`combat.py:106-121`), which is rounded once. Where that chain exists, do not apply `apply_base_power` separately. (Showdown chains BasePower modifiers and rounds once, `sim/battle.ts:2365-2376` [V] for `modify`. *(closure)* The module reviewer confirms the single rounding at `sim/battle-actions.ts:1708` and `sim/battle.ts:946-949,2354-2376` [NV by the closure amendment's author].)
4. **State lifecycle.** Bits 14-17 are cleared on departure and faint. Baton Pass copies them according to `copyVolatileFrom`, which skips only `noCopy` conditions (`sim/pokemon.ts:1267-1284` [V]). Charge and Rage will normally have ended before Baton Pass completes.

*Proof:* Charge into Electric and non-Electric attacks, into immobilization, and into lost focus. Both Sports, on either side and on both sides. Odd BP with Thick Fat and pinch. Switch and Baton Pass. Rage into Substitute, KO, repeated hits, the +6 cap, and the holder's next failed move attempt.

### M09d: Stockpile, Spit Up, Swallow

*Batch:* W16-M09d-wire (first INFERRED from the verdict's "W16's Try gate"; confirmed against the plan's batch list). *(eighth pass; gate G7 CLOSED by the module reviewer)* Verdict: ACCEPT WITH NAMED CHANGES (modules-B verdict). Both named changes are wire contracts, carried as M09d.R1 and R2. No module fix was owed, so there is no closure verdict. (The verdict is the modules-B reviewer's, not the set-A reviewer's; evidence: the modules-B verdict's M09d section, lines 25-40 as the module reviewer cites them. The module reviewer confirmed `gpu_engine/stockpile.py` byte-identical at the original module commit `f13c00eb1`, at `7c31ab0b3a` and in the current worktree. No additional module pass is required.)

*Rules:*
1. **Consume layers only for an executed Spit Up.** The AfterMove layer removal must not be gated by `caller_acts` with the selected `move` alone. A Sleep Talk selection of a zero-PP Spit Up prints `cant ... nopp` and returns before `useMove` (`data/mods/gen3/moves.ts:572-577` [V]), so it must keep its layers. A Spit Up that is actually called reaches AfterMove even after a miss, Protect or immunity (`sim/battle-actions.ts:365-369` [V], `:414-416` [V]), and its layers are removed. See X3.
2. **Try gates run after Snatch.** The Spit Up and Swallow `onTry` gates (`data/mods/gen4/moves.ts:1353-1358` [V] for Swallow) run after M15's Snatch PrepareHit. An original user with three layers can still have Stockpile stolen. A stolen Swallow checks the snatcher's layers, not the original user's. See X1.
3. **State.** `stockpile_layers` `[B,2,6]` (G07 1.2) is zeroed on departure and faint. It is not copied by Baton Pass (`noCopy`, `data/mods/gen3/moves.ts:595` [V]). No random draw.

*Proof:* layers 1 to 3 and a failing fourth Stockpile, with no stat boosts. Spit Up at zero layers and at 100, 200 and 300 BP. Spit Up into miss, Protect and Ghost. Spit Up aborted, called by a successful Sleep Talk, and selected by a failed Sleep Talk. Swallow at odd maximum HP, at full HP, and with layer removal. Switch and Baton Pass. Both snatched moves.

### M10: item transfer (Thief, Covet, Recycle, Trick, Mail)

*Batch:* W24-M10-wire (includes I7, the shared no-op item id) (`g09_item_state.md:3`; confirmed against the plan's batch list).

*Rules:*
1. **`last_item` is `[B,2]` by active position.** On every switch-in that replaces an active Pokémon, a fainted one included, Gen 3 moves `lastItem` from the old active to the new one and clears the old value (`sim/battle-actions.ts:145-150` [V]). The value stays with the position through faint replacement, switching, phazing and Baton Pass. No departure, faint or Baton handler resets it. The corrected `g09_item_state.md` section 2 has the details.
2. **Frozen item vocabulary.** 0 = no item. 1 = the one shared no-effect item, which is a real held item. Mail has its own id. Each of the 60 effect items has its own id. A stolen no-effect item stays **1**, blocks another theft, and can be swapped by Trick. Being stolen does not make it recyclable. (The reviewer cites `v6_run_inputs.md:266-282` for this decision [NF in this repository]. `item_transfer.py:41-44` states the same rule. *(closure)* The module reviewer confirmed the frozen vocabulary in `v6_run_inputs.md:266-283` on the v6 wave-0 branch, which is not this branch.)
3. **Record consumption at each eat/use site.** Write `last_item` at each real eat or use site, not when an item merely disappears (`lastItem` is written only by `eatItem`/`useItem`, `item_transfer.py:33-35` citing `sim/pokemon.ts:1823,1864`; *(closure)* the module reviewer confirmed both writes [NV by the closure amendment's author]).
4. **Received items.** A received item's Start effect runs immediately (*(closure)* the module reviewer confirms the received Start at `sim/pokemon.ts:1908-1910`, [NV by the closure amendment's author]). A received Choice Band locks at AfterMove. Thief and Covet take the item at AfterHit, which in Gen 3 runs before DamagingHit (`sim/battle-actions.ts:1171-1191` [V]; the proposed site after Knock Off is `transition.py:2424-2454`). The existing Choice lock site, `transition.py:2366-2370`, is earlier than that. Lock the original caller where appropriate.
5. **AfterHit conditions.** AfterHit needs a target that took numeric damage (a Substitute hit sets the target to null, `sim/battle-actions.ts:1122-1125` [V]) and an attacker with HP (`:1184` [V]). A target KO'd by the hit still loses its item.

*Proof:* both thieves against a held item and an empty hand, Sticky Hold, Substitute, Protect, and KO. Mail on both sides of Trick, and Mail removal where it is allowed. A `pokeball` round trip as id 1. Received White Herb, Choice Band and berry. Recycle after consumption, after theft or Knock Off, after switching, and after faint replacement, including a second consumption.

### M11b: gated moves (Dream Eater, Snore, Fake Out, Smelling Salts, Revenge, Weather Ball)

*Batch:* W12-M11b-wire (first INFERRED from the verdict's "Register `active_move_actions` before W12"; confirmed against the plan's batch list). Verdict: **AMEND**.

*Rules:*
1. **Dream Eater bypasses Liquid Ooze.** Gen 3's Liquid Ooze reverses `drain` and `leechseed` heals only when `this.activeMove?.id !== 'dreameater'` (`data/mods/gen4/abilities.ts:274-283` [V]). Today `transition.py:1662-1668` [V] reverses every qualifying drain against Ooze. *(closure)* The module-level exemption now exists and the module reviewer CLOSED it (`gated_moves.py:209-244`; tests `:286-318` check the HP direction: Dream Eater 100→140 and Giga Drain 100→60 against Ooze, with caps, KO and no-drain controls). The wire must route Dream Eater's drain through that exemption, so that it heals normally against a sleeping Liquid Ooze target, while every other eligible drain keeps the Ooze reversal.
2. **Register and maintain `active_move_actions` `[B,2]`.** Register it before this batch (done: `g07_volatile_bits.md` 1.3). Increment it once per `runMove` (`sim/battle-actions.ts:274` [V]), including immobilized turns. *(closure; this reverses the earlier "and switch-time Pursuit")* **The switch-time Pursuit interception does NOT increment it**: Gen 3's interception calls `useMove`, not `runMove` (`data/mods/gen3/moves.ts:513-519` [V]; X21). A `useMove` inside a caller does not increment it either. *(final read)* The module's contract text already says this (`gated_moves.py:23-26,59-62,174-179`); no module correction is owed. The wire adds a counter regression: an interception followed by Fake Out. Reset it to 0 on every switch-in (`sim/battle-actions.ts:158` [V]). Do not substitute `active_turns`: a Gen 3 singles faint cancels the survivor's queued action without a `runMove` (`sim/battle.ts:2655-2664` [V]).
3. **Snore's sleep check is separate from Sleep Talk dispatch.** Snore's sleep eligibility is separate from the Sleep Talk dispatch mask (`transition.py:1112-1115,1248-1268`), including the skipped-time bookkeeping. Snore must not dispatch Sleep Talk.
4. **King's Rock.** Where applicable, King's Rock stays a separate secondary. Gen 3 King's Rock appends its own 10% flinch secondary for listed moves, among them `snore` (`data/mods/gen3/items.ts:138-150` [V]).

*Proof:* Dream Eater against asleep, awake and Substitute targets, and against Liquid Ooze. Snore with wake, Sleep Talk, Soundproof, flinch, and the switch sleep refund. Fake Out on first and second turns, on immobilized and faint-cancelled turns, after a switch-time Pursuit interception by the same user (the count is unchanged, *(closure)*), and against Inner Focus. Smelling Salts with paralysis, Substitute and KO. Revenge with damage, Substitute, Endure and multi-hit. Weather Ball in all four weather states, with suppression, type immunity and freeze.

### M11c: random power (Magnitude, Present, Tri Attack)

*Batch:* W15-M11c-wire (confirmed against the plan's batch list). Verdict: ACCEPT.

*Rules:*
1. **One stream.** Use the G01 `random_power` stream (`[B,2]`, bound 30300, salt 2828427, `g01_multi_hit.md` section 3). Psywave (M11a) shares it (X2). Magnitude and Present draw before accuracy. Tri Attack's status choice depends on its 20% secondary event and is not the same roll as that event.
2. **Present heal into Substitute.** Gen 3 Substitute ignores `infiltrates`, and its `onTryPrimaryHit` prints `-fail` when `getDamage` returns no damage (`data/mods/gen4/moves.ts:1309-1318` [V]). A zero base power gives `undefined` damage (`sim/battle-actions.ts:1674-1679` [V]). W15 must emit that Substitute failure separately. The helper's `failed` means only the full-HP heal failure.
3. **A successful Present heal is not damage.** The heal is floored and capped, has no damage and no crit, and does not fill Counter's damage record. Keep Hit and DamagingHit distinct.
4. **Mirrors.** Extend the chance mirrors and secondary admission without changing other rows.

*Proof:* every Magnitude band, and the Dig interaction. Each Present branch at damaged and full HP, and into Substitute, Protect, Ghost, Wonder Guard and Counter. Tri Attack with all three statuses, immunity, sun, an existing status, Shield Dust, Serene Grace, Substitute and Safeguard.

### M11d: special damage (Low Kick, Fury Cutter, Beat Up, High Jump Kick, Jump Kick)

*Batch:* W17-M11d-wire (confirmed against the plan's batch list).

*Rules:*
1. **Crash damage goes through the Damage event.** Both kicks deal crash damage with the move as its effect, so Showdown runs the user's Damage event (`sim/battle.ts:2155-2171` [V], `:2229-2238` [V]). Focus Band can save the crashing user at 1/10 (`data/items.ts:2271-2276` [V]: it checks `effect?.effectType === 'Move'`). Route crash damage through the I4 survival gate with its own eligible draw, or refuse that interaction explicitly until I4 is wired. *(closure)* The module now resolves the immunity and exposes a crash event (`special_damage.py:327-348,362-378`; the module reviewer CLOSED the resolved-immunity part). **The crash event mask is still wrong:** Focus Band **draws on every Damage callback its handler reaches, including non-lethal and zero amounts.** A Foresight-negated Shedinja has crash cap zero, but `battle.damage(0)` still runs the Damage event (`sim/battle.ts:2135-2155` [V]: a 0 amount passes the `targetDamage || targetDamage === 0` test and reaches `runEvent('Damage')`) and emits a damage line (`:2171-2188` [V]). Focus Band rolls `randomChance(1, 10)` before it tests lethality (`data/items.ts:2273` [V]). So `lethal` is not the draw mask. *(final read)* The module already does this: `crash_event` (`special_damage.py:372-387`) returns `applies & (hp > 0)` as the draw mask, zero amounts included, and the zero-crash regression exists (`tests/test_gpu_engine_gen3_special_damage.py:363-396`, lane 3 expects `True`). No module correction is owed; the wire draws on `applies` and saves on `draw & lethal`. A preceding handler that relays 0 stops later handlers, Focus Band included (`sim/battle.ts:929-937` [V]). A target already at 0 HP never reaches the Damage event (`:2139-2142` [V]).
2. **Species data and party order before W17.** No generated full species table exists yet. Beat Up needs the actual party order. HP and status alone cannot recover it, because Showdown swaps `side.pokemon` positions on switch-in (`sim/battle-actions.ts:145-153` [V]). Use the registered `party_order` leaf, or one authoritative installed-switch permutation (`gpu_engine/engine_request_order.py:147-156`). The decision is in `g07_volatile_bits.md` 1.3 (**CLOSED**: the `party_order` leaf, a completed permutation; Open §4). Verify the initial lead order and every installation.
3. **Beat Up uses the per-hit path.** Beat Up goes through M01's per-hit path, not `beat_up_apply_unsubstituted`. Apply Substitute, Endure, Focus Band, King's Rock, Update and last-hit bookkeeping on each hit (`data/mods/gen3/scripts.ts:431-492` [V], per-hit Update at `:472` [V]). With no eligible ally there is no damage and no crit or damage draw (`data/mods/gen4/moves.ts:72-78` [V]: `basePowerCallback` returns null without allies).
4. **Fury Cutter into Substitute and KO.** Against a Substitute, damage is calculated but `onHit` is suppressed, because the target is nulled (`sim/battle-actions.ts:1122-1125` [V], `:1255` [V]). A Pokémon KO'd by the hit still reaches `onHit` (`:1337-1339` [V]).
5. **Crash immunity is the resolved Fighting immunity.** Use the resolved Fighting immunity, including Foresight's `NegateImmunity`, not the plain type-chart product (`sim/pokemon.ts:2259-2276` [V]). Wonder Guard is not that immunity.
6. **State.** G07's `fury_cutter_mult` and `fury_cutter_turns` tick at residual, clear on departure and faint, and are copied by Baton Pass.

*Proof:* Low Kick at threshold boundaries and against a transformed target. Fury Cutter with hit, miss, Protect, Substitute, KO and Baton Pass. Beat Up with zero to six participants, a reordered party, status exclusions, Transform, Light Screen, different rolls per hit, a Substitute break and an early KO. Both kicks into miss, Protect, Ghost with and without Foresight, Wonder Guard, the target-half-HP cap, self-KO, and Focus Band survival.

### M15: Magic Coat and Snatch

*Batch:* W27-M15-wire (confirmed against the plan's batch list).

*Rules:*
1. **Snatch comes before move-specific Try gates.** Order: TryMove (`data/mods/gen3/scripts.ts:212-215` [V]), then the move's own PrepareHit, then Snatch's `onAnyPrepareHit`, then the original move's Try (`:292-304` [V]: `singleEvent('PrepareHit')` then `runEvent('PrepareHit')` then `singleEvent('Try')`). Do not reject the original user's Rest, Stockpile or Swallow before Snatch. Re-run the stolen move's gates for the snatcher. See X1.
2. **Reflectable spread moves are not single-target.** Growl, Leer, String Shot, Sweet Scent and Tail Whip are reflectable `allAdjacentFoes` moves. In singles they reach TryHit once per target (`data/mods/gen3/scripts.ts:232-254` [V]). Dispatch must not filter on target `normal` only. *(closure)* The module fix corrected that claim and the module reviewer CLOSED spread and team eligibility (`reflect_steal.py:39-46,59-69,179-194,214-224`; tests `:254-274,397-451`). The wire keeps the module's eligibility and adds no target filter. *(final read)* The Damp example is already gone from the module's post-Snatch list (`reflect_steal.py:71-78`); no module correction is owed. The requirement stands: Damp is `onAnyTryMove` (`data/abilities.ts:811-817` [V]), so it runs at TryMove, **before** Snatch.
3. **Snatch dispatches with fresh targets.** The stolen move runs as `useMove(move.id, snatchUser)` (`data/mods/gen4/moves.ts:1254` [V]), which picks a fresh target (`data/mods/gen3/scripts.ts:144-163` [V]; `sim/battle.ts:2534-2542` [V]). Aromatherapy, Heal Bell, Light Screen, Mist, Reflect and Safeguard affect the snatcher's side or team. Psych Up targets the opponent.
4. **Lifecycle and order.**
   - Both moves are priority +4 setters. Each is used once and clears after one turn.
   - Magic Coat runs after the original move passes accuracy, before natural-immunity rejection and Soundproof, and before Substitute. Its TryHit is in `:390-401` [V], after accuracy at `:386` [V].
   - The bounced copy has its own accuracy check and carries `hasBounced` (`data/mods/gen4/moves.ts:814-824` [V]).
   - Only Snatch takes the extra Pressure deduction, from the holder's Snatch slot, when it steals from a Pressure holder (`data/mods/gen4/moves.ts:1247-1252` [V]; `data/mods/gen4/abilities.ts:377-380` [V]).
   - Neither redirect is a fresh `runMove`, so neither increments `active_move_actions` (M11b.R2).
5. **State.** Bits 23 and 24 survive suspended mid-turn requests until the actual residual. They are cleared on departure and faint.
6. *(eighth pass)* **G9: an independent bounced accuracy coordinate (module reviewer, module-H verdict section 8). Binding text, SUBJECT TO THE REVIEWER'S WIRE-CHANCE REVIEW:**

   > W27 registers `bounce_accuracy [B,2] int32`, bound 100, fresh salt **4582575**, and saved `bounce_accuracy_draws [B,2] int32`. Index by the reflecting holder. Save and replay through suspended turns. The original actor's own accuracy event uses its original coordinate. Once Magic Coat consumes the volatile, construct the fresh `hasBounced` copy and run its complete accuracy pipeline with reversed source/target and current applicable modifiers. Read `bounce_accuracy[holder]` only when that copy actually reaches a numeric accuracy roll. A guaranteed hit or earlier failure consumes no bounced accuracy draw.

   - **Proposal H's reuse ruling is REJECTED** (reuse of the holder's `draws[H][6]` and other per-move columns for the bounced copy). Ordinary Magic Coat reasoning is not the exhaustive reachability proof required; it assumed the action is always a native setter, Metronome or Sleep Talk and extrapolated to all other per-move coordinates. No blanket exemption is granted.
   - The module reviewer found no existing use of salt 4582575 in the engine / design search. **Register it in G01 3.3 before consumption**, subject to the wire-chance review (G01 lists no spare salt; "Open design questions", conflicts).
   - The original accuracy check precedes Magic Coat's TryHit (`gen3/scripts.ts:380-399`); the copied move is a fresh `useMove` (`gen4/moves.ts:814-824`). Preserve each simulator call in the audit. This is outcome-law equivalence with an independent coordinate, not seed parity.
   - **Any other reflected effect needing a duration or random choice** needs a separate noncollision argument for its chosen coordinate; do not infer it from the accuracy proof.
   - **W27 stays alone in wave 12** and is BEHAVIOURAL (move interception). W25 (wave 13) owes the new-caller intersections.
   - *Proof (added):* native and called setters; original miss; reflected hit and miss; numeric versus guaranteed accuracy; reversed evasion / item modifiers; suspended execution.

*Proof:* Snatch against Swords Dance, Pressure, capped Stockpile, zero-layer Swallow, Rest, side and team moves, and Psych Up. Magic Coat with Toxic on hit and on miss, and a bounced miss. Thunder Wave into Ground. A sound move into Soundproof. Substitute. `allAdjacentFoes` moves. Tickle (bounced). Taunt, Disable and Spikes (not bounced). An already-bounced move, and Magic Coat expiring unused. Compare the actual caller history, PP and event order.

### I1: status and PP berries (Cheri, Chesto, Pecha, Rawst, Aspear, Persim, Leppa)

*Batch:* W09-I1-wire (confirmed against the plan's batch list in the verdict-A amendment).

*Rules:*
1. **New berries use the ordinary Update after recoil.** Gen 3's ordinary post-hit Update comes after recoil (`data/mods/gen3/scripts.ts:482-492` [V]: `applyRecoilDamage` at `:483`, Update at `:492`). Do not place the new berries at the existing `_lum_update` sites (`transition.py:2474-2475`), which run before recoil (`:2486-2487`). A recoil KO cannot consume a newly triggered Update-only berry. Lum's immediate AfterSetStatus path stays separate.
2. **Two more Update points.** Add the per-hit Update inside the **multi-hit loop only** (`data/mods/gen3/scripts.ts:472` [V]; *(closure)* an ordinary single hit has no per-hit Update, X1.3). Add the post-residual Update when no replacement request intervenes: residual at `sim/battle.ts:2868-2875` [V], then `makeRequest('switch')` returns before the Gen <5 `eachEvent('Update')` at `:2981-2990` [V]. Today Yawn's sleep (`transition.py:3059-3087`) has no later `_lum_update` before the request. Chesto must cure that sleep on the same turn. See X1.
3. **Leppa needs valid PP metadata.** Tables with Leppa enabled must have valid PP metadata for every populated move. *(closure)* The module now rejects missing, misordered and invalid PP rows, and has frozen-vocabulary tests for id 1 and Mail; the module reviewer ACCEPTED it (`berries.py:112-146`; tests `:141-175,180-218`). The wire builds its tables through that checked builder.
4. **State.** No new berry leaf. I1 clears M09b's Nightmare bit 18 on a sleep cure and uses M10's positional `last_item` (M10.R1, R3). Reset sleep bookkeeping on cure. No new draws.

*Proof:* each status berry with the right and the wrong condition. Pecha with the toxic counter. Rest then Chesto. Yawn then Chesto. Nightmare. Persim alongside a major status. Recoil KO. Contact status from a multi-hit move. Leppa with several empty slots, Pressure depletion, Transform and Recycle. Holders of the shared no-effect item and of Mail stay unchanged.

*Note on I1 citations:* the berry handler lines the verdict cites in its acceptance paragraph (`data/items.ts:300-309,...`, `sim/pokemon.ts:382-394,...`) are [NV]. None of them is a wire-time rule.

---

## Cross-batch (binding for every wire batch)

**X1. Hook order in the central step.** (Verdict B. The full combined order, with verdict A's hooks, is **X7**. Where X1 and X7 differ in detail, X7 governs. They do not contradict.)
1. Per move execution: **TryMove**, then **the move's own PrepareHit**, then **Snatch PrepareHit** (M15), then **the original move's Try gates** (M09d Spit Up and Swallow, Rest, and the other move-specific `onTry` gates the authors propose inserting near `transition.py:1274-1297`). (`data/mods/gen3/scripts.ts:212-215`, `:292-304` [V].) M15 must come before M09d and every other Try gate.
2. Then Invulnerability (`:322-327` [V]), immunity (`:333-340` [V]), accuracy (`:342-388` [V]), and TryHit, where Magic Coat runs (`:390-401` [V]).
3. **Update points** in Gen 3 (*(closure)* corrected):
   - (a) **per hit inside the MULTI-HIT loop only** (`:472` [V]). An ordinary single hit has **no** per-hit Update: it goes straight from `moveHit` to recoil and then (b) (`:477-492` [V]);
   - (b) **after recoil** for the whole move (`:482-492` [V]), skipped when `:490` returns;
   - (c) **end of action**, after every action **except** `start`, `switch` and `instaswitch`, and not when a replacement (`switch`) request is made first (`sim/battle.ts:2896` [V] defines `isSwitch`; `:2981-2990` [V]). After the residual action this is the post-residual Update;
   - (d) a successful **delayed (future-move) spread hit** has its own loop Update (`sim/battle-actions.ts:1030` [V]).

   M01 must expose per-hit Rage, berry Update, and last-hit Revenge/Counter inputs.

**X2. Shared random streams.**
- M11a Psywave and M11c's random-power moves use **one** G01 `random_power` stream, not separate samplers.
- M11d Beat Up uses M01's multi-hit columns.
- I4 must cover per-hit held effects (Focus Band, King's Rock) and kick crash survival (M11d.R1).
- M09a's Foresight must feed both Present's Ghost immunity and the kick crash immunity (M11d.R5).
- Verdict A adds: one `random_power` stream (X10), one final-stage multiplier pair (X9), and one item-aware accuracy function (X11).

**X3. Identity rule.** *(closure: split into two identities.)*
- **The executed active move.** M09c's Charge clear and M09d's Spit Up layer removal use **the move actually executed, not a failed Sleep Talk selection**. At AfterMove, `runMove` replaces its move with `battle.activeMove` when one exists (`sim/battle-actions.ts:367` [V]), which is the called move after a successful call. `transition.py:1248-1255` [V] sets `move = called` even when the Sleep Talk does not execute. A zero-PP selection never reaches `useMove` (`data/mods/gen3/moves.ts:572-577` [V]). AfterMove follows `useMove` for any executed move, whatever its result (`sim/battle-actions.ts:365-369` [V]).
- **Choice's ORIGINAL CALLER.** Choice lock is a different identity. Gen 3 inherits Gen 4's Choice Band, which adds `choicelock` at AfterMove (`data/mods/gen4/items.ts:33-40` [V]). `choicelock`'s Start records `pokemon.lastMove.id` (`data/mods/gen4/conditions.ts:119-125` [V]), and `lastMove` is written by `moveUsed` in `runMove` for the move the player chose (`sim/battle-actions.ts:348` [V]; `sim/pokemon.ts:925-935` [V]), not for the move a caller called. *(final read)* "The move the player chose" means **the outer move after OverrideAction**, not necessarily the submitted move id: an Encore OverrideAction replaces `baseMove` before BeforeMove and `moveUsed` (`sim/battle-actions.ts:284-292` [V]), so an Encore-overridden turn records (and Choice locks) the overriding move. So Metronome or Sleep Talk is locked, not the called move. M10.R4 already says this.
- **Scope.** Both identities are `runMove`-level. The switch-time Pursuit interception runs no AfterMove; it records `moveUsed` itself and applies Choice lock explicitly on success (X21).
- M11b Snore must not dispatch Sleep Talk.

**X4. Helper-name clash.** `gpu_engine/random_power.py:154` and `gpu_engine/special_damage.py:323` both define `resolve_power` [V at the time]. *(closure)* After the module fix, `special_damage.resolve_power` is at `:392` (module reviewer). *(final read)* It is now at `special_damage.py:401`. Call each one qualified by module (`random_power.resolve_power`, `special_damage.resolve_power`). Never use `from ... import resolve_power`. Pass each call the power resolved by the previous one.

**X5. State decisions.**
- *(closure)* **Two leaves are now accepted by the module reviewer, to be allocated by their wire batches** (`g07_volatile_bits.md` section 5.0): `disable_move [B,2,6] int32` (W10-M08-wire; X5 previously said "no leaf") and the saved `multihit_draws [B,2,20]` (W05-M01-wire; X22). *(seventh pass)* Substitute storage is **DECIDED** (X23): the existing whole-number `substitute_hp` is kept, with **zero added Substitute storage**, under the named difference G3-PSYWAVE-INTEGER-SUBSTITUTE. Everything else in "Open design questions" stays PROPOSED.
- *(fifth pass)* **The module reviewer has since ACCEPTED P1-P9** (M03's P1-P4, M13's P5/P6/P7a/P7b with corrections, I4's P8 and P9 at 15 columns), each **to be allocated by its wire batch** (`g07_volatile_bits.md` 5.0; "Open design questions"). The encoding of the existing `bide_source` gains a value (X25). *(sixth pass)* M12's two new history leaves are **ACCEPTED** (P14, allocated by W25; M12 section). *(seventh pass)* X23 is decided by the owner: no Substitute storage is added and none is pending.
- No bit collision (M09c 14-17; M09b Nightmare 18, which I1 clears; M15 23-24). Verdict A itself added no bit and no leaf. Since then the closure review accepted two leaves for verdict-A batches, `disable_move` (W10) and the saved `multihit_draws` (W05) (first bullet), and X10 requires a saved `random_power` copy whose allocation is still to be settled (*(seventh pass)* W03b or W15, whichever lands first; W03b registers it if W15 has not landed, W03b condition 2). Verdict A's batches otherwise use bits 3, 10, 12, 13 and 18-22, and the leaves already in `g07_volatile_bits.md` 1.2, `g04_side_conditions.md` and `g05_delayed_attack.md`. Neither verdict found an overlap.
- `active_move_actions` and `party_order` are registered in `g07_volatile_bits.md` 1.3 (the `party_order` choice is CLOSED: Open §4).
- `last_item` is `[B,2]` with the frozen vocabulary (`g09_item_state.md`).
- M04 supplies Magnitude/Dig. M05 supplies screens and Safeguard.
- Third review: no bit collision. M03 uses Defense Curl bit 11. M13 manipulates the existing Flash Fire bit 1 and interacts with Truant bit 8. I4 uses the existing flinch and Focus Punch gates and adds no bit. The leaves, counters and chance coordinates that the fix sessions proposed since are **not allocated**. They are listed under "Open design questions" (P1-P13) and in `g07_volatile_bits.md` section 5 ("PROPOSED, NOT APPROVED"), with a collision check. *(closure)* The exceptions are P11 (`disable_move`) and P12 (`multihit_draws`), which the module reviewer accepted (first bullet above), and P10, which is replaced by X23.

**X6. One-hit-KO with Lock-On against a semi-invulnerable target** (first reviewer, early finding on `gpu_engine/ohko.py`).
- In Gen 3 `tryMoveHit`, Lock-On's `onSourceInvulnerability` returns 0. This passes the `hitResult === false` check (`data/mods/gen3/scripts.ts:322-327` [V]).
- The OHKO block sets accuracy 30 and applies the level-fail **only if the target is not semi-invulnerable** (`:368-377` [V]).
- Then the Accuracy event runs, and Lock-On returns true (`:381-386` [V]).
- So a **lower-level** attacker locked onto a Fly/Dig/Dive/Bounce target skips the level check and hits.
- `ohko.accuracy(table, move, user_level, target_level, roll, *, ordinary_hit, sure_hit=False)` (`gpu_engine/ohko.py:72` [V]) has no semi-invulnerable input, so it always applies the level fail. It cannot represent this case.
- **Required:** an optional keyword `semi_invulnerable` (default False, so existing behaviour is unchanged) that skips the level check and the 30 + level-difference accuracy when true. Thread it in when the Lock-On (M09a) and semi-invulnerable (M04/W07) batches are wired. *(closure)* The module now has this input (see "Verdict A confirms X6" below); the line citation above is to the reviewed pre-fix version.
- **Proof:** a lower-level OHKO user under Lock-On against Fly and Dig targets. The same without Lock-On (miss through Invulnerability). The same against a non-semi-invulnerable target (level fail).
- **Verdict A confirms X6** (M02 item 1, M09a item 1). *(closure; this replaces "W07 lands the keyword")* **The semi-invulnerable input now EXISTS in the module**: the M02 module reviewer CLOSED it (`ohko.py:71-78,99-126` separate level failure, rolled miss and roll consumption, and the semi-invulnerable branch represents the lower-level Lock-On exception; the existing W02 reads `.hit`, `transition.py:1495-1496`, so the expanded named tuple does not break it). W07-M04 and W11-M09a **thread** it from the real state; they do not add it again. The `g07_volatile_bits.md` section 2 Lock-On bullet ("the OHKO level-fail branch still applies", INFERRED) and its open question 2 are **superseded** by X6. `gen3/scripts.ts:369` [V] skips the whole block for a semi-invulnerable target.

**X7. Combined hook order in the central step (verdicts A and B; binding).** Every wire batch places its hook at the numbered position below. Citations are simulator lines [V] unless marked. A position marked **UNCONFIRMED** was not traced to a line. The batch that uses it must trace it before relying on it.

*(closure) Scope.* Positions 1-3 and 14-15 belong to `runMove` only. They apply to an ordinary chosen action (including a locked or Encore-overridden turn and a Bide release dispatched from BeforeMove, which starts inside position 2). They do **not** apply to the switch-time Pursuit interception, which enters at position 4 through its own prologue (X21), or to a called, stolen or bounced move, which runs inside an outer action's position 4. Positions 4-13 apply to every `useMove`. Position 16 follows the whole action.

1. **runMove entry.** `activeMoveActions++` (`sim/battle-actions.ts:274` [V]) (M11b.R2). Not reached by the Pursuit interception (X21).
2. **BeforeMove** (`sim/battle-actions.ts:312` [V]). Handlers run by `onBeforeMovePriority`, highest first (`sim/battle.ts:419-425` [V]: order, then priority, then speed, then subOrder). Gen 3 sub-order:
   1. 100: Rage clear (`data/moves.ts:14578` [V]) and Grudge clear (`data/moves.ts:7918` [V]).
   2. 11: recharge (`data/conditions.ts:367` [V]; the Gen 4 callback `gen4/conditions.ts:126-132` [V] inherits the priority).
   3. 10: sleep (`gen3/conditions.ts:24` [V]) and freeze (`data/conditions.ts:96` [V]; the Gen 4 callback `gen4/conditions.ts:87-97` [V]).
   4. 9: Truant (`data/abilities.ts:5199` [V]). Gen 3 overrides only Truant's start and residual (`gen3/abilities.ts:244-265` [V]), so the priority is INFERRED inherited.
   5. 8: flinch (`data/conditions.ts:201` [V]).
   6. 7: Disable (`data/moves.ts:3703` [V]; Gen 3 and Gen 4 inherit the condition, `gen3/moves.ts:201-212`, `gen4/moves.ts:297-329` [V]).
   7. 4: Imprison (`onFoeBeforeMovePriority`, `data/moves.ts:9516` [V]).
   8. 3: confusion (`data/conditions.ts:179` [V]; the Gen 4 callback `gen4/conditions.ts:65-86` [V]).
   9. 2: attraction (`data/moves.ts:742` [V]).
   10. 1: paralysis (`data/conditions.ts:39` [V]; the Gen 4 callback `gen4/conditions.ts:7-20` [V]).
   11. 0: Taunt. Gen 3 deletes the priority (`gen3/moves.ts:632` [V]), and the callback is Gen 4's (`gen4/moves.ts:1422-1428` [V]). *(final read)* **Bide** is also at 0: its condition's `onBeforeMove` sets no priority in the base, Gen 4 or Gen 3 entry (`data/moves.ts:1292`, `gen4/moves.ts:105-112`, `gen3/moves.ts:61-64` [V]). Its branches:
       - **final turn** (duration 1): it calls `tryMoveHit` directly and returns `false` whether the hit succeeded or not; its early ends (no stored damage, no source, no replacement target) also return `false` (`gen3/moves.ts:64-98` [V]). The outer action then runs **MoveAborted** and exits (`sim/battle-actions.ts:312-321` [V]), and Bide's `onMoveAborted` removes it (`data/moves.ts:1326-1328` [V]);
       - **nonfinal turn**: `-activate` and the handler returns undefined (`gen3/moves.ts:99` [V]), so BeforeMove passes. If the move being run is Bide, its own `beforeMoveCallback` returns true while the volatile exists (`data/moves.ts:1276-1278` [V]) and ends the action **before PP deduction and `moveUsed`, with no MoveAborted** (`sim/battle-actions.ts:328-334` [V]). Another move (for example an Encore-overridden Metronome) runs normally.
       - The module already distinguishes these cases (`locked_moves.py:512-530`, `bide_before_move`).
   12. -1: Destiny Bond clear (`data/moves.ts:3514` [V]).

   A false or null result runs **MoveAborted** and ends the action (`sim/battle-actions.ts:313-321` [V]) (M04.R2, M08.R4, M09c Charge).
3. `beforeMoveCallback`, then PP deduction, or `cant ... nopp` (`sim/battle-actions.ts:328-349` [V]). *(closure)* **PP deduction is skipped for a hard lock**: when `getLockedMove()` returns a move, no `deductPP` runs and the source effect becomes `lockedmove` (`:336-347` [V]). `moveUsed` then records the move (`:348` [V]).
4. **useMove** (`sim/battle-actions.ts:365` [V]), Gen 3 `useMoveInner`. *(closure)* The Pursuit interception enters here directly, after its own `deductPP` and `moveUsed` (X21):
   1. Target selection and ModifyMove re-targeting (`gen3/scripts.ts:144-174` [V]) (M04.R1, M15.R3).
   2. Pressure DeductPP (`:196-210` [V]).
   3. **TryMove** (`:212-215` [V]).
   4. *(final read)* **Early `useMoveInner` returns are not MoveFail.** A null move or fainted user after ModifyMove (`gen3/scripts.ts:175-176` [V]), a missing target (`:190-194` [V]), a failed TryMove (`:212-215` [V]), no spread targets (`:232-237` [V]) and a lacking single target (`:262-267` [V]) each `return false` **before** position 13: no MoveFail, so no kick crash, and none of position 13's tail. Only an attempted hit whose `moveResult` stays false reaches MoveFail (`:276-279` [V]). Keep the two kinds apart for kick crash and for caller bookkeeping.
5. **tryMoveHit.**
   1. **The move's own PrepareHit**, then **Snatch PrepareHit**: `singleEvent('PrepareHit')` then `runEvent('PrepareHit')` (`gen3/scripts.ts:292-300` [V]).
   2. Then the **original move's Try gates**: Endeavor, Spit Up/Swallow, Focus Punch's lost focus, Rest and the others (`:302-304` [V]). A failure here consumes no accuracy draw and prints no miss (M11a.R2, M09d.R2, M15.R1).
   3. *(closure)* **Side / team / field early return.** A move whose target is `all`, `foeSide`, `allySide` or `allyTeam` runs **TryHitField** (`all`) or **TryHitSide** (the others) and then goes straight to `moveHit`, returning its result (`gen3/scripts.ts:306-320` [V]). It does **not** pass positions 6-9 (Invulnerability, immunity, accuracy, TryHit) or 10's multi-hit loop, recoil, post-move Update or AfterMoveSecondary in `tryMoveHit`; `spreadMoveHit` also skips the Substitute TryPrimaryHit for those targets (`sim/battle-actions.ts:1116-1120` [V]). A falsy TryHitField / TryHitSide result fails (`-fail` only for `false`).
6. **Invulnerability** (`gen3/scripts.ts:322-327` [V]). Only `false` misses, so Lock-On's 0 passes (X6). Natural immunity is computed next (`:329-340` [V]) but **not reported yet**.
7. **Accuracy** (`gen3/scripts.ts:342-388` [V]): stages through ModifyBoost (Foresight), then the OHKO block (`:368-377` [V]: level fail prints `-immune [ohko]` and returns with no draw; the block is skipped for a semi-invulnerable target). *(final read)* The stages are **computed for an OHKO move too**; the OHKO block then replaces the staged value with 30 + level difference only on the non-semi-invulnerable branch, so OHKO bypasses the **effect** of ordinary stages there, not their computation (on the semi-invulnerable branch the staged value is kept). ModifyAccuracy is skipped on both branches (`:378-380` [V]). Otherwise ModifyAccuracy (Bright Powder, Lax Incense, `:379` [V]). Then the Accuracy event (Lock-On, `:384` [V]). Then the roll, only if accuracy is not `true` (`:386` [V]). On a miss, natural immunity prints `-immune`, otherwise `-miss` (`:402-409` [V]). See X11.
8. **TryHit event** (`gen3/scripts.ts:391-397` [V]), by `onTryHitPriority`:
   1. **Protect**, priority 3 (`data/moves.ts:13988` [V]; Gen 4 body `gen4/moves.ts:1040-1055` [V]).
   2. **Magic Coat**, priority 2 (`data/moves.ts:10717-10719` [V]) (M15.R4).
   3. **Ability TryHit**, priority 0: **Sturdy** against OHKO (`data/abilities.ts:4684-4689` [V]), **Soundproof** (`gen7/abilities.ts:98-106` [V]), Wonder Guard (`gen4/abilities.ts:588-598` [V]), Flash Fire and Volt Absorb (`gen3/abilities.ts:65,268` [V]).
9. **Natural immunity reported** after TryHit passes (`gen3/scripts.ts:398-401` [V]). It exits before any SetStatus, so no status-ability reveal follows (W01.R2).
10. **Per-hit loop or single hit** (`gen3/scripts.ts:412-480` [V]). A multi-hit move runs the loop below. An ordinary single hit runs 10.3 once (`:477-479` [V]) and has **no** 10.4. For each multi-hit hit:
    1. stop if either side has 0 HP, or if the user is asleep and the move is not sleep-usable (`:431-432` [V]). *(closure)* "Sleep-usable" is the move's own flag **or** its source effect's (Sleep Talk calling a multi-hit move): `isSleepUsable = move.sleepUsable || dex.moves.get(move.sourceEffect).sleepUsable` (`:429` [V]). Keep this exception (M01.R6). A sleep cured mid-move does not stop the next hit;
    2. Triple Kick's later-hit accuracy (`:436-462` [V], X11);
    3. `moveHit` → `spreadMoveHit` (`sim/battle-actions.ts:1084-1196` [V]), in this order:
       - the move's own TryHit, for example Brick Break (`:1104-1106` [V]);
       - **Substitute** TryPrimaryHit (`:1115-1120` [V]; Gen 3 body `gen4/moves.ts:1309-1324` [V]). A Substitute hit nulls the target (`:1122-1126` [V]). *(closure)* **Recoil and drain for a Substitute hit happen here, inside TryPrimaryHit**, on the capped amount (`gen4/moves.ts:1319-1337` [V]: `applyRecoilDamage(damage, ...)` and the drain `heal`). `moveHit` then returns `undefined` for that hit (`sim/battle-actions.ts:1123-1124,1435-1436` [V]), so position 11 adds no second recoil. A Substitute result is `undefined`, not `false`: it does not stop the loop at `gen3/scripts.ts:466` [V];
       - damage and the Damage event (`sim/battle.ts:2155` [V]), whose handlers run by priority: Endure −10 (`data/moves.ts:4833` [V]; the Gen 4 body `gen4/moves.ts:430-440` [V] is INFERRED to inherit it), False Swipe −20 (`data/moves.ts:5154` [V]), Focus Band −40 (`data/items.ts:2271` [V]). *(closure)* Focus Band draws on **every** Damage callback its handler reaches, including non-lethal and zero amounts; a prior handler's zero relay stops it (M11d.R1, X19);
       - onHit (`:1147` [V]);
       - self drops (`:1157` [V]);
       - secondaries (`:1160`, `:1396-1408` [V]). *(closure)* The secondaries are sampled **after ModifySecondaries**: `runEvent('ModifySecondaries', target, ...)` builds the list (`:1400-1401` [V]), and then one `random(100)` is drawn per **surviving** secondary (`:1402-1403` [V]). Only a `false` target is skipped (`:1399` [V]). Behind a Substitute the target is `null`, so the event runs with no Pokémon target and the holder's Shield Dust does not take part: the roll is consumed, but nothing lands. Against a direct hit on a Shield Dust holder there is no roll (`data/abilities.ts:4229-4234`, module reviewer, [NV by the closure amendment's author]);
       - force switch (`:1165` [V]);
       - **AfterHit**, before **DamagingHit** in Gen <5 (`:1184-1191` [V]): AfterHit (Thief/Covet) needs an attacker with HP (`:1184`). DamagingHit then runs the contact abilities and *(closure)* **Color Change** (10.3a);
    3a. *(closure)* **Color Change** is a DamagingHit handler in Gen 3: Gen 4 removes its AfterMoveSecondary and installs `onDamagingHit` (`gen4/abilities.ts:54-65` [V]). It runs after AfterHit and before 10.4, only when the damage is positive, the target has HP and is active, the move is not Status, its type is not `???`, and the target does not already have that type (`:57-59` [V]). A later hit of the same move sees the changed type;
    4. **Update after each hit, multi-hit loop only** (`gen3/scripts.ts:472` [V]).
11. **Recoil** (`gen3/scripts.ts:482-484` [V]), then `gotAttacked` (`:486` [V]). *(closure)* Not again for Substitute hits (10.3). *(fifth pass; M12 verdict, W25 rule 5)* "Not again" means **recoil only**. `gotAttacked` **is** recorded after a Substitute hit: `:486` [V] tests the `tryMoveHit` target (`if (target && pokemon !== target)`), not the nulled per-hit target, so Substitute and qualifying status / zero-damage results are recorded. Do not exclude them from the Mirror Move record (M12.R5).
12. **Post-move Update** (`gen3/scripts.ts:492` [V]). It runs **only** when `:490` [V] has not returned: a move whose result is neither a number nor 0 skips it. Then AfterMoveSecondary (`:494-497` [V]).
13. `useMoveInner` tail (reached only by a move that got past the early returns of 4.4 *(final read)*): self-boost, user faint, then *(closure)* **if the move failed, MoveFail runs and `useMoveInner` returns immediately, with no AfterMoveSecondarySelf** (`gen3/scripts.ts:276-279` [V]; High Jump Kick and Jump Kick crash here, `gen3/moves.ts:360-381` [V]). Otherwise AfterMoveSecondarySelf (`gen3/scripts.ts:281-284` [V]).
14. **AfterMove** (`sim/battle-actions.ts:368-369` [V]), for any executed move whatever its result (X3). *(closure)* `runMove` only: not reached by the Pursuit interception (X21).
15. **Gen ≤4 Faint events** (Grudge, Destiny Bond), then `resolveFaints` and `checkWin` (`sim/battle-actions.ts:404-412` [V]). *(closure)* `runMove` only. For the Pursuit interception the Faint event fires inside `resolveFaints` (X21).
16. **End-of-action Update** (`sim/battle.ts:2988-2990` [V]), skipped when a switch request is made first (`:2981-2986` [V]). It runs after every action in Gen <5, not only after residual. *(closure)* It **excludes** the `start`, `switch` and `instaswitch` actions (`:2896` [V] `isSwitch`; `:2988` [V] `action.choice !== 'start' && !isSwitch`).
17. **Residual** (`sim/battle.ts:2868-2875` [V], `fieldEvent('Residual')` `:499-560` [V]). Ordering and the order numbers of each batch: X12.
18. **Post-residual Update.** Position 16 again, after the residual action: no Update if a replacement request intervenes.

*(closure)* The three positions this section listed as UNCONFIRMED are now settled:
- **Switch-time Pursuit does NOT go through `runMove`** (the earlier verdicts' requirement of AfterMove and `active_move_actions` on it is **reversed**; Grudge still fires). See X21.
- **Color Change** is at 10.3a, in DamagingHit after AfterHit and before the per-hit Update.
- **Mist versus Clear Body / White Smoke / Hyper Cutter:** at ordinary positive speed **the ability sees the capped deltas first**, and Mist sees what remains. See M09b.R2 for the rule and the public reveal sequence. *(final read)* Each ability's failure line names **that** ability and carries `[of] <target>` (M09b.R2).

**X8. Baton Pass copy mask and faint clears are a UNION.**
- M08, M09a, M09b and M09c each proposed **replacing** the mask at `gpu_engine/baton.py:42`, which is `LEECH_SEED | TRUANT` today (`g07_volatile_bits.md` 1.1 rule 1).
- **Single rule:** the mask is the bitwise OR of named per-group constants. Each wire batch adds its own group's constant with `|`. It never writes a literal mask and never removes another group's bits.
- Contributions, from the `g07_volatile_bits.md` 1.1/1.2 "Baton" column:

| Group (wire batch) | Bits added to the copy mask | Leaves copied | Not copied (cleared by departure) |
|---|---|---|---|
| existing | 2 `LEECH_SEED`, 8 `TRUANT` | existing leaves (`baton.py:37-53`) | 0, 1, 4-7 |
| M09b (W13) | 3 `ROOTED`, 19 `CURSED` | - | 18 `NIGHTMARE` |
| M03 (W06) | none (`baton.M03_BATON_COPY = 0`) | the five lock slots (`locked_move`, `locked_counter`, `locked_aux`, `locked_stamp`), `lock_clock`, `bide_damage`, `bide_source`, both stamps (`charge_stamp`, `recharge_stamp`) and the recharge payload `recharge_counter` | 11 `DEFENSE_CURL` |
| M08 (W10) | 22 `GRUDGE` | `taunt_counter` | 20 `TORMENT`, 21 `IMPRISON`, `disable_counter`, the `disabled` slots |
| M09a (W11) | 13 `LOCK_ON` | `lock_on_counter`, `lock_on_target` (no remap) | 10 `MINIMIZE`, 12 `FORESIGHT` |
| M09c (W14) | 14 `CHARGE`, 15 `MUD_SPORT`, 16 `WATER_SPORT`, 17 `RAGE` | - | - |
| F-CRIT (W18), listed for completeness | 9 `FOCUS_ENERGY` | - | - |
| M11d (W17) | - | `fury_cutter_mult`, `fury_cutter_turns` (INFERRED yes, M11d confirms) | - |
| M15 (W27) | - | - | 23, 24 (turn-local) |

- When all of these batches have landed, the mask is bits {2, 3, 8, 9, 13, 14, 15, 16, 17, 19, 22} = `0x4BE30C` = 4973324. Computed by hand from the table; check the constant in the test.
- Every batch adds a test that the bits from batches that landed earlier are still copied.
- **Faint:** Showdown clears every volatile on faint (`sim/battle.ts:2629` [V] `clearVolatile`). The faint clear at `transition.py:3135-3148` is likewise a union. Each group adds its own bits (M08 20-22; M09a 10, 12, 13; M09b 3, 18, 19; M09c 14-17; M15 23-24) and resets its own leaves. No batch replaces the list.

**X9. One final-stage damage multiplier pair (M04, M09a).**
- `mechanics.gen3_damage` gets **one** appended `final_num/final_den` pair (default 1/1), applied at the Gen 3 final `ModifyDamage` stage (`gen3/scripts.ts:126-127` [V]), after type effectiveness and before the random factor (`:130` [V]).
- W07-M04 adds it, for the Fly/Dig/Dive hit-through ×2. W11-M09a reuses it for Minimize's ×2 (`data/moves.ts:11940-11944` [V]).
- When both apply, the factors multiply into the one pair. No batch applies a second `final_damage` scaling or a second randomization (M09a item 2).
- Bounce's doubling is a BasePower change, not this pair (M04).

**X10. One random-power stream (M11a, M11c).**
- Psywave and Magnitude/Present use the single G01 `random_power` coordinate (`g01_multi_hit.md` section 3; repository `random_power.py:56-60,106-112` as cited by the reviewer).
- **Whichever lands first, the later Psywave batch or W15-M11c, registers the stream and its one saved `[B,2]` copy** exactly as G01 specifies; the other reuses it. One stream, one saved copy, no second sampler (X2, M11a item 3). W03 wires five moves, none of which draws `random_power` (section "W03 (five moves; Psywave deferred)", condition 2).
- **Pin the saved random-power coordinate across suspended actors too.** A queued actor whose Psywave, Magnitude or Present runs after a mid-turn request reads the same saved `random_power` value it would have read without the suspension (like `shed_skin_draws`, `g01_multi_hit.md` 3.2 rule 4). So `random_power` **needs a named saved `[B,2]` copy** restored on resume (`g01_multi_hit.md` 3.3's `random_power` row). ~~The copy's name and registered allocation are **not yet settled**: settling them is a gate of the later Psywave batch or W15, whichever lands first ("DECISION GATES BY WIRE BATCH").~~ *(eighth pass: superseded)* **Settled by W03b**, accepted by the reviewer at `0f82d18bcc`: `ChanceInputs.random_power` and the saved leaf **`BattleState.random_power_draws`**, both appended `[B,2] int32`, salt 2828427, bound 30300, replayed from the saved copy and cleared after completion (W03b verdict section 1; "W03b", "Amendment rulings"). W15 reuses both. The module's `SHARED_RANDOM_POWER` tuple (`formula_moves.py:66-68`) references the existing constants and function, makes no draw and establishes no second stream (module reviewer: no objection).

**X11. One item-aware accuracy function.**
- Every accuracy roll other than the ordinary first hit goes through the same function as the ordinary path: stages via ModifyBoost (Foresight drops positive evasion), then ModifyAccuracy (Bright Powder ×0.9, `gen4/items.ts:24-31` [V]; Lax Incense ×0.95, `gen3/items.ts:164-170` [V]), then the Accuracy event (Lock-On, `data/moves.ts:10424-10426` [V]), then the roll.
- This covers Triple Kick's later hits (`gen3/scripts.ts:436-462` [V]) and delayed impacts (`gen4/scripts.ts:122-177` [V] through `data/conditions.ts:419` [V]).
- **One-hit-KO moves share the function through its OHKO branch.** *(final read: "skips stages" corrected)* That branch still **computes** the stages, but on the non-semi-invulnerable branch replaces the staged value with 30 + level difference, so the stages have no **effect** there (X7.7); it skips ModifyAccuracy on both branches (so the items do **not** lower OHKO accuracy: `:379` is in the `else`, `gen3/scripts.ts:348-386` [V]) but keeps the Accuracy event (`:384` [V]) and X6's semi-invulnerable skip.
- The invulnerability input is the result **after** Lock-On's bypass, computed for the actual (source, target) pair (M07 item 1, M09a item 1).
- Per-hit and delayed survival (Focus Band, Endure) likewise share one implementation with I4 (W21).
- *Observation for W21-I4* (INFERRED from `data/items.ts:2273` [V] and `sim/battle.ts:2155` [V]): Focus Band evaluates `randomChance(1, 10)` **before** its HP and effect tests. So its draw is taken on every Damage event that reaches the holder, not only on lethal move damage. W21 must confirm this against the simulator before laying out the draw. *(closure)* **Confirmed by both closure reviewers**: Focus Band draws on every Damage callback its handler reaches, including non-lethal amounts and zero amounts (a zero crash still runs Damage, M11d.R1); a prior zero relay stops later handlers (`sim/battle.ts:929-937` [V]).

**X12. Residual order numbers and distinct tie assignments (M03, M07, M08, M09b).**
- The residual handlers are sorted by order (low first; none = last), then priority, then the holder's **speed**, then subOrder (`sim/battle.ts:419-425` [V], `:967-1020` [V]). Exact ties are shuffled (`:470-472` [V]).
- Because speed is compared before subOrder, the faster active runs all its order-10 handlers before the slower one (INFERRED from `:419-425`). A tie draw is needed only for handlers with equal order, priority, speed and subOrder.
- Every (order, subOrder) group therefore gets **its own** tie assignment from the `residual_ties` stream. No batch reuses another's tie bit or calls its handler sequentially after another batch's.
- *(closure)* **A tie group of more than two handlers needs a proper shuffle.** `speedSort` collects every handler that ties the current best and calls `prng.shuffle` on the **whole tied group** (`sim/battle.ts:452-472` [V]). Pairwise tie bits do not represent that for three or more handlers. A batch whose group can hold more than two tied handlers (for example several unnumbered-tail conditions on two equal-speed actives) either draws one uniform permutation of the whole group or proves that the order inside that group cannot change any outcome or public line. Seed-position parity is not claimed either way (X19).
- A duration-only condition ticks when its handler is reached (`sim/battle.ts:530-537` [V]). A missing order sorts last, with subOrder 2 for a Pokémon condition, 3 for a slot condition and 4 for a side condition (`:969-1001` [V]).

| Batch | Handler | Order / subOrder | Source |
|---|---|---|---|
| M05 (W04) | Reflect, Light Screen, Mist, Safeguard expiry (side) | 1, 2, 3, 4 | `gen4/moves.ts:1140,759,938,1178` [V] |
| existing | Wish | 7 | `gen4/moves.ts:1524` [V] |
| existing | weather | 8 (field) | `gen4/conditions.ts:144-159` [V] |
| **M09b** (W13) | Ingrain | **10/1** | `gen4/moves.ts:703-704` [V] |
| existing; **A2 (W23)** *(eighth pass)* | "ability" pair: Speed Boost, Shed Skin; **Rain Dish** | **10/3** | engine `residual_order.py:30-38` (proposal H); Rain Dish `gen3/abilities.ts:189-199` [NV here] (W23 section) |
| existing; **I2 (W19)**, **I3 (W20)** *(eighth pass)* | items: Leftovers, pinch berries, **Oran, Sitrus, the five flavour berries, Lansat, Starf** | **10/4** | engine `residual_order.py:30-38`, `items.py:180-189` (proposal H); Gen 3 berry overrides `gen3/items.ts` [NV here] (W19, W20 sections) |
| existing | Leech Seed | 10/5 | `gen4/moves.ts:741-742` [V] |
| existing | burn, poison, toxic | 10/6 | `gen4/conditions.ts:4-5,57-63` [V] |
| **M09b** (W13) | Nightmare | **10/7** | `gen4/moves.ts:991-992` [V] |
| **M09b** (W13) | Ghost Curse | **10/8** | `gen4/moves.ts:284-285` [V] |
| existing | partial trap | 10/9 | `gen4/conditions.ts:112-113` [V] |
| **M03** (W06) | Uproar | **10/11** | `gen4/moves.ts:1487-1488` [V]; Gen 3 inherits the condition (`gen3/moves.ts:643-650` [V]) |
| **M08** (W10) | Taunt | **10/15** | `gen4/moves.ts:1413-1414` [V]; Gen 3 inherits (`gen3/moves.ts:622-634` [V]) |
| **M07** (W08) | Future Sight / Doom Desire impact (slot) | **11** | `gen4/conditions.ts:134-137` [V]; the impact is the duration-3 expiry |
| existing | Perish Song | 12 | `gen4/moves.ts:1023` [V] |
| existing | Truant toggle | 27 | `gen3/abilities.ts:256` [V] |
| **M08** (W10) | Disable duration | **none (last)**, subOrder 2 | Gen 3 deletes Gen 4's 10/13 (`gen3/moves.ts:210-211` [V]) |
| **M03** (W06) | Thrash-family `lockedmove` | **none (last)** | `data/conditions.ts:257` [V] has no order |
| M03 (W06) | Bide, Rollout, Ice Ball | **none (last)**, Pokémon-condition subOrder 2; confirmed by both closure reviewers *(closure)* | The base conditions have no order (`data/moves.ts:1279-1285` [V] Bide, `:15414-15427` [V] Rollout, `:9289-9298` [V] Ice Ball). Reviewers: the inherited Gen 3/4 overrides add none (`gen3/moves.ts:57-101`, [NV by the closure amendment's author]). Bide's release is a priority-0 BeforeMove callback, not its residual handler |
| M09a, M11d | Lock-On, Fury Cutter durations | **none (last)**, subOrder 2; confirmed *(closure)* | Lock-On `data/moves.ts:10417-10427` [V] and its Gen 4 override `gen4/moves.ts:763-768` [V]; Fury Cutter `data/moves.ts:6328-6339` [V] and `gen4/moves.ts:540-551` [V]: no residual order in any of them. Duration-only conditions |

**X13. A stolen (Snatch) setter applies to the effective user.**
- Snatch re-runs the move as `useMove(move.id, snatchUser)` (`gen4/moves.ts:1254` [V]). Its target is picked fresh, and `self`/side moves resolve to the snatcher (`gen3/scripts.ts:151-154` [V]).
- Every setter writes to the **effective user's** side or volatiles: Reflect, Light Screen, Mist and Safeguard (M05 item 2), Ingrain (M09b), Stockpile/Swallow (M09d.R2), and Heal Bell/Aromatherapy (M15.R3).
- No wire batch may gate its setter on `caller_move == move` or on the original actor.

**X14. Berry Update inside the multi-hit loop, and after delayed and residual damage.**
- I1 (W09) Update-only berries are checked at X7 position 10.4 after **every** hit of a **multi-hit** move (`gen3/scripts.ts:472` [V]), at 12 after recoil, and at 16/18 after the action and after residual. *(closure)* An ordinary single hit has no 10.4: do not add a pre-recoil Update to single hits (`:477-492` [V]). Position 16 excludes `start`, `switch` and `instaswitch` (X1.3).
- Delayed impacts run their hit through `trySpreadMoveHit` (`sim/battle-actions.ts:616-652` [V]), so they reach the hit loop's Update (*(closure)* `sim/battle-actions.ts:1030` [V], on a successful delayed spread hit). Run damage-triggered updates and the victory check (`data/conditions.ts:425` [V]) before the next residual handler (M07 item 2).
- W05-M01 must expose the per-hit point. W09 must not add its berries only at the post-move site.

**X15. W01's certification rules bind every central-step batch.** W01.R1-R4 (below) apply to every later wire batch, not just W01.

*X16-X20 come from the third module review (M03, M13, I4) and the R1 ruling. Markings as above. [V] here means the third-review amendment's author re-opened the line.*

**X16. Locks and lifecycle are shared, not per batch.** The third review's list. Each pairing is one implementation, and the batch that lands second extends what the first wired. It does not write a parallel path.
- **M03 (W06) with M04 (W07): hard-lock selection.** A single `getLockedMove` decides. It is `priorityEvent('LockMove')` (`sim/pokemon.ts:970-973` [V]), and `twoturnmove` and `mustrecharge` also answer it (M03 fix session, `data/conditions.ts:317-319,377`, [NV] here). W06 wires the concurrent-lock choice (M03.R1, M03.R3), and W07 adds its charge to the same choice. Neither may give `charge_move` absolute precedence, as `transition.py:761-762` does today (citation from the reviewer and the M03 fix session; Open design questions P3).
- **M03 with M08 (W10): history and BeforeMove ordering.** A lock's executed move, the Encore OverrideAction (`sim/battle-actions.ts:284-292` [V]) and the `last_move` that Disable, Torment and Encore read follow one record. A lock's BeforeMove effects take their X7 position 2 slots.
- **M03 with M09b (W13) and I1 (W09): sleep and cure.** Uproar blocks sleep at **every** setter, including Rest, Yawn and Effect Spore (M03.R4). Its wake clears Nightmare (bit 18, M09b) and the sleep bookkeeping, as a berry cure does (I1.R4).
- **M03 with M11b (W12): action accounting.** A Bide release dispatched inside BeforeMove, a locked turn, and an Encore-overridden turn are each one `runMove` for `active_move_actions` (M11b.R2). A move called from a lock's caller is a `useMove` and does not increment it.
- **M03 with M12 (W25) and M15 (W27): called and stolen execution.** A caller (Metronome) can start a lock on a move the actor does not know (M03.R1, R3). A stolen move runs for the snatcher (X13).
- **M13 (W26) preserves the original move identity for M08.** An overwritten slot (Mimic, Sketch) is not reinterpreted as the move M08 recorded. `CopyResult.written` marks the overwritten slot. Clear its disabled/used state and invalidate Encore and history slot interpretations (M13.R3), and keep M08's recorded Disable id (Open design questions P11).
- **M11d (W17) party order is Assist's candidate order.** M12's Assist walks the party in Showdown's current `side.pokemon` order. So the `party_order` decision (Open design question 4) also binds W25.

**X17. Nested draws are independent.**
- M13's Conversion / Conversion 2 type pick and M12's caller pick (`assist_pick` / `caller_pick_chance`) **cannot share one sample** when Assist calls Conversion. Showdown samples the called move, then samples the type again independently (`data/mods/gen3/moves.ts:133,157` [V]). Two candidates at each stage with a shared draw would forbid half the outcomes (reviewer M13 item 2). The proposed separate coordinate is `conversion_type` (Open design questions P7b). The `caller_pick` row in `g01_multi_hit.md` 3.3 must drop Conversion and Conversion 2 when that is approved. *(fifth pass)* **P7b is ACCEPTED** (M13 design ruling): remove Conversion from G01's `caller_pick` consumers **before W26** and register the independent named suspended copy `conversion_type_draws` (G01 3.3 now shows both).
- The same rule applies to any other caller → callee pair that each sample: Metronome → Conversion, Sleep Talk → Conversion, and a caller's pick → a called lock's duration.
- **M03's duration reuse is reconsidered for overlapping caller effects.** The old claim "no other `draws[s][7]` consumer on a locked turn" is withdrawn (reviewer M03 item 1). The proposal is in P4. *(fifth pass)* **P4 is ACCEPTED**: an independent fatigue draw, salt **4358898**, bound 4, saved leaf `lock_fatigue_draws [B,2]`, with the residual block's suspension rules, registered before W06.
- Every independent draw consumed after a suspension is saved like `shed_skin_draws` (`g01_multi_hit.md` 3.2 rule 4).

**X18. The held item seen by later events is never cached for the turn.** M10 (W24) changes the held item mid-turn (Thief/Covet at AfterHit, Trick, Recycle, consumption). Every later reader re-reads the current holder and item at its own event:
- Focus Band at each Damage event;
- Shell Bell at AfterMoveSecondarySelf;
- Bright Powder and Lax Incense at each accuracy roll, including delayed impacts (I4 caller table row 3: "apply current evasion items at impact");
- Quick Claw at each speed sort;
- berries at each Update;
- *(fifth pass)* type-boosting items (for example Black Glasses) at each damage calculation, including the switch-time Pursuit intercept (X27).

The one exception is the simulator's own: King's Rock is decided from the user's item **at ModifyMove**, once per move (`data/mods/gen3/items.ts:140-150` [V]; I4.R2). A King's Rock stolen mid-move does not remove the secondary already appended.

**X19. I4's helpers are the ONE shared path.**
- `held_extra.accuracy_hit` is the item-aware accuracy path for M01 Triple Kick's later hits, M07 delayed impacts and M09a sure-hit (X11). The `future_attack.hit` and `multihit.later_hit_accuracy` revisions take its inputs as required keywords (fix-session reports, repository lines not re-verified here).
- `held_extra.focus_band_activates` (or `focus_band_event` where the draw/activation split is needed) and `held_extra.capacity` are the one survival path for:
  - M01 and M11d Beat Up per hit;
  - M02 OHKO damage;
  - M03 locked-move damage;
  - M07 impacts;
  - M11a False Swipe (post-cap damage);
  - M11d crash;
  - the existing Pursuit interception (`pursuit.py:89-99`, reviewer citation);
  - the confusion self-hit.
- No batch writes its own Focus Band or capacity arithmetic.
- **X11's Focus Band observation is confirmed by the I4 review** (item 2). The random check is the first operand, before the HP and Move tests (`data/items.ts:2273` [V]). A zero relay from an earlier handler stops the event first (`sim/battle.ts:929-937` [V]). *(closure)* So for every Move-effect Damage event, the draw mask of every caller above is "the Focus Band handler is reached", including non-lethal and zero amounts, never "the damage is lethal" (M11d.R1). The next bullet's treatment of non-Move events is unchanged.
- *(closure)* The existing Pursuit interception's survival goes through this path, and its intercept faint still fires Grudge (X21).
- Only Move-effect lethal events can activate. The engine therefore gives activation-capable events their own coordinates and reads no coordinate for non-Move events. INFERRED from `:2273`, and the reviewer's "independent coordinates are not evidence of identical seed consumption": seed-position parity is not claimed.

**X20. A success that changes a later draw in the same turn is declared in BOTH chance planners (R1 ruling, generalised).**
- Applies to every row any batch adds or changes whose **success** changes a random draw read later in the same turn:
  - an accuracy or evasion drop that lands before the opposing attack (primary `effects.target_boosts` and secondary `secondary.target_drops`);
  - a confusion (duration, the later self-hit check and its damage roll);
  - a flinch (its own roll, and the foe's already-declared coordinates becoming unread);
  - a status that adds a later draw (paralysis's full-paralysis check, freeze's thaw check, sleep, and the residual order of two statused seats);
  - and the new draws of the third review: lock fatigue confusion, Conversion's type, Focus Band's confusion and crash columns, and the per-hit contact columns.
- It must be declared in **both** `gpu_engine/chance_consumers.py` and `gpu_engine/phase_d_chance.py` (the latter is a copy of the former's consumer program).
- Test the draw-producing move **before** the consumer, in **both speed orders**, through the real `plan_for_state` of both planners. Do not supply the draws directly. Include a failure control (the effect's roll fails) and an immunity/ability control.
- Over-declaring a cut the step never reaches only splits a cell and is safe (INFERRED, R1 fix report). Under-declaring is a planner error.
- This extends W01.R1 (X15). R1 was blocked before merge for omitting Muddy Water and Octazooka's accuracy drops (R1.R1).

---

## Modules, verdict A (nine module batches) and the W01 central-step verdict

Same format as verdict B. Markings: [V] means this amendment's author re-opened the simulator line at the pinned export. [NV] means it is cited by the reviewer and was not re-opened. Repository lines are the reviewer's.

### W01: Soundproof by flag, Glare immunity (first change to the central step), generalised

*Batch:* W01 (verdict **AMEND**). Each rule below is generalised from what the reviewer required of W01 and binds **every later wire batch** (X15).

*Rules:*
1. **Chance inventory is complete for every new row.**
   - For each row a batch adds or changes, list every random draw the row can cause, including draws that **another, later actor** consumes. W01 example: `effects.confuse` adds the confusion duration draw (`data/conditions.ts:173-174` [V]) and the opposing later actor's confusion self-hit check (`gen4/conditions.ts:65-86` [V]), with its induced damage roll.
   - Stage changes that alter later accuracy (accuracy/evasion stages, `gen3/scripts.ts:348-366` [V]) join the reachable stage closure.
   - Update both `chance_consumers.py` and `phase_d_chance.py` (reviewer: `chance_consumers.py:312-320,343-351,399-402`; `phase_d_chance.py:364-372,395-403,451-454`).
   - Test with the draw-producing move **before** the consumer, in **both** action orders (W01: Confuse Ray before a status move; Sand Attack before a damaging move). Tests must not supply the draws directly.
2. **Public reveals on blocked and immune outcomes.**
   - The public hook runs on **every** outcome (success, ability block, natural immunity, miss, Protect), and its reveal follows the simulator branch actually reached. It must not run only on success.
   - Soundproof blocks at TryHit with `-immune ... [from] ability: Soundproof` (`gen7/abilities.ts:98-106` [V]). So a blocked Roar reveals Soundproof even though `phazing.py:57-60` stops it before `transition.py:2562`'s success-only hook (reviewer citations).
   - Natural immunity exits at `gen3/scripts.ts:398-401` [V] before SetStatus, so no status-ability reveal (Limber) follows. Glare has `ignoreImmunity: false` in Gen 3 (`gen3/moves.ts:335-338` [V]).
   - Test each blocked and immune public outcome with miss and Protect controls.
3. **Declared transition delta and anchors.**
   - Each central-step change declares its exact transition delta.
   - It updates the reviewed anchors while keeping their mutation controls (reviewer: `test_gpu_engine_runswitch_speed_transition_delta.py:182-192`, `test_gpu_engine_request_law_transition_delta.py:103`, `test_gpu_engine_terminal_closeout.py:119-121`, `test_gpu_engine_seismic_toss_components.py:112-114`).
   - Workers never edit pin values (README rule 7). The reviewer approves the exact replacements, and amended bytes need re-review.
   - A historical capture schema is not refreshed as if it were current source (`fresh200_storage_schema.json:6`).
4. **Merge gate.** The batch's own tests, the queued regressions, the delta/AST suites and the chance/source gates are green before merge. Representative simulator battle proofs are owed separately and are not replaced by unit tests.

*Proof (owed by W01):* Growl, Screech, Sing and Hyper Voice against a Soundproof holder. Roar against Soundproof (blocked, with the reveal). Glare against a Ghost (no Limber reveal) and against Ground (hits). Thunder Wave into Ground. Miss and Protect controls. Confuse Ray before a status move and Sand Attack before a damaging move, in both orders.

### M02: OHKO moves and Sturdy (Fissure, Guillotine, Horn Drill, Sheer Cold, Sturdy)

*Batch:* W02-M02-wire. Verdict: ACCEPT WITH NAMED CHANGES.

*Rules:*
1. **Semi-invulnerable exception.** See X6. On semi-invulnerable lanes, suppress `level_fail` and keep the staged/Accuracy-event result (`gen3/scripts.ts:368-386` [V]; Lock-On `data/moves.ts:10420-10426` [V]). Unlocked OHKOs still miss through Invulnerability (`:322-327` [V]). *(final read)* The keyword `semi_invulnerable` (default False) already exists in the module (X6), and the lower-level counterexample already exists (`tests/test_gpu_engine_gen3_ohko.py:204-220`). Do not add either again; the wire batches thread the real state into it (X6).
2. **Sturdy is a TryHit block, not a survival effect.** It goes after accuracy and Protect and before Substitute (X7 positions 7, 8, 10): Sturdy's OHKO `onTryHit` (`data/abilities.ts:4684-4689` [V]); Gen 4 and therefore Gen 3 delete its `onDamage` (`gen4/abilities.ts:493-497` [V]).
3. **Level immunity is not a miss in public.** Level failure prints `-immune [ohko]` (`gen3/scripts.ts:374-375` [V]). A miss prints `-miss` (`:406-407` [V]). A natural immunity prints `-immune` (`:398-404` [V]). The public path carries the distinction (W02's `.hit` alone loses it) or stays explicitly unproven.
4. **No draw** on level failure (it returns at `:375`, before the roll at `:386` [V]) or when accuracy is `true` (`:386` [V]).
5. **Accuracy is not item-modified.** OHKO accuracy is 30 + level difference and skips ModifyAccuracy (X11).

*Proof:* all four moves at equal, higher and lower levels. Rolls immediately around the boundary. Ice Sheer Cold. Ground and Normal immunities. Wonder Guard. Sturdy, including via Trace. Protect. Substitute at both HP caps. Endure and Focus Band. Contact. Lock-On against ordinary and charging targets.

*Notes:* Sheer Cold's lack of an Ice immunity (`data/mods/gen6/moves.ts:109-112`) and OHKO damage (`sim/battle-actions.ts:1660-1665`) are acceptance citations [NV]. The type check is at `gen3/scripts.ts:371` [V].

### M11a: formula moves (Eruption, Water Spout, Endeavor, Super Fang, Psywave, False Swipe)

*Batch:* W03-M11a-wire. Verdict: **AMEND**. *(fifth pass)* **Split, RULED YES by the reviewer:** W03 is written now for **five** moves (Eruption, Water Spout, Endeavor, Super Fang, False Swipe), and Psywave goes to a **later Psywave batch**. The binding contract is the section "W03 (five moves; Psywave deferred)" under "Fifth pass". The rules below still bind; R1 and R4 bind the later Psywave batch, not W03. Five admissions are **not** M11a's completion. *(seventh pass)* The later Psywave batch is **W03b** (section "W03b: Psywave (completes M11a)"); W03 remains the historical five-move batch, and W03b completes M11a.

*Rules:*
1. *(seventh pass; replaces the earlier fractional-state rule)* **Psywave against a Substitute truncates, under the named difference G3-PSYWAVE-INTEGER-SUBSTITUTE (X23, decided by the owner).** The simulator subtracts the unfloored callback damage from the Substitute's HP (`gen4/moves.ts:1313-1322` [V]); the Pokémon HP path clamps separately (`sim/battle.ts:2147-2162` [V]). The engine keeps whole-number Substitute HP and applies `min(substitute_hp, numerator // 100)` with **no minimum of one on Substitute damage** (X23 gives the rule, the public behaviour and the proof contract). Example of the difference (reviewer): at level 50, two 51% rolls deal 25.5 each; the simulator breaks a 51 HP Substitute, the engine leaves 1. **This rule binds W03b.** The module's exact numerator helper (`formula_moves.psywave_exact(...).numerator`) is a proof / rounding aid, not a requirement to implement fraction storage. The five-move W03 excluded Psywave and did not depend on X23.
2. **Endeavor's Try gate comes first.** It goes before Invulnerability, immunity, accuracy and Protect (`gen4/moves.ts:421-429` [V]: `onTry` prints `-fail` and returns null; `gen3/scripts.ts:302-304` [V] runs before `:322`). Failure consumes no accuracy draw and prints no miss. X7 position 5.
3. **False Swipe caps before Focus Band decides.** Damage-event priorities −20 (`data/moves.ts:5154-5157` [V]) before −40 (`data/items.ts:2271-2277` [V]). Do not merely clamp the final HP afterwards. See X11's Focus Band draw observation.
4. **One random-power stream.** Psywave draws from X10's stream.

*Proof:* HP scaling at fractional and minimum-BP boundaries. Endeavor at equal, higher and lower HP, and failure with no draw. Super Fang at odd HP and at 1 HP. Psywave at 50-150%, and repeated fractional hits. Immunity and Wonder Guard. False Swipe at 1 HP and against Substitute, Endure and Focus Band.

### M05: side conditions (Reflect, Light Screen, Safeguard, Mist, Brick Break)

*Batch:* W04-M05-wire. Verdict: ACCEPT WITH NAMED CHANGES.

*Rules:*
1. **Mist receives capped deltas.** `boost()` caps before TryBoost (`sim/battle.ts:2066-2068` [V]). Mist deletes only the negative entries that remain, and shows `-activate` only if it deleted one and the effect has no secondaries (`data/moves.ts:12093-12107` [V]). A stat already at −6 triggers no Mist activation. Test the partial-cap and fully capped cases. *(closure)* When the target also has Clear Body, White Smoke or Hyper Cutter, **the ability sees the capped deltas before Mist** at ordinary positive speed; Mist sees only what the ability left (M09b.R2). The module's post-ChangeBoost cap and fully-capped suppression (`side_conditions.py:253-276`) are correct (module reviewer).
2. **Pursuit and the screens / Safeguard.** Pursuit is Dark, so Special in Gen 3 (`gen3/scripts.ts:5-13` [V]). *(closure; corrected)* **Light Screen affects the interception's damage** (`gpu_engine/pursuit.py:80-86`; Light Screen's Special test, `gen4/moves.ts:751-756` [V]). **Safeguard, not Light Screen, gates its contact status** (`:95-99`; module reviewer, [NV by the closure amendment's author]: the Safeguard status handler was not re-opened). The module's Pursuit / contact and effective-user contracts (`side_conditions.py:55-65`) are correct (module reviewer).
3. **Called and stolen setters.** Remove the proposed `caller_move == move` requirement. A stolen setter sets the condition on the **snatcher's** side (X13; `gen4/moves.ts:1254` [V]; side targets `gen3/scripts.ts:228-231` [V]).
4. **Brick Break.** It does not shatter on natural immunity, miss or Protect: those exit at `gen3/scripts.ts:391-409` [V] before `moveHit`. It does shatter through a Substitute: its own TryHit (`sim/battle-actions.ts:1104-1106` [V]; `gen3/moves.ts:107-115` [V]) runs before Substitute (`:1115-1120` [V]).
5. **State.**
   - Four independent `[B,2]` counters, kept across departure and faint.
   - They expire at side residual orders Reflect 1, Light Screen 2, Mist 3, Safeguard 4 (X12), before Wish (7) and weather (8).
   - Map them **by name**: the helper tuple's Mist/Safeguard order differs from the state-field order.

*Proof:* turns 1, 5 and 6. Duplicate set. Critical hit and confusion. Pursuit. Both screens broken through Substitute but not on a miss, Protect or immunity. Status as primary, secondary, contact and Synchronize. Swagger. Yawn before and after Safeguard. Rest. Intimidate. Mist at stat caps. Called and stolen setters.

#### W04 early ruling *(seventh pass)*

Source: the reviewer's early W04 verdict, **"W04 — AMEND before merge"**: the numerical wiring and state layout are accepted; T1 and T2 are dispatched now; T3's interaction work needs an explicit closure batch. It is **an early design ruling, not acceptance of the forthcoming package or its receipts**. Repository lines are the reviewer's citations unless marked READ (opened by grep in this pass). Code state: **COMMITTED, NOT YET REVIEWED** is INFERRED from the branch's commit messages at the time of this pass plus the READ lines; "in the worktree, not committed" is INFERRED from the working-tree status at the time of this pass. Nothing was run.

- **T0 — ACCEPT.** M05.R5 is sufficient authorization; no further owner decision or proposals-table entry. The four counters `reflect_counter`, `light_screen_counter`, `safeguard_counter`, `mist_counter`, each `[B,2] int32`, **appended in that order**, are accepted (`state.py:116-123,176`). The **name-based mapping is mandatory**, because the helper tuple orders Mist before Safeguard (`side_conditions.py:88-89,156-163`). State: COMMITTED, NOT YET REVIEWED (wired by the side-conditions commit).
- **T1 — mandatory correction.** The host refuses **either** screen on the defender, regardless of damage category or critical hit (`set_posterior.py:553-554`); both device producers must do the same. Accept the insertions at `device_set_posterior.py:597-602` and `engine_device_law.py:225-238`, but **require the actual BattleState fields on production paths**, never treat a missing field as no screen:

  ```python
  screened = (
      (li.take(state.reflect_counter, r, foe) > 0)
      | (li.take(state.light_screen_counter, r, foe) > 0)
  )
  ```

  - Add `j.where(screened, bit('unvalidated:screen'), 0)` to `pre` and its `dsp.bit` equivalent to `common`. Upgrade old fixtures explicitly. Both leaves absent is accepted only for a declared legacy layout; never accept one absent.
  - **The mixed-run law's unreachable list drops `'unvalidated:screen'`** and that law's identity is regenerated. **The historical December declaration (`UNREACHABLE_REFUSALS`) is preserved.** E8 inherits the remaining calculator work; the device refusal is not deferred to E8.
  - Required controls: narrowing A's real `in_tree` and law 3's D7 and D8 reductions in both observer directions (D8 starting at shown 100%); Reflect and Light Screen separately; matching and nonmatching categories; critical hits; attacker-only screen and no screen as positive controls; refusal leaves evidence, likelihood and conflict unchanged; Brick Break (its successful strike and the next strike see zero screens; missed, Protected and immune attempts leave the next strike screened; include Substitute); Pursuit interception on pre-switch counters (`transition.py:824-841`; Reflect alone now, Light Screen numerics and refusal together when that restriction retires); mixed lanes and acting sides in one batch; existing refusal precedence kept.
  - State: **COMMITTED, NOT YET REVIEWED.** READ: `device_set_posterior.py:646` and `engine_device_law.py:236` add the `unvalidated:screen` bit; `src/pokezero/set_posterior_law.py:52` keeps the historical `UNREACHABLE_REFUSALS`, and `:58` defines `MIXED_RUN_UNREACHABLE_REFUSALS` without the screen refusal.
- **T2 — refuse-while-up: acceptable for W04 merge and for training admission, NOT for certification of those states by the native comparison planners.** Accept the six `future_state.py` insertions with this reason text: "Gen 3 side-condition durations are not yet validated by the native correspondence. Refuse any nonzero Reflect, Light Screen, Safeguard or Mist counter." The native fields exist (`future_state.py:172-173,631-644,682,792`); their correspondence is unimplemented and refused (`:868-870`); do not guess duration semantics. Real-state tests for both planners: zero leaves map; each nonzero counter on either side refuses; expired counters map again; partial layouts and malformed counters refuse; a setter whose successor carries a live condition makes the native law refuse the whole successor, never silently erase it. Refresh `ordinary_law.MAPPING_PINS['future_state.py']` and `conditional_law.MAPPING_PINS['future_state.py']` after review. If a training / search / evaluation consumer needs these native planners on live screens, a validated mapping becomes mandatory for that consumer. State: **COMMITTED, NOT YET REVIEWED** (READ: `future_state.py:33`, `SIDE_CONDITION_REASON`).
- **T3 — temporary restrictions accepted; named retirements required.** The pool-wide restrictions at `m05.json:17-31` stand until retired, and the `B00:brickbreak` retirement is justified.
  - **W04b, a closure batch BEFORE W05**, retires and replaces (not merely removes; `ported.py:305-317` retires whole conditionals) the W04 rules for:
    - Safeguard × secondary statuses / confusion: gate `secondary.apply` and `apply_chance_effects` before writes and downstream cures / reveals (`secondary.py:417-480,517-538`);
    - Safeguard × contact and Synchronize: gate the receiving side in `apply_contact` and `after_status_event` (`:248-285,303-338`), including reflected status, consumption and public ability masks; the shared contact implementation covers Pursuit too;
    - Mist × secondary drops: all three paths (SpD, Speed, `target_drops`), after ability guards and capping; self boosts / drops preserved;
    - Mist × Intimidate: gate `entry.run_switch_intimidate` (`entry.py:215-249`), preserving Intimidate's own activation and target-ability precedence;
    - Light Screen × Pursuit: pass `screen_flag(..., physical=False)` to the interception damage (`pursuit.py:80-86`); do not wait for W21.
  - **W25** retires the Sleep Talk / Metronome caller restrictions after effective-user / callee tests; **W27** retires the Snatch and conservative Magic Coat restrictions. The setters are not reflectable.
  - State: W04b is **not committed** when this pass was written: W04b-shaped edits (`secondary.py`, `entry.py`, `pursuit.py`, `ported/m05.json`, a new W04b test file) are in the worktree, not committed, and not reviewed. READ: `pursuit.py:89` passes `physical=False`.
- **T4 — v4 / v5: no new direct columns; v6 side-timer facts belong to E1.** "No model-facing consequences" is incorrect: screens already affect derived evidence (T1; `tier2.py:395-404,874-894`). E1 provides the actual v6 fact source, with this convention: a public carry `[B,2,4] int32` in **Reflect, Light Screen, Safeguard, Mist** order, in both the device and simulator-wire folds (remaining turns, or start turn plus active state); start at five on a successful side start only, decrement once per completed residual, clear on expiry or successful Brick Break (implement the decrement, not only start / end hooks); preserve pre-residual replacement requests and switch / Baton pauses; the live reader uses its own public counters (`showdown.py:3445-3459,4437-4446`), never dropped numeric columns, with post-residual replacement boundaries tested; eight observer-relative columns in `state.side_timers.v1`, own four then opponent four, divisor five (`v6_contract.py:778,841-846`), replacing the dangling two-screen source (`v6_fact_sources.py:73-78`); device world reconstruction preserves the counters or refuses (`device_public_world_state.py:492` restores only Spikes); replace the absence-of-any-screen-leaf assertion in `test_gpu_engine_gen3_w04_public.py:97-100` with a version-scoped observation assertion. E1's file ownership expands to the tracker and wire producers (`gen3-plan-v6/batches.json:313-319,383-389`); E8 supplies calculator-side screen composition.
- **Proof comparison — W04's obligation, not a pool refusal.** W04's proof closure implements it **before proof is awarded** (`gen3-plan-1/batches.json:106-108` assigns the comparator to W04). Update `move_proof_contract.COMPARED_SIDE`, `COMPARED`, `NOT_COMPARED` (`:1021-1031,1061`) and `move_proof._compare_full` (`:855-860`). Extend `effect_probe.cjs:159-166` to **export the four simulator `sideConditions[id].duration` values by name** (absent → 0) and **compare them by name** at each boundary. Missing duration data is a harness gap. Include a mutation that changes only a duration, by one. State: in the worktree, **not committed, not reviewed** (READ: `effect_probe.cjs:169` exports `side_durations` for the four ids; `move_proof.py:843` `_side_durations`).

### M01: multi-hit (Arm Thrust ... Twineedle, Triple Kick)

*Batch:* W05-M01-wire. Verdict: **AMEND**. W03 excludes Psywave and adds **no** chance stream. The first `random_power` consumer is the later Psywave batch or W15-M11c, whichever lands first (X10).

*Rules:*
1. **Per-hit contact draws.**
   - Arm Thrust, Comet Punch, Double Slap, Fury Attack, Fury Swipes and Triple Kick each need an independent contact event, and its resulting draw (for example sleep from Effect Spore), on **every** hit.
   - DamagingHit runs inside every `spreadMoveHit` (`sim/battle-actions.ts:1189-1191` [V]). The Gen 3 contact abilities roll there (`gen3/abilities.ts:20,46,55,175,202,224` [V]: Cute Charm, Effect Spore, Flame Body, Poison Point, Rough Skin, Static).
   - *(closure)* The draw layout is **accepted by the module reviewer** (Design 2): `multihit [B,2,20]` with its saved copy `multihit_draws [B,2,20]`, the per-hit coordinate table, totals, order and stop rules are in **X22**. W05 allocates the saved leaf.
   - *(closure)* Contact needs **positive real damage**, not merely a move that ran. Rough Skin and Color Change take no contact draw.
   - *(closure)* **Double Kick is contact** (`data/moves.ts:3944-3945`, module reviewer, [NV by the closure amendment's author]). *(final read)* The module already includes Double Kick explicitly (`multihit.py:72-75`, `PER_HIT_CONTACT_ROWS` at `:161`, the contact column at `:204`); no module change is owed. The wire keeps its existing count/damage coordinates and routes it through the same hit-1 / hit-2 contact selectors; it does not leave it on a single contact callback. Bonemerang and Beat Up need no contact draw.
   - Refusing the six moves is not completion.
2. **Triple Kick's later hits use X11.**
   - Use the item-aware function, including Foresight and Lock-On (`gen3/scripts.ts:436-462` [V]).
   - A later miss ends the loop (`:461` [V]) with no further draws.
3. **Update after each hit.**
   - Each hit fully resolves its secondaries, DamagingHit/contact, Color Change, berries and survival before the next hit (X7 position 10; Update at `gen3/scripts.ts:472` [V]).
   - Counter/Mirror Coat see the **last** qualifying hit (`:469-470` [V]). Shell Bell sums actual damage (`:471` [V]).
   - Recoil and the post-move Update run once, after the loop (`:482-492` [V]). Do not run the old post-move hooks twice.
4. **Twineedle.**
   - Twineedle rolls its 20% independently on each hit.
   - The roll is consumed even when a Substitute absorbs the hit: the target is nulled (`sim/battle-actions.ts:1122-1126` [V]), but `secondaries` skips only `false` targets and rolls `random(100)` per secondary (`:1396-1408` [V]).
   - *(closure; was INFERRED)* The poison is **not** applied behind the Substitute: a null target cannot receive it (confirmed by the module reviewer, `sim/battle-actions.ts:1122-1126,1255-1284,1396-1408`; [V] for `:1122-1126,1396-1408` by the closure amendment's author).
   - *(closure)* **Draw versus application, after ModifySecondaries.** The secondaries are sampled after `ModifySecondaries` (X7.10.3). Shield Dust removes non-self secondaries (`data/abilities.ts:4229-4234`, module reviewer, [NV by the closure amendment's author]), so a direct hit on a Shield Dust holder has **no** poison roll. Behind a Substitute the target is null, the holder's Shield Dust does not take part (`sim/battle.ts:791-794`; [V] at `:791-794` by the closure amendment's author), and the roll is consumed with nothing landing. For Twineedle: `drawn = ran & twineedle & (substitute_hit | ~shield_dust)`; `reaches_target = drawn & ~substitute_hit`. *(final read)* The module's `secondary_event` already implements this, with `shield_dust` a required keyword and that mask (`multihit.py:306-325`), and its tests cover the requested cases (`tests/test_gpu_engine_gen3_multihit.py:528-558`); no module change is owed. Apply the same draw-versus-application distinction to King's Rock at wire time.
   - *(closure)* **No King's Rock on Twineedle** (I4.R2). *(final read)* Already reflected: `g01_multi_hit.md:48,194` and the module docstring (`multihit.py:38-41`) exclude Twineedle from King's Rock; no correction is owed.
5. **Existing paths and suspension.** Keep the Bonemerang/Double Kick path. Save the new draws across an interrupted turn with a queued actor (`transition.py:715-727,3210-3211`). *(closure)* Restore **both** streams (`multihit` and `held_extra`) through suspension (*(final read)* the `held_extra` row is saved in a named saved `[B,2,N]` row at whichever width is approved; P9's former "not saved" is rejected; *(fifth pass)* the width is now ruled: `held_extra_draws [B,2,15] int32`, I4.R5), and amend `chance_consumers.py:211-215` and `phase_d_chance.py:263-267` rather than simply deleting their current refusal: the planners include the independent later hits, conditional sleep, held rolls and their stop predicates (X22).
6. **Counts.** The 2-5 distribution is `sample([2,2,2,3,3,3,4,5])` (`gen3/scripts.ts:419-420` [V]). The loop also stops when either side has 0 HP or the user is asleep and neither the move nor its source effect is sleep-usable (`:429-432` [V]; X7.10.1).

*Proof:* all eight count samples. Each member's contact classification. An early KO on either side. Sleep versus Sleep Talk. A Substitute breaking midway. Endure. Color Change. Berry threshold crossings. Per-hit contact procs. Both poison positions. Both later Triple Kick misses. Screens and held-item rolls. A resumed turn.

### M04: two-turn moves (Fly, Dig, Dive, Bounce, Skull Bash, Razor Wind, Sky Attack)

*Batch:* W07-M04-wire. Verdict: ACCEPT WITH NAMED CHANGES.

*Rules:*
1. **Complete target classification.**
   - Every real move needs a simulator-derived target entry, and absent entries are rejected. Missing targets silently disable the invulnerability checks; `generate_teams.cjs:75-81` emits none today.
   - Handle effective retargeting. Non-Ghost Curse becomes `self` (`gen4/moves.ts:271-276` [V]), and `useMoveInner` re-picks the target when ModifyMove changes it (`gen3/scripts.ts:163-174` [V]).
2. **Reuse `charge_move` / `charge_counter`.** Add no new bits.
   - Keep move-specific release distinct from the two-turn lock.
   - Clear on MoveAborted (`data/conditions.ts:320-322` [V]; `sim/battle-actions.ts:314` [V]), departure, faint and expiry (duration 2, `data/conditions.ts:290` [V]).
   - Verify the request/PP lock for a called move the actor does not know (`onLockMove` `:317-319` [V]; called-move target slot `:299-308` [V]).
3. **Release-only secondaries.** Bounce paralysis and Sky Attack flinch are 30% effects on release only. Keep Razor Wind/Sky Attack high crit (`critical.py:14-15`).
4. **Damage stages.** The Fly/Dig/Dive hit-through ×2 uses X9's pair. W07 adds the pair. Bounce's doubling is BasePower.
5. **Semi-invulnerable lanes feed X6.** *(closure)* The `semi_invulnerable` input already exists in `ohko.py` (X6); W07 **threads** it from the real charging state and does not add it again. The M04 module reviewer also CLOSED target classification and the raw-versus-post-Lock-On split (`two_turn.py:158-195,198-215,248-267`); W07 supplies `names` and the complete simulator target column.

*Proof:* charge and release for each move. Release aborted by status, flinch or Disable. Cancelled actions and weather. Switch, faint and called move. Every hit-through exception, including Magnitude. Ordinary misses. Lock-On. Thunder in weather. Skull Bash at +6. Gust versus Fly/Bounce where rounding tells them apart. Solar Beam unchanged.

*Notes:* the per-move data lines (`data/moves.ts:1718-1746,...`) are [NV].

### M07: delayed attacks (Future Sight, Doom Desire)

*Batch:* W08-M07-wire. Verdict: ACCEPT WITH NAMED CHANGES.

*Rules:*
1. **Impact path.**
   - The impact is the slot condition's duration-3 expiry at residual order 11 (`gen4/conditions.ts:134-137` [V]; `sim/battle.ts:530-537` [V]). It reaches `futuremove.onEnd` (`data/conditions.ts:400-419` [V]), then `trySpreadMoveHit`.
   - Gen 3 step order (`sim/battle-actions.ts:616-648` [V]): Invulnerability, type immunity, TryHit, TryImmunity, then accuracy through Gen 4's steps (`gen4/scripts.ts:112-177` [V]).
   - Use X11's function, including the current Foresight stage adjustment.
   - Pass the invulnerability result after Lock-On's bypass, not just the charging bit.
2. **Survival and exemptions.**
   - Focus Band's independent delayed roll comes before HP loss. `future_attack.py:226-235` cannot be the final HP writer once Focus Band is admitted. *(closure)* **The delayed pre-write split now EXISTS in the module**: the M07 module reviewer CLOSED it (`future_attack.py:235-276` requires the item, Foresight and post-bypass invulnerability inputs; `:279-330` separates Substitute absorption and the pre-HP-write damage from Focus Band; `apply_damage_no_item` is test-only). W08 **threads** it; it does not add it again. The integer Substitute portion must use the common Substitute storage operation (X23).
   - The impact gets no Endure (`gen4/moves.ts:434-438` [V]: `!effect.flags['futuremove']`), no Protect (its flags have no `protect`, `gen4/moves.ts:580` [V]) and no Wonder Guard (`gen4/abilities.ts:593` [V]: type `???` returns).
   - No type immunity applies (type `???`, INFERRED), and no normal typed contact effects.
   - Run damage-triggered updates and the victory check (`data/conditions.ts:425` [V]) before the next residual handler (X14).
3. **Identity and draws.**
   - `future_source` is a party identity.
   - Save the delayed accuracy and tie draws through suspended turns.
   - A use-time failure (an existing slot condition, `gen4/moves.ts:559` [V]; `gen3/moves.ts:221` [V]) neither replaces the existing attack nor consumes a damage draw: `getDamage` comes after the slot check (`:568` [V]).
   - Damage is stored at use (`:578` [V]) and never recalculated against a replacement.
   - A fainted target, or a target that is the source, is not hit (`data/conditions.ts:404-407` [V]).
4. **Residual ties.** Use X12 (order 11, slot subOrder 3).

*Proof:* both moves into resistance and immunity at use. Stats and screens changed afterwards. Duplicate slot. Source departure, source faint, and Compound Eyes. Replacement target. Accuracy boundaries and evasion items. Semi-invulnerability and Lock-On. Protect, Endure, Focus Band, Substitute. An empty or fainted slot. Simultaneous impacts with speed ties, and a lethal first impact.

### M08: restrictions (Taunt, Torment, Disable, Imprison, Spite, Grudge)

*Batch:* W10-M08-wire. Verdict: **AMEND**.

*Rules:*
1. **Imprison: a private legal mask and a separate observed request.**
   - Imprison calls `disableMove(id, true)` and sets `maybeDisabled` (`data/moves.ts:9509-9514` [V]).
   - For the last active Pokémon, the request shows hidden disables as enabled (`sim/pokemon.ts:1046-1048` [V], `:1113-1116` [V], `:1213-1220` [V]) and exposes `maybeDisabled` (`:1142-1147` [V]).
   - The choice validator uses the unhidden moves and returns a choice error (`sim/side.ts:629` [V], `:741-756` [V]).
   - Exposing the private mask leaks the imprisoner's moves.
   - *(closure)* **No-legal-slot exception.** When the actor has no enabled move with PP at all, the validator does **not** return a choice error: it substitutes Struggle (`sim/side.ts:709-720` [V]; Gen ≤4 sends `-activate ... move: Struggle` to that player only, `:712` [V]). Otherwise a rejected hidden choice updates that player's request with the disabled slot and its source (`:756-771` [V]). The module separates private legality, observed offers, rejected choices and forced Struggle (`restrictions.py:251-297`; module reviewer ACCEPT).
2. **Grudge fires at each actual faint event.** This includes the Pursuit intercept before the target departs. *(closure)* The interception is not a `runMove` (X21), so its Faint event fires in faint processing: `runPursuitActivation` calls `resolveFaints` when the Pursuit activated (`sim/battle-actions.ts:62-69` [V]), and Gen ≤4 `resolveFaints` runs `Faint` for each queued faint (`sim/battle.ts:2611-2615` [V]).
   - `onFaint` needs a Move effect that is not a future move, a living source and the source's then-current `lastMove` (`data/moves.ts:7904-7916` [V]).
   - Gen ≤4 Faint events run at the end of `runMove` (`sim/battle-actions.ts:404-410` [V]) or in faint processing (`sim/battle.ts:2611-2615` [V]).
   - A source that dies later from residual damage keeps the PP loss.
3. **Draw consumption is not success.**
   - *(closure; corrected, the earlier wording here was misleading)* **Disable's draw rule.** Disable's duration (`random(2,6)`, `gen3/moves.ts:207-209` [V]) is rolled in `addVolatile` before Start (`sim/pokemon.ts:2029-2032` [V]).
     - **No `lastMove`, or a `lastMove` of Struggle, fails BEFORE the duration draw**: the inherited `onTryHit` returns false (`data/moves.ts:3661-3668` [V]), so `addVolatile` is never reached and no roll is consumed.
     - **A present `lastMove` whose slot is missing, or whose first matching slot has 0 PP, consumes the duration roll and then fails Start** (`gen4/moves.ts:311-325` [V]: Start returns false when no slot matches, or when the first matching slot has no PP).
     - An existing Disable rejects before the roll (`sim/pokemon.ts:2006-2008` [V]).
     - The fixed module already implements this (`restrictions.py:300-324,351-384`, module reviewer ACCEPT).
   - Spite rolls `random(2,6)` before checking `lastMove` and reports the roll, not the capped deduction (`gen3/moves.ts:582-586` [V]).
   - Disable's +1 duration when the target will not move (`gen4/moves.ts:308-310` [V]) needs the real queue's `willMove`.
   - Disabled-move identity: *(closure)* **accepted by the module reviewer**: allocate `disable_move [B,2,6] int32` before W10 (zero neutral; reset at expiry, departure and faint; not Baton-copied). The existing `disabled` slot mask becomes derived from it. `g06_move_restriction.md:39,76-77` gives the Transform counterexample that needs the extra id. See `g07_volatile_bits.md` section 5.0.
4. **BeforeMove placement** (X7 position 2).
   - Disable (7) and Imprison (4) come after flinch (8) and before confusion (3). Taunt (0) comes after paralysis (1). The Grudge clear (100) comes before recharge (11).
   - Do not bypass MoveAborted cleanup.
   - Reuse bits 20-22, `taunt_counter` and `disable_counter`. Reset the disabled slots on departure and faint.
   - Baton Pass copies only Taunt and Grudge (X8).
5. **Residual.** Taunt is 10/15. Disable has no order in Gen 3 (X12).

*Proof:* same-turn faster restrictions. Every priority intersection. Duplicate and Hidden Power slots. Zero PP and duration edges. Transform. Encore, Choice, charge and Struggle. The Imprison hidden request and a rejected choice. Spite overdraw. Grudge with direct, contact and Pursuit KOs versus future, residual and self KOs. Baton Pass and departure.

### M09a: markers (Lock-On, Mind Reader, Foresight, Odor Sleuth, Minimize)

*Batch:* W11-M09a-wire. Verdict: ACCEPT WITH NAMED CHANGES.

*Rules:*
1. **Sure-hit by pair.**
   - X6's semi-invulnerable exception applies and propagates to Triple Kick's later hits and to delayed impacts (X11).
   - Sure-hit is computed for the actual (source, target) pair, not from a global side flag. Lock-On's handlers check that the move's user is the holder and its target is the locked target (`data/moves.ts:10421-10426` [V]).
2. **Minimize.**
   - Minimize does **not** guarantee hits in Gen 3: Gen 5 removes `onAccuracy` (`gen5/moves.ts:563-569` [V]).
   - Its ×2 for `minimize`-flagged moves (`data/moves.ts:11940-11944` [V]) uses X9's pair at the final stage (`gen3/scripts.ts:127` [V]), not a second randomization.
   - The four doubled moves are Astonish, Extrasensory, Needle Arm and Stomp (`gen3/moves.ts:27-30,261-264,454-457`, [NV] here, READ in G07; Stomp's flag line [NV]).
   - *(eighth pass; reviewer's wave-plan-v3 verdict, "W11 ruling")* **Posterior form RULED:** add `astonish`, `extrasensory` and `needlearm` to **both** the host and the device `CONDITIONAL_POWER_MOVES`, alongside Stomp. The conservative unconditional refusal is acceptable; a future precision improvement may narrow it. **Test all four against Minimized and ordinary targets.** This is an existing refusal mechanism, so W11 stays ADDITIVE ("Waves").
3. **Baton and lifecycle.**
   - Baton Pass copies only `LOCK_ON` and its two leaves, keeping the original target identity (X8).
   - Clear on holder departure, faint and expiry (duration 2, `data/moves.ts:10419` [V]).
4. **Foresight.** Foresight drops positive evasion through ModifyBoost (the stages at `gen3/scripts.ts:358-366` [V]) and removes Ghost immunity to Normal and Fighting. The handler lines are READ in G07 section 2 and [NV] here.

*Proof:* each setter against Protect and Substitute. Repeat failure. Target replacement and Baton Pass. Charge bypass plus a lower-level OHKO. Foresight against a dual-type Ghost, and with positive and negative evasion. All four doubled attacks, including misses. Body Slam as the negative control.

### M09b: residual volatiles (Ingrain, Nightmare, Ghost Curse, Memento)

*Batch:* W13-M09b-wire. Verdict: ACCEPT.

*Rules:*
1. **Three residual kinds with independent ties.**
   - Ingrain is 10/1, Nightmare 10/7 and Curse 10/8 (`gen4/moves.ts:703-704,991-992,284-285` [V]). They are not sequential end-of-turn calls (X12).
   - Reuse `ROOTED` and bits 18 and 19. Baton Pass copies `ROOTED` and `CURSED`, not `NIGHTMARE` (X8).
   - Keep the existing `state.py:245-252` and `phazing.py:59` behaviour.
   - Clear Nightmare on every cure and on every new sleep start (`gen3/conditions.ts:16-18` [V]). *(eighth pass; reviewer's wave-plan-v3 verdict)* **This is W13's own duty:** "W13 additionally clears Nightmare on every sleep cure and new sleep start" (the verdict's words). INFERRED reading: every cure and sleep-start site present in W13's base, not only sites W13 adds; batches that later add a cure or a sleep start (I1 / W09 berries, M03 / W06's Uproar wake; I1.R4, X16) apply the same clear.
   - *(eighth pass)* **`residual_ties` columns are FROZEN** (reviewer's wave-plan-v3 verdict, "Allocation freeze"): **0 Ingrain, 1 Nightmare, 2 Curse, 3 Uproar, 4 Taunt, 5 Disable, 6 delayed order-11 pair, 7 spare.** W08's open cell is resolved (column 6). Preserve the earlier residual tie sources (the existing `draws` / `effect` tie bits are unchanged).
   - No later-generation Ingrain grounding (`sim/pokemon.ts:2173`; *(closure)* confirmed by the module reviewer, [NV by the closure amendment's author]).
2. **Memento's reveal.** *(closure; REFUTES the earlier unconditional "side condition / Mist first")*
   - Check the Mist and ability reveal together before treating the public event as proven. Deltas are capped first (M05.R1).
   - **None of Mist, Clear Body, White Smoke or Hyper Cutter sets a TryBoost priority.** A grep of the pinned `data/` tree for `onTryBoostPriority` finds only two other handlers (`data/abilities.ts:1734`, `data/items.ts:1082`) [V]. Mist's condition (`data/moves.ts:12091-12108` [V]; Gen 4 override `gen4/moves.ts:934-941` [V] changes only its residual order), Clear Body (`data/abilities.ts:523-537` [V]) and Hyper Cutter (`:1941-1950` [V]) set none; their Gen 8 entries only change the rating (`gen8/abilities.ts:153-156,466-469` [V]). White Smoke's Gen 8 entry likewise (`:1195-1198` [V]); *(final read)* its base body's failure literal is at `data/abilities.ts:5496` [V] (the priority-free handler itself was not re-read here).
   - **The simulator compares SPEED before sub-order** (`sim/battle.ts:419-425` [V]: order, priority, speed, subOrder, effectOrder). A handler's speed is its holder's speed only when the holder is a Pokémon (`:1018-1020` [V]). The ability's holder is the Pokémon; Mist's holder is the Side, which has no speed (treated as 0). So **at ordinary positive speed the ability runs first**, on the capped deltas, and **Mist sees what remains**. Only on a speed tie does the side sub-order 4 come before the ability's 7 (`:989-998` [V]).
   - **Public reveal sequence for Memento (atk −2, spa −2) against a Mist side:**
     - **Clear Body / White Smoke:** the ability deletes every remaining negative delta and prints its **own** name *(final read: literals corrected)*: Clear Body prints `-fail <target> unboost [from] ability: Clear Body [of] <target>` (`data/abilities.ts:534-535` [V]); White Smoke prints `-fail <target> unboost [from] ability: White Smoke [of] <target>` (`data/abilities.ts:5495-5496` [V]). Memento has no secondaries. Mist then finds no negative delta and prints **nothing**. The ability can consume both Memento drops and so suppress Mist.
     - **Hyper Cutter:** the ability deletes the Attack drop and prints `-fail <target> unboost atk [from] ability: Hyper Cutter [of] <target>` *(final read: `[of]` added)* (`:1944-1948` [V]; the literal is at `:1947`). Mist then deletes the Special Attack drop and prints `-activate <target> move: Mist` (`data/moves.ts:12099-12106` [V]).
     - A capped stat removes its delta before either handler (M05.R1). If the ability leaves nothing, Mist prints nothing. If the cap leaves only Attack, Hyper Cutter consumes it and Mist prints nothing.
   - Test the reveal order and both final stages for each ability, with a capped-stat control.
3. **Ghost Curse.**
   - It pays half its maximum HP only after successful placement.
   - It bypasses Protect but not Substitute. Against a Substitute, Gen 4 deletes the volatile and onHit (`gen4/moves.ts:277-280` [V]).

*Proof:* odd and low HP. Trapping, drag-out and Baton Pass. Healing at full HP. Sleep reset, cure and berry timing. Ghost and non-Ghost Curse. Duplicate and lethal cost. Protect and Substitute. Memento against Mist, Clear Body, Hyper Cutter and capped stats. Simultaneous lethal residuals.

*Notes:* the move-body citations in the acceptance paragraph (`data/moves.ts:9623-9639,12714-12729,3286-3305,11638-11643`; `sim/battle-actions.ts:1251-1258,1346-1348`) are [NV].

---

## Modules, third review (M03, M13, I4) and the R1 chance-planner ruling

Same format. [V] means the third-review amendment's author re-opened the simulator line at the pinned export. [NV] means it was cited by the reviewer or a fix session and not re-opened. Repository lines are the reviewer's or the fix sessions', and were not re-verified unless marked. Every new leaf, counter and chance coordinate below is **PROPOSED, NOT APPROVED**. Each one is referenced by its P-number in "Open design questions". No wire batch codes against a P-item until the reviewer rules on it. *(fifth pass)* The reviewer has since ruled on P1-P9: all are **ACCEPTED**, to be allocated by their wire batches (M03.R8, M13.R8, I4.R5; `g07_volatile_bits.md` 5.0).

### M03: locked moves (Thrash, Outrage, Petal Dance, Rollout, Ice Ball, Defense Curl, Uproar, Bide)

*Batch:* W06-M03-wire (wave 7). Verdict: **AMEND**. The module amendment since then reports items 1-4 CLOSED at module level and the call sites WIRE-ONLY. *(fifth pass)* The reviewer's amendment closure: items 1 (concurrent locks), 3 (actual locked choice) and 4 (Bide/Uproar event sites, at helper level) **CLOSED**. Item 2 is CLOSED for confusion but **not** for the broader source-domain assumption, which led to a new blocking counterexample: the self-sourced Bide (X25, R7). **Design ruling: P1-P4 ACCEPTED** (R8). *(sixth pass)* Later module amendments extended the source domain and fixed the zero-crash relay; **M03 is now ACCEPTED and frozen until W06 / W07** (R9).

*Rules:*
1. **Concurrent locks are real; represent them or refuse them explicitly.**
   - The reviewer's reachable sequence:
     1. Metronome calls Uproar.
     2. A slower foe Encores Metronome.
     3. Next turn, OverrideAction turns the forced Uproar back into Metronome (`sim/battle-actions.ts:284-292` [V]).
     4. That Metronome can call Rollout or Thrash.
   - Gen 3 Metronome has no `failencore` (`data/mods/gen4/moves.ts:859-861` [V]; Encore's start test `:405-411` [V]).
   - `addVolatile` writes only its own key (`sim/pokemon.ts:2006-2031` [V]), so the first lock is not removed.
   - The locked move is `priorityEvent('LockMove')` (`sim/pokemon.ts:970-973` [V]). The M03 fix session INFERRED from stable sorting and handler insertion order that **the oldest present LockMove volatile decides**, `twoturnmove` and `mustrecharge` included. W06 confirms this by simulator comparison.
   - Representing them needs P1-P3. An explicit refusal is permitted pending proof, but it is **not** full-run completion.
   - The blanket claim "there cannot be another duration consumer on a locked turn" is withdrawn (P4).
2. **Bide and the confusion self-hit: accumulate, then abort and clear.**
   - Confusion damage has `effectType: 'Move'` and the holder as source (`data/mods/gen4/conditions.ts:77-84` [V]), so Bide's Damage handler adds it transiently (`data/moves.ts:1286-1291` [V]).
   - Confusion then returns false from BeforeMove (`:84` [V]). That triggers MoveAborted (`sim/battle-actions.ts:312-320` [V]), and Bide's `onMoveAborted` removes Bide (`data/moves.ts:1326-1328` [V]).
   - There is no 64-damage self release. Store no self source value: `bide_source` stays 0..5 or -1 (`g07_volatile_bits.md:73` unchanged). *(fifth pass: the last sentence is SUPERSEDED by X25.)* The confusion abort still holds, and is kept as a separate rule. But a self source **can** persist through a kick crash, so `bide_source` gains the value **6 = the holder itself**, and a release against it hits the holder (R7, X25).
3. **Wire the actual locked identity before priority, target and Focus Punch preparation.**
   - Use the module's `locked_choice`, not slot 0, which is a transport fallback. `transition.py:758-776` today substitutes only `charge_move` (reviewer citation).
   - Respect the later Encore OverrideAction. The overridden move keeps the original priority and gets a random target (`sim/battle-actions.ts:282-291` [V]).
   - Return **one** locked choice, not every duplicate slot (`sim/pokemon.ts:994-1005` [V]; `sim/side.ts:683-698` [NV]).
   - While any lock volatile exists, the turn is PP-exempt whatever move executes (module `pp_exempt`; M03 fix report).
4. **Bide release and the Uproar wake are their own event sites.**
   - **Bide** releases **inside BeforeMove** (base body `data/moves.ts:1292-1322` [V]; Gen 3 override `data/mods/gen3/moves.ts:64-98` [V] *(final read)*). It goes through `tryMoveHit` directly, not a normal `runMove` (`:1320` [V]; Gen 3 `:95`).
   - *(final read)* **Bide's branches** (X7.2 item 11, priority 0): the final BeforeMove returns `false` whether the hit succeeded or not, and so do its early ends (no stored damage, no source, no replacement target); the outer action then runs MoveAborted and exits (`gen3/moves.ts:64-98`, `sim/battle-actions.ts:312-321` [V]), and `onMoveAborted` removes Bide (`data/moves.ts:1326-1328` [V]). A nonfinal activation returns through BeforeMove, but the Bide move's own `beforeMoveCallback` (`data/moves.ts:1276-1278` [V]) ends the action **before PP and `moveUsed`, without MoveAborted** (`sim/battle-actions.ts:328-334` [V]). The module already distinguishes these cases (`locked_moves.py:512-530`).
   - The release pays no further PP. It respects ordinary accuracy, Protect, Ghost immunity and Substitute.
   - It retargets an inactive source to the current foe (`:1301-1308` [V]).
   - It emits no ordinary AfterMoveSecondarySelf, so no new King's Rock secondary and no Shell Bell (I4.R2).
   - **Uproar** wakes after a successful TryHit and the natural-immunity check, before Substitute and damage (X7 positions 8-10).
   - Sleep is blocked at **every** setter, including Rest, Yawn and Effect Spore (M03 fix report: Rest `data/moves.ts:14989`, Yawn `:21168`, Effect Spore `data/mods/gen3/abilities.ts:48-49`, `onAnySetStatus` `data/moves.ts:20260-20269`, all [NV] here).
   - The wake clears Nightmare and the sleep bookkeeping (X16).
   - Defense Curl is Snatchable and is not Baton-copied (`data/moves.ts:3436-3444` [NV]; `noCopy` at `:3442`, READ in G07).
5. **State and lifecycle.**
   - Bit 11 is uncontested. Clear every lock on departure and faint.
   - Uproar ticks at 10/11. Thrash family, Rollout, Ice Ball and Bide tick in the unnumbered residual tail (X12).
   - Preserve duration draws through suspension.
   - A new lock must not silently replace the existing charge/recharge, Encore, Choice or action-history rules (X16).
6. **Baton Pass and locks: PROPOSED, the reviewer rules.** The M03 fix session found that none of the five lock conditions is `noCopy`, so an Encore-overridden Metronome that calls Baton Pass hands the lock to the recipient (INFERRED reachable; its citations `data/conditions.ts:253-286`, `sim/pokemon.ts:1267-1274` are [NV] here). That contradicts the old "leave the leaves out of `baton.py`". X8's table has no M03 row until the reviewer rules (P1). *(fifth pass)* **RULED (R8):** Baton Pass copies the live non-`noCopy` locks with their ordering and payload, clears the departing holder, and does **not** copy Defense Curl. `copyVolatileFrom` skips only `noCopy` conditions and then clears the source (`sim/pokemon.ts:1267-1288` [V]). W06 adds an M03 row to X8 when it lands.
7. *(fifth pass)* **Bide's self source (X25).** A kick crash during a nonfinal Bide turn can leave a persistent self-sourced Bide. Represent it with `bide_source = 6` and a self-target release that hits the holder for twice the stored damage. Accumulate the crash amount that is left **after** higher-priority survival handlers. Keep the confusion abort separate (R2). Mark this *static inference: needs a forced comparison*.
8. *(fifth pass)* **Design ruling (reviewer, M03 amendment closure).**
   - P1-P3's slots and insertion stamps are sound.
   - **Oldest-answerer order is confirmed statically**: handlers of the same holder compare equal under `compareRedirectOrder` (`sim/battle.ts:428-433` [V]); collection order is stable (`:808-809`, `:1131-1140` [NV here]); and `priorityEvent` exits on the first non-undefined answer (`:960-965` [V], fast exit at `:929-937` [V]). The actual simulator comparison is still required.
   - **Baton**: as R6 above.
   - **External recharge**: preserve the actual external recharge answer, even though `LockedChoice.move = 0` is its transport representation.
   - **P4**: an independent fatigue coordinate. Salt **4358898** (G01's previously unclaimed spare), bound 4, named saved leaf **`lock_fatigue_draws [B,2]`**, with the same suspension rules as the residual block. **Registered before W06** (`g01_multi_hit.md` 3.3; `g07_volatile_bits.md` 5.0).
   - P1-P4 are **ACCEPTED BY THE MODULE REVIEWER, allocated by W06-M03-wire** (P3 is reused by W07). ~~P3's Baton treatment of the charge / recharge stamps stays **OPEN** (not stated by the ruling).~~ *(eighth pass: superseded)* P3's Baton treatment is **RULED** (gate G3 CLOSED): R10 below.
9. *(sixth pass)* **M03 ACCEPTED and frozen until W06 / W07** (reviewer's M03 amend-3 closure verdict; the zero-crash defect is from the M12-accept verdict section 2). Module `1052f64ea6:gpu_engine/locked_moves.py:530-544` uses the actual Focus Band activation and the relay mask `(hp > 0) & ~(band & (hp == 1))`, and `:557-559` keeps `crashed` as the separate event mask; tests `tests/test_gpu_engine_gen3_locked_moves.py:801-826` distinguish both zeroes (reviewer citations, [NV here]). **Binding W06 / W07 rule:**
   - **Pass M11d's `CrashEvent.applies`, not positive HP loss, into Bide's crash accumulation.** M11d already admits zero-amount crashes (`special_damage.py:351-364,372-387`, reviewer citation [NV here]; M11d.R1).
   - **Preserve the distinction between an initial-zero dispatch and an interrupted zero relay.** An initial zero reaches the Damage event (`sim/battle.ts:2135-2155` [V]) and Bide's handler, which records the source even when adding 0 (`data/moves.ts:1286-1291` [V]). A handler that **returns** a defined falsy value stops dispatch (`sim/battle.ts:929-937` [V]), as an activated Focus Band at 1 HP does.
   - **Add both to X25's forced comparisons.**
10. *(eighth pass)* **G3: Baton Pass copies both live stamps (module reviewer, module-H verdict section 6: ACCEPT copying both live stamps). Binding P3 text:**

    > On a successful Baton Pass, copy each live `twoturnmove` and `mustrecharge` payload and its corresponding `charge_stamp` or `recharge_stamp`, preserving its existing insertion order relative to all copied P1/P2 answerers. Copy the charge identity, remaining duration and applicable move-specific state, and the recharge duration. Copy or consistently rebase the insertion clock so new locks sort later. Do not restamp or restart the effects. An absent lock carries zero payload and stamp. Clear the departing holder; ordinary departure, faint, abort/removal and expiry clear stamps with their respective payloads.

    - Neither condition is `noCopy`; Gen 4's recharge override changes BeforeMove only (`data/conditions.ts:287-323,364-378`; `gen4/conditions.ts:126-133`; `sim/pokemon.ts:1267-1288`). The copy rule applies **if the effect is live**, even if an ordinary forced recharge prevents the holder from choosing Baton Pass. **Do not manufacture an impossible direct-recharge execution as proof.**
    - `baton.py:37-48` already copies the charge leaves; it lacks recharge. **Add both stamps and the live recharge payload.** Preserve the special external recharge answer (R8) despite transport move zero.
    - **W06 owns the lifecycle; W07 reuses it.** W06 adds the M03 row (with both stamps and the recharge payload) to X8 when it lands.
    - Cross-references updated in this pass: R8 above; "DECISION GATES BY WIRE BATCH" (W06 row); "Open design questions" (P3 row); `g07_volatile_bits.md` 5.0, 5.1 and 5.3 (P3 rows and findings).

*Proof:* both rampage lengths. First, middle and final miss, and Protect. Fatigue with sleep, Own Tempo and already confused. Both five-hit sequences with and without Defense Curl. Substitute. Soundproof and Ghost against Uproar. Each sleep setter. Bide with multi-hit and delayed damage, a failed release, a replacement source, the confusion abort, and 0 PP. An unknown called move. The Encore/Metronome concurrent-lock counterexample. *(fifth pass)* The self-sourced Bide proofs of X25. The oldest-answerer order. Baton Pass of live locks (with ordering and payload) and not of Defense Curl. The external recharge answer. The independent fatigue draw across a suspension.

*Notes:* the module now has one slot per volatile key (lockedmove 0, rollout 1, iceball 2, uproar 3, bide 4; READ grep `gpu_engine/locked_moves.py:106-117`). Its tests were rewritten by the fix session and were not run by anyone in that session.

### M13: copy and change (Mimic, Sketch, Role Play, Skill Swap, Conversion, Conversion 2, Camouflage, Psych Up)

*Batch:* W26-M13-wire (wave 27). Verdict: **AMEND**. Transform is an existing engine mechanism, not an M13 member. Only its interaction with Mimic and Sketch was reviewed. *(fifth pass)* The reviewer's amendment closure: **ACCEPT for freeze**. All five items are CLOSED. **Design ruling: P5 / P6 / P7a / P7b ACCEPTED** with the proposed semantics and the saved Conversion stream, subject to the registration corrections in R8.

*Rules:*
1. **Conversion 2 samples in `dex.types.names()` order, never sorted.**
   - Gen 3's type table is built child-first, with missing parent entries appended in the parent's order (`sim/dex.ts:724-731` [V]).
   - The M13 fix session traced the Gen 3 order as: Electric, Grass, Steel, Dark, Bug, Dragon, Fighting, Fire, Flying, Ghost, Ground, Ice, Normal, Poison, Psychic, Rock, Water. Its typechart line citations are [NV] here.
   - Reviewer anchors: against Electric the candidates are **Electric, Grass, Dragon, Ground**; against Normal they are **Steel, Ghost, Rock**.
   - The loop is `for (const typeName of this.dex.types.names())` (`data/mods/gen3/moves.ts:148` [V]). Struggle is read as Normal (`:147` [V]).
   - Emit the order in metadata, or use a pinned literal verified against that API. The module now carries a pinned literal (`copy_moves.GEN3_TYPE_NAMES`, fix report).
2. **Conversion's type draw is independent of the caller's pick** (X17). Showdown samples the type at `data/mods/gen3/moves.ts:133` (Conversion) and `:157` (Conversion 2) [V], separately from Assist's own sample. Do not pass `caller_pick` to Conversion. The proposed separate stream and its saved copy for suspended actors are P7b.
3. **Constructor PP Ups survive copying.**
   - Sketch starts with zero PP Ups, and its copied slot keeps that zero. A sketched 5-PP move has max 5, not 8, including after switch and Transform (reviewer citations `data/moves.ts:16564`, `sim/pokemon.ts:382-394`, `gen4/moves.ts:1217-1218`, `sim/battle.ts:2407-2412`, [NV] here).
   - `berries.py:155-168` infers PP Ups from the current move and must read immutable constructor provenance instead (P6).
   - A newly written slot clears its disabled/used state and invalidates stale Encore and history slot interpretations (X16).
4. **No silent overwrite of the Mimic restore record.**
   - Sketch can copy Mimic (no `nosketch`; reviewer `gen3/moves.ts:403-405`, [NV]). After the first Mimic has left the current slots, a second temporary Mimic is reachable.
   - Support several temporary restores (P5), or enforce the restriction explicitly. The fix session chose support because it did not check the admitted pools.
5. **History leaves are distinct from `last_move`.**
   - Conversion 2 reads `lastMoveUsed` (`data/mods/gen3/moves.ts:142-147` [V]), the use-time object (`gen3/scripts.ts:144-163`, [V] in the verdict-B amendment).
   - Keep it distinct from `last_move` (diagnostic caller identity, `gpu_engine/state.py:52`, READ), including failed calls, failed Sleep Talk selections and overwritten slots.
   - Beat Up is typeless, Hidden Power is resolved, Weather Ball follows the weather, and Struggle is Normal for Conversion 2.
   - Revert Transform **before** Mimic on departure and faint. Do not Baton-copy these leaves (P7a).
6. **Ability replacement order.**
   - Run Flash Fire removal and WeatherChange **before** installing the new abilities (reviewer citations `data/abilities.ts:100-103,553-556,1352-1354`, `sim/battle.ts:1357-1365`, [NV]).
   - Keep Truant's existing clock. Do not synthesise SwitchIn.
   - In Gen 3, Role Play and Skill Swap trigger no Intimidate and no Trace Start. Skill Swap does not publicly announce both abilities.
7. **Stolen Camouflage and Psych Up** apply to the effective user (X13). Psych Up copies all seven stages and not Focus Energy.
8. *(fifth pass)* **Registration corrections (reviewer's M13 design ruling).** P5, P6, P7a and P7b are **ACCEPTED BY THE MODULE REVIEWER, allocated by W26-M13-wire** (P6 earlier, by W09, if W09 needs it):
   - **`mimic_restore` is int8.** Standardise on int8 for the saved leaf. Cast writes explicitly, because the Mimic write can promote through the PP array. Test the registered dtype. It replaces 96 bytes per battle row (`mimic_slot` + `mimic_pp`) with 48, **net −48 bytes**, not zero. The M13/I4 registration fix reports the casts done in `copy_moves.py` (Mimic and Mimic revert) and a dtype test; that session ran nothing.
   - **`pp_ups` is immutable through Sketch, Transform and switch.** The `berries.py:155-168` calculation is not a valid substitute. W09 must either consume the registered contract where it needs it, or keep those histories refused.
   - **Conversion leaves `caller_pick`.** Remove Conversion from G01's `caller_pick` consumers before W26, and register its own named suspended copy (`conversion_type_draws`; X17).
   - **`lastMoveUsed` stays separate** from W10's `lastMove` identity (P7a; README "`last_move` semantics").
   - Still owed as **wire proof**: the effective ability End / WeatherChange ordering, the actual slot disabled/used reset, and Transform-before-Mimic restoration.
   - No further helper algorithm change is required.

*Proof:* every copy failure flag. Protect versus bypass, and Substitute. Hidden Power aliases. PP and Leppa. A temporary copy before Transform, departure and faint. Permanent Sketch. Multiple overwrites. Ability swaps with Wonder Guard, Forecast, Flash Fire, Truant and Natural Cure. Every Conversion 2 candidate rank after Electric and Normal. Typeless, Struggle, Weather Ball and Hidden Power history. Independent nested draws. Stolen Camouflage and Psych Up. All seven stages without copying Focus Energy.

### I4: held effects (Bright Powder, Lax Incense, Macho Brace, Quick Claw, Focus Band, King's Rock, Shell Bell)

*Batch:* W21-I4-wire (wave 22). Verdict: **ACCEPT WITH NAMED CHANGES**. Scope Lens belongs to F-CRIT (W18), not I4. *(fifth pass)* The reviewer's amendment closure: **ACCEPT for freeze**, items 1-4 CLOSED (item 4 at module level). **P8 ACCEPTED. P9 ACCEPTED at 15 columns** as the saved leaf `held_extra_draws [B,2,15] int32` (R5).

*Caller table (the reviewer's ruling; binding).* Which caller uses which helper, with what inputs:

| Caller (wire batch) | Interface as written | Required use |
|---|---|---|
| M01 multi-hit (W05) and M11d Beat Up (W17) | **Yes** | Hit selectors 1-6 use independent King's Rock and Focus Band columns (`held_extra` columns 0-5 and 6-11). Recalculate capacity and effects from the **current** HP, item and Substitute on each hit, and stop on an actual KO. The selector takes a Python integer: use a statically unrolled loop, or array indexing compatible with the chosen loop. The amended `_hit_column` also accepts a scalar or `[B]` array (I4 fix report). |
| M11d kick crash (W17) | **Activation helper yes; chance contract incomplete** | `focus_band_activates` takes the user's HP, item and damage. Allocate an explicit crash event, or formally define mutually exclusive reuse of the actor's unused hit-1 Band draw on a crashing miss. The fix session proposes a separate column 14 (P9). Both kicks pass a Move effect (`data/mods/gen3/moves.ts:360-365,375-380` [V]: `this.damage(..., source, source, move)`). |
| M07 delayed attacks (W08) | **Yes** | Column 12, independent and indexed by the **landing target's side**. Pass `enduring=False`. Check the actual Substitute and the current holder before HP loss. Both impacts are Move effects (reviewer `gen3/moves.ts:235-244`, `gen4/moves.ts:573-582,434-438`, [NV]). Apply the current evasion items at impact (`gen4/scripts.ts:122-169`; X11, X18). |
| M11a False Swipe (W03) | **Yes, with preprocessed damage** | Feed the damage **after** False Swipe's −20 cap, before Focus Band's −40 test. Never pass raw lethal damage to the activation helper. Keep Substitute separate (`data/moves.ts:5154-5157`, `data/items.ts:2271-2276` [V]; M11a.R3). |

*Rules:*
1. **Focus Band can save a holder from its own confusion self-hit.**
   - Gen 3 confusion calls `this.damage(..., {effectType: 'Move'})` (`data/mods/gen4/conditions.ts:77-83` [V]), which reaches the Damage event.
   - Supply an eligible self-damage draw: the fix session proposes column 13 (P9).
   - An activation **prevents** the engine's confusion self-KO cancellation at `transition.py:1209-1216` (reviewer citation).
   - The old prohibition at `held_extra.py:328-329` is removed (fix report).
2. **Draw is not activation, and event order is preserved.**
   - Focus Band's `randomChance(1, 10)` precedes the lethal and Move predicates (`data/items.ts:2273` [V]). Non-lethal hits and non-Move Damage events consume rolls without activating. *(closure)* So do zero amounts: a zero crash still runs the Damage event (M11d.R1).
   - A preceding zero relay (Endure at 1 HP, False Swipe's cap) stops later handlers (`sim/battle.ts:929-937` [V]).
   - **King's Rock** is appended during ModifyMove from the user's item at that time (`data/mods/gen3/items.ts:140-150` [V]), not from a post-hit item re-read. Its secondary can draw against a null (Substitute) target (reviewer `sim/battle-actions.ts:1123-1126,1396-1409`).
   - Preserve event order in the comparator. Forced independent coordinates are not evidence of identical simulator seed consumption (X19).
   - **No King's Rock flinch on Twineedle**: the Gen 3 list at `data/mods/gen3/items.ts:142` [V] has no `twineedle`. *(final read)* `g01_multi_hit.md:48,194` already excludes Twineedle from King's Rock; no correction is owed.
   - **Bide's release** goes directly through `tryMoveHit`, not ModifyMove (`data/moves.ts:1320` [V]). It inherits no new King's Rock secondary and no Shell Bell AfterMoveSecondarySelf (M03.R4).
3. **Quick Claw: sentinel −1, one shared draw.**
   - The roll is made when a move request is built (`sim/battle.ts:1832` [V]: `if (this.gen === 3) this.quickClawRoll = this.randomChance(1, 5)`), so lead entry has no roll. The `false` start value at `:273` is the reviewer's citation, [NV].
   - Keep the one battle-wide draw through resumed actions, the residual and replacement sorting. Priority still wins.
   - A fainted holder keeps its Quick Claw speed: `isActive=false` suppresses ordinary ModifySpe dispatch, but Gen 3 `hasItem` does not suppress inactive holders (reviewer citations `sim/battle.ts:1077-1079,2629-2632`, `sim/pokemon.ts:900-907,1918-1924`, [NV]).
   - Publish no fabricated Quick Claw activation line. The state leaf is P8.
4. **Alternate paths.**
   - Pursuit interception goes through Focus Band and Shell Bell (`pursuit.py:89-99`).
   - Every later Triple Kick roll and every future impact goes through `accuracy_hit` (X11, X19).
   - Preserve the existing no-item plane.
   - Gen 3 Minimize does **not** grant guaranteed accuracy (M09a.R2). The misleading comment at `held_extra.py:265` is corrected (fix report).
   - The residual guards limited to 10000 (`transition.py:2677,2691`) must admit 65535 and tied lucky holders.
5. **State.**
   - No volatile bit.
   - Register `quick_claw_draw [B]` and the final `held_extra [B,2,N]` layout in G01/G13, keeping salts 3464101 (`quick_claw`) and 4242640 (`held_extra`). The fix session's N = 15 is proposed (P8, P9). *(final read)* Whichever N is approved, the row has a **named saved `[B,2,N]` copy restored on resume** (X17, M01.R5, X22); P9's former "not saved" is rejected.
   - *(fifth pass)* **RULED.** P8 (`quick_claw_draw [B]`, sentinel −1) is **ACCEPTED**. P9 is **ACCEPTED** with one mandatory change: use the **15-column** layout the module implements, registered as the saved leaf **`held_extra_draws [B,2,15] int32`** and restored through suspension. That is 30 retained int32 per battle row, and **70** combined per-turn M01/I4 coordinates. The "drawn fresh per step, not saved" wording is rejected, and so is `g13_nature_quick_claw.md:48`'s (the M13/I4 registration fix reports that g13 is corrected). Both are **ACCEPTED BY THE MODULE REVIEWER, allocated by W21-I4-wire**, or by an earlier batch that enables a held branch (W05, W08, W17; W03 does not: W03 condition 4).
   - *(fifth pass)* **False Swipe's relay rule.** False Swipe still feeds the post-cap relay with `eligible = focus_band_reached`. Do not infer draw consumption from activation alone. A reached non-Move handler is still a simulator draw, even where the engine omits an outcome-irrelevant coordinate.
   - The cached accuracy table is lazy. No import-time battle mutation was found.

*Proof:* literal fractional and integer accuracy thresholds. Hustle, Compound Eyes and Sand Veil. Later Triple Kick hits and delayed impacts. Macho Brace rounding. Quick Claw at lead, turn one, replacement and residual, and in ties. Every survival caller above, plus confusion and Pursuit. 1 HP and Endure. King's Rock on double-secondary moves versus Shield Dust, Inner Focus and Focus Punch. A Substitute break. Shell Bell with overkill, partial-hit sums, recoil and a recoil KO.

*Notes:* the I4 fix session left open whether Bide's **charging** use (in the King's Rock list, through ModifyMove) consumes a King's Rock roll in the simulator. W21 traces it.

### R1: secondary rows (rows-only batch, wave 1): the chance-planner ruling

*Batch:* R1 (rows-only, `gpu_engine/secondary.py`). Verdict: **ACCEPT WITH NAMED CHANGES**. It binds every wire batch through X20.

*Rules:*
1. **Secondary accuracy drops are declared in both planners. Blocking before merge.**
   - Muddy Water and Octazooka lower accuracy through `secondary.target_drops`: `data/moves.ts:12417-12420` [V] Muddy Water (entry at `:12408` [V]), `:12955-12958` [V] Octazooka (entry at `:12945` [V]).
   - The W01 amendment declared only `effects.target_boosts`.
   - The R1 fix session added the term at `gpu_engine/chance_consumers.py:331` and `gpu_engine/phase_d_chance.py:383` (READ by grep here, both lines present). Mud-Slap, outside the 37 rows, gains the same cut.
   - Test a **successful drop before the opposing attack**, in both orders, with failure and immunity controls. Clear Body, White Smoke and Keen Eye delete accuracy drops; Hyper Cutter does not (R1 fix report, citing `data/abilities.ts:523-537,5484-5498,1941-1950,2260-2269`, [NV] here).
   - That session's planner tests depend on the authored fixture and the FAKE native module. It ran none of them.
2. **Oracle membership.** The extended secondary oracle is independent for values, not for membership. Keep a fixed required-id assertion for the original catalogue, so a deletion cannot shrink both sides silently. The R1 fix added an 18-id `REQUIRED` list to `tests/gpu_secondary_oracle.cjs` (ids INFERRED from `secondary.py:23-44`, per that report).
3. **Pins.** Exactly eight replacements are approved *(final read: "six tables" corrected)*: **seven** `secondary.py` pin replacements plus **one** `engine_secondary_status_callbacks.py` pin replacement, eight in all, as the approved R1 source verdict lists them (reviewer's citation of that verdict at `:49-52`; the verdict file is not in this repository and was not re-opened here). No other cumulative pin is approved, and this note grants **no additional pin changes**. The R1 chance fix changes `chance_consumers.py` and `phase_d_chance.py`, so their pins need a **new** approval (README rule 7). Workers never edit pin values.

*Proof:* the three unresolved public-status cases and battle comparisons remain unproven (verdict).

---

## Closure reviews (modules A and B) and the two design rulings

Two module closure reviewers CHECKED this document, as of its second pass, against the pinned simulator. Their corrections to existing rules are applied in place above and tagged *(closure)*. This section holds their new cross-batch items. [V] here means the closure amendment's author re-opened the simulator line. Repository lines are the reviewers', at the reviewed fix versions, and were not re-verified.

*(fifth pass)* *Later closures (the reviewer's W03-split / amendment-closure verdict and the M12 verdict):* M13, I4 and M01 **ACCEPT for freeze** (M01: Twineedle, Double Kick, and the order and chance documentation CLOSED; P12 stands). M11b, M09c, M11d and M15 are **ACCEPT, frozen until their wire batches**. *(sixth pass)* **M03 ACCEPTED, frozen until W06 / W07** (M03.R9; the self-source counterexample is X25). **M12 ACCEPTED, frozen** (M12 section). R4 is **AMEND** (X27). These are unit evidence only.

*Module closure status (reviewers' verdicts; unit evidence only, not wire, simulator, public-event or device parity):* M02, M09a, M04, M05, M07, M08 ACCEPT; *(eighth pass)* **M09d ACCEPT WITH NAMED CHANGES (modules-B verdict)**: both named changes are wire contracts, carried as M09d.R1 and R2; no module fix was owed, so there is no closure verdict (G7 CLOSED; M09d *Batch* line); M11a ACCEPT at helper level (*(seventh pass)* X23 is decided by the owner as a named difference; Psywave is wired by W03b); M01 AMEND (the Twineedle draw witness, M01.R4); M11b, M09c, M15 CLOSED with documentation corrections (M11b.R2, M09c.R2, M15.R2); M11d resolved immunity CLOSED, crash-event mask incomplete (M11d.R1); I1 and M10 ACCEPT. *(final read)* The final reader's source check found the module fixes these statements asked for already present: the M01 Twineedle witness and Double Kick contact (M01.R1, R4), the M11d zero-crash mask (M11d.R1), and the M11b, M09c and M15 comment corrections. Those are source checks, not a new behavioural closure receipt.

**X21. Switch-time Pursuit goes through `useMove`, NOT `runMove` (both closure reviewers; one retracted its own earlier ruling).** This **reverses** every earlier rule that said the interception runs `runMove`, increments `active_move_actions`, or runs AfterMove (M09c.R2, M11b.R2, X7, `g07_volatile_bits.md` 1.3).
- Gen 3 overrides the inherited Pursuit condition (`data/mods/gen3/moves.ts:478-521` [V]); the base move's path is not used. Its `onFoeBeforeSwitchOut`:
  1. checks eligibility (target location, frozen or asleep source, Truant, adjacency, HP, an Encore on another move) and **cancels the source's queued action** (`:489-497` [V]: `this.queue.cancelMove(source)`);
  2. prints the `-activate ... move: Pursuit` line once (`:498-501` [V]);
  3. **deducts PP** itself (`:514` [V] `source.deductPP`);
  4. **records `moveUsed`** (`:515` [V]), so `lastMove` becomes Pursuit;
  5. calls **`this.actions.useMove`** (`:516` [V]), which runs X7 positions 4-13;
  6. **applies Choice lock explicitly on success**: `if (useMove(...) && source.getItem().isChoice) source.addVolatile('choicelock')` (`:516-519` [V]).
- It does **not**: increment `activeMoveActions` (only `runMove` does, `sim/battle-actions.ts:274` [V]); run the ordinary BeforeMove or MoveAborted (`:312-321` [V]); run the ordinary AfterMove (`:368-369` [V]); or run `runMove`'s Gen ≤4 Faint loop (`:404-410` [V]). Consequences: no Charge clear (M09c.R2), no Rage or Grudge BeforeMove clear, no count for Fake Out (M11b.R2), and no AfterMove Choice lock (the explicit one above replaces it).
- **Grudge still fires** when the intercept faint is processed: `runPursuitActivation` calls `resolveFaints` when the Pursuit activated (`sim/battle-actions.ts:62-69` [V]), and Gen ≤4 `resolveFaints` runs the `Faint` event (`sim/battle.ts:2611-2615` [V]) (M08.R2).
- Inside `useMove`: Light Screen affects the interception's damage, and **Safeguard**, not Light Screen, gates its contact status (M05.R2). Survival goes through I4's shared path (X19). Shell Bell is at AfterMoveSecondarySelf inside `useMoveInner`, so it is reached (I4.R4).
- **Scope of "the move actually executed" (X3) and of the hook order (X7):** both are `runMove`-level for positions 1-3 and 14-15. Every batch that adds a hook at those positions states whether it also applies to the interception. By default it does not.
- *Proof:* the interception with Charge active (Charge kept), with Choice Band (locked on success only), followed next turn by Fake Out (count unchanged), with Grudge on the fainting target, and against Light Screen and Safeguard.

**X22. Multi-hit per-hit coordinates (Design 2; ACCEPTED allocation, corrected event contract).** The module reviewer accepted the 20-column `multihit` layout and its saved copy `multihit_draws [B,2,20]` (W05-M01-wire allocates it). Both streams index the **acting** side, 1-based by actor hit, not the victim's row. Only delayed Focus Band uses the landing side (`held_extra.py:104-110,185-204`).

The reviewer's per-hit coordinate table (verbatim):

| Hit | Crit/damage | Contact / sleep | King's Rock / Focus Band (`held_extra`) |
|---:|---|---|---|
| 1 | `draws[4,5]` | `phazing`, `effect[2]` | 0 / 6 |
| 2 | `effect[0,1]` | 12 / 16 | 1 / 7 |
| 3 | 1 / 2 | 13 / 17 | 2 / 8 |
| 4 | 3 / 4 | 14 / 18 | 3 / 9 |
| 5 | 5 / 6 | 15 / 19 | 4 / 10 |
| 6 | 7 / 8 | none; Beat Up is non-contact | 5 / 11 |

- Unqualified columns in the middle two columns are `multihit`. Column 0 is the count; 9 and 10 are Triple Kick's later accuracy checks; 11 is Twineedle's second roll.
- **Totals (the reviewer's counts):** the new contact allocation adds 8 per side, 16 per turn, over the prior 12-column proposal. The whole `multihit` stream adds **+40 coordinates per turn** to the currently wired baseline. I4's separate 13-column `held_extra` row adds **+26**, for **66 combined**, before any later independent I4 amendments. (The I4 fix session's proposed 15-column row, P9, would make that row +30 and the combined figure **70** *(final read)*; P9's width is still PROPOSED.) *(fifth pass)* **P9 is now ACCEPTED at 15 columns** (`held_extra_draws [B,2,15] int32`, I4.R5). The held row adds +30 and the combined M01/I4 figure is **70** per turn. The M01 closure says: P12 stands, and register the combined row with I4's 15-column choice.
- **The contact draw.** The 60-way draw represents the joint law: `<20` for the 1/3 abilities; `<6`, then `roll//2`, for Effect Spore's three equal choices, each 1/30. The separate bound-4 sleep length is consumed only on an actual sleep Start. This is outcome-law equivalence, not the same number of sequential simulator PRNG calls: comparator hooks must expand Effect Spore to the ordered chance, conditional sample and conditional duration calls.
- **Per-hit order:** later accuracy → crit/damage → real-target Damage / Focus Band → move effects / self drops → surviving secondaries (after ModifySecondaries) → AfterHit → DamagingHit / contact (and Color Change) → Update (X7.10).
- **Stop rules:** contact needs positive real damage. Check KO, sleep eligibility (with the sleep-usable exception) and a previous failure **before** the next hit's accuracy draw. Stop on `moveHit === false`. A Substitute result is `undefined`, not `false` (`sim/battle-actions.ts:1435-1436` [V]), and does not stop the loop. A cured sleep need not stop the next hit.
- Double Kick contact, Twineedle's draw witness and King's Rock: M01.R1 and M01.R4. Restore both streams through suspension and extend both planners: M01.R5.
- G01's `held_extra` row is **15 columns**, saved as `held_extra_draws [B,2,15] int32` (P9 ruled at 15; I4.R5; `g01_multi_hit.md` 3.3).

**X23. Substitute storage and Psywave: DECIDED by the owner — named difference G3-PSYWAVE-INTEGER-SUBSTITUTE.** *(seventh pass; this replaces the pending decision and the binary64-storage design that stood here.)* Sources: the owner's decision (17 December 2026, item 71) and the module reviewer's binding ruling on what it means (X23-decided verdict, sections 1-5). The owner's words: "given this is a rare chance (less than 1 percent) on a move that has little competitive viability, and requires using it into a substitute, which isnt extremely common - lets just leave it as an integer and accept the risk. It's not worth complicating the inputs for a really rare edge case like this." The reviewer's reading: keep the existing whole-number Substitute HP, implement Psywave, register one narrowly defined owner-authorized difference. **No hundredths, no floating copy, no Substitute-layout migration. No Substitute storage allocation is pending.** X23 binds **W03b** (section "W03b: Psywave (completes M11a)"). In this section, [V] means this pass's author re-opened the simulator line at the pinned export; **[NV here]** means the reviewer cited it and this pass did not re-open it.

- **Registration (verbatim, reviewer section 3):**

  > **G3-PSYWAVE-INTEGER-SUBSTITUTE — owner-authorized, 2026-12-17, item 71.** Gen 3 Psywave applies `floor(level × r / 100)` to an existing Substitute, capped at the remaining whole-number Substitute HP, without a minimum of one. The pinned simulator subtracts its unfloored binary64 callback. The engine retains whole-number Substitute HP. The resulting private remainder, break timing, capped Substitute damage and directly attributable dependent effects may differ. No exception applies to the roll distribution, accuracy, eligibility, type immunity, ordinary Pokémon HP damage, or any unrelated mechanic.

  **Proof designation:** implemented and proven **with this named difference**, not an excluded move and not unrestricted simulator-exactness.

- **Damage rule — TRUNCATE (verbatim, reviewer section 1).** For a successful Psywave callback, with `r = 50 + random_power % 101`:

  ```python
  numerator = level * r
  pokemon_damage = max(1, numerator // 100)
  substitute_damage = min(substitute_hp, numerator // 100)
  ```

  - **No minimum of one on Substitute damage.** The distinction matters at level 1: a 0.51-damage callback leaves a whole-number Substitute unchanged but is still an absorbed, successful hit. The simulator does not impose its Pokémon HP clamp on this path (`gen4/moves.ts:1313-1339` [V]; `sim/battle.ts:2147-2171`, `sim/pokemon.ts:1618-1627` [NV here]).
  - Use `formula_moves.psywave_exact(...).numerator` for the Substitute calculation, not `.hp_damage` (`formula_moves.py:192-207`, READ). That helper is a proof / rounding aid, not a requirement to implement fraction storage.
  - The initial Substitute HP is an integer: `Math.floor(target.maxhp / 4)` (`data/moves.ts:18341` [V]).

- **Public behaviour follows the engine's actual resulting state (reviewer section 1):**
  - Substitute survives: `-activate | target | Substitute | [damage]` (Gen 3's inherited Gen 4 condition prints `'Substitute'`, `gen4/moves.ts:1329` [V]).
  - Substitute breaks: `-end | target | Substitute`, remove it and establish the same broken-Substitute bookkeeping as ordinary hits (`gen4/moves.ts:1324-1327` [V]; the inherited `onEnd` is `data/moves.ts:18379-18381` [V]).
  - **No target Pokémon HP damage and no disclosed numerical Substitute damage. No spillover.** If the states diverge, do not fabricate a simulator-side break the engine has not applied.
  - A zero-truncated hit still produces the surviving-Substitute activation. **Presence and absorption, not positive integer HP loss, drive that event.**

- **Derivation and its qualification (reviewer section 2), recorded as consequences of the same named difference, not as a second exception.**
  - For initial integer HP `H` and non-integral first damage `d`, assuming survival, `H − floor(d) = ceil(H − d)`. Every subsequent integral subtraction preserves that relationship until break. So **one fractional hit followed only by whole-number hits gives the same break timing.** A second fractional hit on the same surviving Substitute can invalidate it, immediately or on a later whole hit. Baton Pass preserves that history.
  - **Break timing is not the only consequence.** A later whole-number hit that breaks the Substitute can receive a different capped damage amount, and so a different recoil. The Double-Edge example: starting HP 57; a level-73 Psywave at 70% deals 51.1; the engine remainder is 6, the simulator's approximately 5.9; Double-Edge breaks either; engine recoil `floor(6/3) = 2`, simulator recoil `floor(5.9/3) = 1`. It needs **only one** fractional Psywave. Basis: Double-Edge `recoil: [1, 3]` (`gen4/moves.ts:366-369` [V]); Substitute applies recoil to the capped damage (`gen4/moves.ts:1319-1338` [V]); `applyRecoilDamage` floors, minimum 1 (`gen4/scripts.ts:179-185` [V]).
  - Half-drain's ceiling happens to agree for one fractional remainder (reviewer).
  - The reviewer's roll-pair percentages describe **conditional two-Psywave break disagreement**, not the probability of every downstream gameplay difference. **Do not state a universal less-than-1% bound.**
  - The reviewer found **no other independent source of fractional incoming Substitute damage** in the Gen 3 move paths checked: ordinary damage is floored (`gen3/scripts.ts:126-136` [NV here]); OHKO / level / fixed callbacks use integer inputs; Counter / Mirror Coat and Bide consume Pokémon Damage-event amounts; the two delayed attacks snapshot ordinary calculated damage.

- **Proof contract for `SG-psywave` (reviewer section 3).**
  - **Exact lanes:** ordinary Pokémon HP at all relevant levels and roll boundaries, minimum one, overkill, immunity / Wonder Guard, miss, Protect, no crit or ordinary damage randomization, level-100 Substitute, integral rolls, and fractional overkill where both cap to the same integer HP.
  - **Matched public behaviour despite a private difference:** a fractional nonlethal hit; a subsequent whole hit with matching break timing; the zero-truncated level-1 case.
  - **Expected-difference controls:** level 50, 51-HP Substitute, two 51% hits (simulator breaks; engine leaves 1); the level-73 and level-51 binary64 cases (test evidence below); the Double-Edge example above; carry through Baton Pass and reset on removal / recreation. The binary64 examples are compared against the **actual simulator**, not a rational surrogate.
  - **Negative controls:** unrelated discrepancies, a wrong roll, incorrect actual Pokémon HP, and incorrect engine-side activation / break must still fail.
  - **Verifier.** A pinned exception identifier and an independently derived witness containing the actual move, the absorbing Substitute, level, roll, starting HP / history, simulator remainder, expected integer recurrence, and first divergent field / event. Require an actual non-integral, uncapped subtraction somewhere in that Substitute's history. Verify both sides against their respective rules.
  - **No lane-wide or field-wide allowlist.** Do not allowlist an entire lane, an entire `substitute_hp` field, or a reader mismatch. At a genuine divergent branch, separately certify the expected difference and stop counting subsequent divergent simulator trajectories as exact evidence. Use matched and engine-consistent control cases for reader parity. Keep the real simulator's public events intact in the capture. `effect_probe.cjs:139` already exports the raw simulator remainder; `effect_probe.py:242` must not simply truncate it and report equality (reviewer citations [NV here]).
  - **Proof family status.** Change the family from `WAIT_OWNER_DECISION` to `WAIT` for W03b, then `TODAY` upon actual admission. The batch validators restrict names to `Wnn` and the tests enumerate W04-W27 (`mechanic_proof_verify.py:433-434`; `test_gpu_engine_proof_families.py:58,359-376,1028-1034`, reviewer citations [NV here]): extend them narrowly for W03b, or transition directly to `TODAY` in W03b's landing commit. Keep the 506 proof keys and two exceptions unchanged (the reviewer's counts; not counted here).

- **Test evidence: the two floating-point examples** (kept as expected-difference controls; the module reviewer's arithmetic from a small script, no simulator execution, not re-run by any pass of this note). They first showed that the 1/100 proposal (P10, now rejected) was not exact:

  | Starting Substitute | Level | Rolls | Rational remainder | Sequential binary64 remainder |
  |---:|---:|---|---:|---:|
  | 146 | 73 | 51%, 149% | 0 | `1.4210854715202004e-14` |
  | 102 | 51 | 54%, 146% | 0 | `1.4210854715202004e-14` |

  Showdown computes the callback in JavaScript numbers, then compares, caps and subtracts on each hit (`data/moves.ts:14301-14303`, [NV by the closure amendment's author]; `gen4/moves.ts:1313-1339`, [V] for `:1313-1337`). In both examples a rational engine breaks the Substitute, while Showdown keeps one that can absorb another hit. *(seventh pass)* Under X23's truncate rule the engine instead keeps **1** HP in both (INFERRED by this pass's arithmetic: 146 − 37 − 108 = 1 from 37.23 and 108.77; 102 − 27 − 74 = 1 from 27.54 and 74.46), while Showdown keeps about `1.4e-14`: the break timing matches and the private remainder differs. W03b compares them against the actual simulator.
- **Rejected design history** *(seventh pass; not active obligations)*. Before the owner's decision this section carried: the module reviewer's exact rule (keep `substitute_hp = ceil(R)` and add a private exact binary64 remainder, with one shared subtraction operation, `min(R, D)` as the dealt amount, and clear / initialise / Baton-copy / transport of both representations); the 1/100 deficit proposal (P10); a two-decimal option; and the reviewer's reader / writer migration inventory (eight obligation rows across state, transition, callback, comparison, transport and feature files, plus a presence-only list) with a re-proof list that included re-proving the five W03 moves against fractional pre-existing remainders. **The owner rejected all of that design on 17 December 2026 (item 71).** Nothing in it is allocated or owed. The text is in this file's history at the sixth pass.
- M07's integer Substitute portion (M07.R2) and M11a.R1 bind to whatever the owner decides.

**X24. The refusal list and its delta test (from the B00 verdict).**
- Every batch's refusal-list (ported-fragment) change needs a **fragment-delta test that enumerates every newly admitted id and every retirement**. A conditional entry admits its subject even without an unconditional entry, so it counts as an admission.
- The refusal list (B00) and Trace (A3c) **land together** on any branch expected to operate on real December pools. Separate commits are fine. B00 alone intentionally refuses Trace.
- There is **no** Psywave admission in W03. W03's delta test uses the exact literal `_ids('move', 'eruption waterspout endeavor superfang falseswipe')`, no other admissions, no retirements, no new shared admissions, and asserts that `psywave` is absent from the loaded admissions (W03 condition 5; *(seventh pass)* that absence assertion holds **before W03b** only). *(seventh pass)* **W03b** writes its own delta test with the literal `_ids('move', 'psywave')`, no other admissions, retirements or shared admissions, updates the old global absence / refusal assertions, and preserves the original five-move delta as historical scope (W03b condition 5).
- *(sixth pass)* **The four operational consumers must call the pool guard** (reviewer, B00 amendment verdict section 2; repository lines are the reviewer's, at the reviewed revision, [NV here]):

  | Path | Ruling |
  |---|---|
  | `v5_device_evaluation_bank.py:220-222,308` (the `gpu_engine` file's `collect`) | **Must fix:** add `require_prepared_pool`. Metadata and a copied file digest do not bind the admitted arrays. |
  | `b4_device_canary_collection.py:199-206,264` | **Must fix:** require the admitted Prepared and the bound pool in `Backend`, not only in the factory. |
  | `s0_transfer_engine.py:44-50,69` | **Must fix:** add `require_prepared_pool` before roster construction. |
  | `engine_request_source.py:578-581`, reached through `engine_retained_encoder_driver.py:1112-1118` | **Must fix before operational admission:** call `require_ported_pool` after metadata verification. It is a separate constructor, not merely a fixture; isolate diagnostic exceptions explicitly. |
  | `device_observation_collector.py:253-267` | Not a current bypass (the retired April contract refuses before pool loading). |
  | `RuntimeBackend._construct` | Not a production bypass (guarded `collect` call chain and AST control). |

  - Require replacement-pool negatives on all four operational paths, the existing guard suites, and real December preparation green.
  - `require_complete=False` for direct rule evaluation is acceptable; the three mechanics-guard entry points request completeness. Keep the compatibility import.
- *(sixth pass)* **The lineage-2 adapter** (same verdict): before v6 admission, **select it explicitly for that lineage** in `_ported_vocabulary` (`mechanics_guard.py:615-621`, reviewer citation [NV here]) and **require the frozen sorted item order, not merely set equality** (`ported.py:535-549`, reviewer citation [NV here]). Do not relax legacy validation.
- *(sixth pass)* **Where the B00 amendment put these (its report; PROPOSED, NOT YET REVIEWED).** That session ran nothing.
  - All four operational paths call the guard. For `engine_request_source.construct_from_pool`, the ported check runs when the verified metadata has `schema == 'pokezero.gpu-team-pool.v1'`; any other metadata is a named exception, `AUTHORED_COMPONENT_POOL`, which behaves as before. The driver itself was not edited (`driver.construct` reaches the check). `engine_request_source.py` is pinned, so its pin needs the reviewer's approval.
  - **The frozen-order check is a new entry point, `ported.admit_lineage2_vocabulary`**: it runs every check of `adapt_shared_item_vocabulary` first, then requires the exact `LINEAGE2_ITEMS` order (`('_none', '#noeffect', *sorted(GEN3_EFFECT_ITEMS | {'mail'})))`, 63 names by the report's count). `mechanics_guard._ported_vocabulary` selects it when the vocabulary names `'#noeffect'` at id 1; legacy vocabularies still go through `check_vocabulary`.
  - `adapt_shared_item_vocabulary` itself still checks the set only, because an accepted test builds a Mail-first vocabulary (`tests/test_gpu_engine_ported_refusal.py:846`). The report offers an alternative for the reviewer: move the order check into the adapter and change that test line to `items=list(ported.LINEAGE2_ITEMS)`.
  - Lineage selection by the `'#noeffect'` marker is the report's choice, because no pool metadata key names a lineage in this worktree; the reviewer confirms or replaces it.

---

## Fifth pass: the W03 split, amendment closures, M12 and R4

*(fifth pass)* Sources: the reviewer's W03-split and amendment-closure verdict (section A: the W03 split; section B: the M03, M13, I4 and M01 closures), the M12 verdict, the R4 verdict (section 5), and four module fix reports (M03 amend 2, M12 amend, R4 amend, and the M13/I4 registration fix). [V] here means this pass's author re-opened the simulator line at the pinned export. **[NV here]** means it was cited by the reviewer or a fix report and was not re-opened in this pass. Repository lines marked READ were opened in this worktree. Nothing was run for this pass. The fix reports' "fails without it" claims are their authors' inferences: none of those sessions ran a test.

### W03 (five moves; Psywave deferred)

*Batch:* W03-M11a-wire, **scoped to five moves**: Eruption, Water Spout, Endeavor, Super Fang and False Swipe. **RULED YES by the reviewer** (split verdict, section A; confirmed in the reviewer's confirming read). Psywave goes to a **separate, later Psywave batch**. *(sixth pass)* Written and committed: "W03 as written" below.

**Scope of the ruling.** This supersedes the reviewer's full-group W03 gate **only for the five-move scope**. It did **not** select any option for the owner's Substitute-storage decision. *(seventh pass)* **X23 has since been decided by the owner** (item 71: whole-number Substitute HP, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE) and binds **W03b**, not W03. No change to the order of W04 or later batches follows from this split.

*Required behaviour (the reviewer's table):*

| Move | Required behaviour | Fractional storage / X10 |
|---|---|---|
| `eruption`, `waterspout` | BP scales with the user's current HP at execution. Floor the scaled BP, minimum 1, **before** the BasePower modifiers. Ordinary critical-hit and damage rolls. | Neither |
| `endeavor` | X7 Try failure **before** invulnerability, immunity, accuracy and Protect. Otherwise positive target HP minus user HP. No critical hit, no damage randomisation. | Neither |
| `superfang` | `max(1, floor(target HP / 2))`. No critical hit, no damage randomisation. | Neither |
| `falseswipe` | Ordinary damage. Cap only on actual Pokémon damage, after Endure, and before any future Focus Band activation decision. | Neither |

Evidence (the reviewer's; re-checked in this pass where marked):
- `data/moves.ts:4790-4795` [V]: Endeavor's `damageCallback` is `target.getUndynamaxedHP() - pokemon.hp`.
- `:4894-4902` [V] and `:20668-20676` [V]: Eruption and Water Spout `basePowerCallback` is `move.basePower * pokemon.hp / pokemon.maxhp`.
- `:5154-5157` [V]: False Swipe `onDamagePriority: -20`, returning `target.hp - 1` when the damage is at least the target's HP.
- `:18468-18474` [V]: Super Fang `clampIntRange(target.getUndynamaxedHP() / 2, 1)`.
- `gen4/moves.ts:421-429` [V]: Endeavor's `onTry` prints `-fail` and returns null when `pokemon.hp >= target.hp`.
- `sim/battle-actions.ts:1660-1679` [V]:
  - immunity is checked first (`:1660-1662`);
  - a `damageCallback` returns before any crit or random roll (`:1665`);
  - `basePowerCallback` runs at `:1675-1677`, then `clampIntRange(basePower, 1)` at `:1679`.
  - That `clampIntRange` also floors is INFERRED from the reviewer's "floor"; this pass did not open its definition.
- `formula_moves.py:138-181,230-290` [NV here].

*Conditions of acceptance (all six; binding):*
1. **No Psywave admission or dispatch** *(seventh pass: in W03, before W03b; W03b admits and dispatches `psywave` only, W03b condition 1)*.
   - Omit `psywave` entirely as a fragment subject, including the conditional and no-op lists. A conditional subject is an admission (`ported.py:19-21` READ: "If no fragment lists that id, the rule's own entry admits it"; the reviewer cites `:17-25`).
   - Guard against indirect generation too. *(seventh pass; replaces the blanket caller prohibition)* No caller path may generate Psywave until that path is supported: W25 may generate it via Metronome and other eligible callers **once** their call paths, eligibility and chance consumption are supported. No premature caller admission (W03b condition 1).
   - Do not silently substitute ordinary damage or a constant Psywave roll.
   - `formula_moves.fixed_damage` and `formula_moves.damage` currently include Psywave (`formula_moves.py:132-135`, `:240-251` READ: `fixed_damage` ORs `table.psywave[move]`, and `damage` falls through to `psywave_damage`). So **scope the wire predicates to Endeavor and Super Fang explicitly**.
2. **No new chance stream.**
   - The five moves need neither `random_power` nor a saved random-power leaf.
   - **X10's registration moves to whichever lands first: W03b or W15-M11c.** One stream, one saved `[B,2]` copy, no duplicate sampler. *(seventh pass)* If W15 has not landed, W03b registers it (W03b condition 2).
3. **Keep the integer-only state invariant.**
   - These five cannot create fractional Substitute HP.
   - Endeavor and Super Fang calculate from the actual target's HP even behind a Substitute, then cap at the Substitute's HP. False Swipe does not cap damage to a Substitute.
   - No rounding bridge, no state migration, and no change to the existing Substitute representation in this batch.
   - Reject incoming histories that need fractional state *(seventh pass: before W03b; under X23 as decided the engine never holds fractional Substitute HP)*.
   - *(seventh pass; replaces the fractional-state re-proof requirement)* X23 binds when Psywave is introduced (W03b). **No re-proof of these five moves against fractional remainders is owed**: there is no fractional engine state. W03b's mixed-hit controls (X23 proof contract: one fractional Psywave hit followed by whole hits, matched break timing, and the capped-damage / recoil expected difference) cover a whole-number hit after a Psywave hit.
4. **Refuse unwired held interactions.**
   - Put pool-level `invalid_with.items` for **`focusband`** and **`kingsrock`** on the five **move** subjects, not on the item subjects. A conservative common restriction is sound.
   - King's Rock's actual Gen 3 list includes `eruption`, `endeavor` and `falseswipe`, but not `superfang` or `waterspout` (`gen3/items.ts:142` [V]; the list also includes `psywave`, which matters for the later Psywave batch).
   - **Every other unimplemented I4 held item stays refused independently.**
   - No P9 allocation and no dummy Band outcomes in W03.
5. **X24 delta test.**
   - Add the exact literal `_ids('move', 'eruption waterspout endeavor superfang falseswipe')`, with no other admissions, no retirements and no new shared admissions, to `tests/test_gpu_engine_ported_refusal.py` (the reviewer cites `:675-748`; `FRAGMENT_DELTAS` begins at `:659`, READ by grep).
   - Exercise each accepted move, each explicit item refusal, Psywave alone and alongside an admitted move, and an unrelated existing pool.
   - **Assert that `psywave` is still absent from the loaded admissions** *(seventh pass: before W03b; W03b updates those global absence / refusal assertions, W03b condition 5)*. Do not use a generated expected set.
6. **X7 and X20 still bind.**
   - Use the executed move identity, not the submitted one. Preserve PP and caller ordering, immunity / Wonder Guard, Protect, contact, Substitute, damage-event ordering and draw contingencies.
   - A failed Endeavor consumes no accuracy draw. A successful fixed callback consumes no crit or damage roll.
   - Test the appropriate conditional consumers in **both** chance planners.
   - Keep the B00 / Trace co-landing (X24).
   - **Record the split explicitly** in the batch and in its rules, so that a later worker cannot mistake five admissions for M11a's completion.

*Proof (owed by W03):* M11a's proof list minus its Psywave items. HP scaling at fractional and minimum-BP boundaries. Endeavor at equal, higher and lower HP, and its failure with no draw. Super Fang at odd HP and at 1 HP. Immunity and Wonder Guard. False Swipe at 1 HP and against Substitute and Endure. Focus Band and King's Rock holders are refused (condition 4), so they are not proved here. The later Psywave batch owes the Psywave items and the re-proof of these five against fractional remainders.

#### W03 as written *(sixth pass)*

Source: the W03 batch report (its session ran nothing; no test result is claimed). Repository lines marked READ were opened in this pass.
- **Committed for five moves** (Eruption, Water Spout, Endeavor, Super Fang, False Swipe). Psywave is neither admitted nor dispatched by W03 (*(seventh pass)* W03b admits it); the ported fragment is `gpu_engine/ported/m11a.json` (batch `W03`), with `invalid_with.items = [focusband, kingsrock]` on each of the five move subjects (report). Five admissions are **not** M11a's completion.
- **`MoveTable` gains `formula_moves` after `ohko`** (`gpu_engine/transition.py:89-90`, READ). **Later batches append their `MoveTable` fields after `formula_moves`.**
- **`GEN3_W03_TRANSITION_DELTA` is the declared transition delta** (`tests/test_gpu_engine_runswitch_speed_transition_delta.py:275`, READ). `GEN3_TRANSITION_DELTA = GEN3_W03_TRANSITION_DELTA + GEN3_W02_TRANSITION_DELTA + GEN3_W01_TRANSITION_DELTA` (`:357`, READ). A later `transition.py` batch declares its own delta and **composes with it, latest batch undone first** (the ordering test and its reversed-order control are at `:407-411`, READ by grep).
- **Section 0.3 of the W03 report is PENDING REVIEW**: add `formula_moves` (and W02's still-pending `ohko`) to the three chance-planner module lists (`chance_consumers.py:62`, `phase_d_chance.py:82`, `conditional_law.py:20`), add `'formula_moves.py': '0'` (and `'ohko.py': '0'`) to `chance_consumers_pins.DOMAIN_PINS`, `ordinary_law.DOMAIN_PINS`, `phase_d_chance.DOMAIN_PINS` and `conditional_law.KERNEL_PINS`, raise the `tests/_source_pins.py` counts, then refresh and check pins. The report did not apply it (report lines, [NV here]). Workers never edit pin values (README rule 7).
- The simulator lines W03 relies on are those of the W03 section above, [V] there; the report's other simulator citations are [NV here].

#### Open after W03

The W03 report's open questions (its section 6), verbatim:
- **Public/device leg**: every acting Endeavor/Super Fang, every scaled Eruption/Water Spout power, and every capped False Swipe is UNKNOWN on the lifecycle tape (fail closed). The `-fail` line has no owner. Certifying it is separate work.
- **Existing Endure-at-1-HP Counter record** (not mine, not changed): `_taken` records a 0 `dealt` with a kind when Endure's relay is 0 on a 1-HP target (READ `transition.py:1653-1656` pre-edit); by `sim/battle.ts:929-937` the -101 handler would not be reached. I changed only False Swipe lanes. Flag for a later batch.
- **Endeavor accuracy declaration** is conservative (over-declared on Try-failure lanes). A tighter closure would need HP bounds after the earlier actor.
- **Psywave via a caller**: ~~no caller is admitted today;~~ *(eighth pass: superseded; **Sleep Talk is already admitted**, `b00_baseline.json:151` per the module reviewer, and the W03b verdict's TOP 7 keeps Sleep Talk eligible to call Psywave, section "W03b", "Amendment rulings")* W25 must keep Psywave refused as a callee (X7/M12.R1). *(seventh pass: superseded by W03b condition 1)* W25 may generate Psywave via Metronome and other eligible callers **once** their call paths, eligibility and chance consumption are supported; no premature caller admission.

(In those bullets, "READ" and "I" are the W03 report author's. This pass re-opened `sim/battle.ts:929-937` [V]: a defined falsy relay breaks the handler loop.)

### W03b: Psywave (completes M11a) *(seventh pass)*

*Batch:* **W03b**, Psywave only. **RULED YES by the module reviewer** (X23-decided verdict, section 4), after the owner decided X23 (17 December 2026, item 71). **W03b may proceed after W04 closes.** W03 remains the historical five-move batch; W03b completes M11a. It is a small move batch, but it is also the **first shared-stream registration** if W15 has not landed. In this section, [V] means this pass's author re-opened the simulator line at the pinned export; **[NV here]** means the reviewer cited it and this pass did not re-open it; nothing was run.

*Conditions (the earlier six, as amended by the reviewer; binding):*
1. **Admit and dispatch `psywave` only.** W25 may subsequently generate it via Metronome and other eligible callers **once** their call paths, eligibility and chance consumption are supported. No premature caller admission.
2. **Register X10 now if W15 has not landed:** `random_power` `[B,2]`, bound 30300, salt 2828427, and one saved suspended-turn copy. W15 reuses it. Both chance planners and the simulator adapter must recognise the actual conditional callback draw.
3. **Preserve whole-number Substitute state** under X23's truncate rule. No new Substitute leaf and no fractional transport.
4. **Refuse `focusband` and `kingsrock` against the `psywave` move subject** until the corresponding P9 interactions land. Psywave **is** on the Gen 3 King's Rock list (`gen3/items.ts:142` [V by grep]). Keep the five earlier restrictions intact (the reviewer's words; INFERRED to mean the `focusband` / `kingsrock` refusals on the five W03 move subjects, W03 condition 4).
5. **X24 literal delta** `_ids('move', 'psywave')`, with no other admissions, retirements or shared admissions. Update the old global absence / refusal assertions at `test_gpu_engine_ported_refusal.py:777-785,813-820` (reviewer citation [NV here]); preserve the original five-move delta as historical scope.
6. **X7 / X20 still bind:** the actual executing user and level; accuracy 80 (`gen5/moves.ts:651-654`, [NV here]); an independent uniform 50-150% damage callback; immunity / Protect gating; no crit and no ordinary random damage roll; correct absorption (X23); suspended replay and both planners. Keep the B00 / Trace co-landing (X24).

*Damage, public behaviour and proof:* X23 (the truncate rule with no minimum of one on Substitute damage, the public-behaviour rule, the derivation and its qualification, and the `SG-psywave` proof contract: exact lanes, matched-public lanes, expected-difference controls, negative controls, no lane-wide or field-wide allowlist). M11a.R1 and R4 bind. M11a's Psywave proof items (50-150%, immunity and Wonder Guard) are owed here.

*Proof family:* `WAIT_OWNER_DECISION` → `WAIT` for W03b → `TODAY` upon actual admission (X23).

#### Amendment rulings *(eighth pass)*

Source: the reviewer's W03b verdict (**AMEND; the numerical implementation and both declared deltas accepted**). It reviewed the committed diff, not the in-progress amendment, the updated pins, the historical-anchor execution or proof receipts. Citations are the reviewer's, [NV here].

*Accepted at `0f82d18bcc`:*
- Executing user's level, accuracy 80, `50 + v % 101`, ordinary HP minimum one, immunity / Protect gating, no effective crit or ordinary damage roll (`transition.py:1436-1438,1483-1489,1540-1542,1590-1597`).
- X23's integer Substitute recurrence, zero damage and no spill included (`transition.py:1707-1716`): the **named difference**, not exact simulator behaviour.
- `ChanceInputs.random_power` and `BattleState.random_power_draws`, appended `[B,2] int32`, salt 2828427, bound 30300; replay from the saved copy and clear after completion (`transition.py:460-462,508,736-740,3367-3368`; `state.py:124-127,181`). This settles X10's saved-copy name.
- Admission delta exactly Psywave, no retirements, Focus Band and King's Rock refused, no premature caller admission.
- Declared deltas accepted **by name**: `GEN3_W03B_TRANSITION_DELTA` (8 pairs) and `GEN3_W03B_STATE_DELTA` (2 pairs), each independently reversed by the reviewer. **No pin refresh approved yet.**

*Corrections owed by the amendment (binding):*
1. **The old W03 suite.** `tests/test_gpu_engine_gen3_w03.py:96-164,461-468` still requires Psywave absent, no stream and no dispatch. Replace those current-source assertions with W03's historical five-member scope plus W03b's exact addition; keep the unrelated-move controls. Run the **whole** old W03 suite.
2. **Enrol `random_power.py` itself** in both planner domain lists, `conditional_law.KERNEL_MODULES`, the four corresponding domain / kernel pin dictionaries and `engine_source_frame_witness.SOURCE_PINS`; pinning the re-export in `formula_moves.py:66-68` alone is insufficient. Update the inventory controls.
3. **TOP 5, own fragment.** Use **`ported/m11a_psywave.json`, batch `W03b`**, containing exactly Psywave and its conditional (`ported.py:289-300` refuses duplicate batch **names**, not a distinct `W03b`). **Restore the original five-only `m11a.json`.** W21 must retire **`W03b:psywave`**, not `W03:psywave`. This preserves literal X24 ownership.
4. **TOP 6, reword.** Replace present-tense refusal wording with "W03 admitted these five moves only; W03b separately owns Psywave and completes M11a." Keep the historical five-member assertion.
5. **TOP 7, keep Sleep Talk eligible**, conditional on amended planner and simulator-adapter controls for the called move: both executing sides, the proper level, the called-move draw and Pressure PP. The existing numerical dispatch selects the effective move (`transition.py:1261-1275`). Do not introduce a permanent refusal merely because the first planner implementation was incomplete. (This qualifies condition 1's "no premature caller admission": Sleep Talk is already admitted, `b00_baseline.json:151`, so it is not a premature admission.)
6. **TOP 8, register the CUDA gap**, as `g01_multi_hit.md` 3.2 rule 5 permits. Keep the mismatch visible; refuse any operational CUDA chance path claiming complete parity until implemented. Not a blocker to JAX wiring.

*Planner axis (binding):*
- **Declare the raw bound 30300 and partition it into 101 equal-mass cells**: `Observation("modulo", 101)` on each reachable `random_power.{side}` axis. Each class has 300 raw members, mass 1/101 (`finite_law.py:73-108`). Enumerating 30,300 branches is unnecessary.
- Resumed actions use the **saved raw coordinate**, never another probability axis. Bind both saved values in the capsule and the complete identity.
- If an evaluated successor preserves raw draws in its identity, prove the quotient valid for that consumer or keep the exact raw mapping there; do not collapse distinct stored capsules by accident.
- **W15 must refine the partition by all reachable observations: 100, 10, 101, 3.** Never reuse the Psywave-only partition when another interpretation is reachable. Budget overflow stays a whole-root refusal, never truncation or renormalisation.

*Interface freeze (G0):* freeze the amendment's interface too, not only `0f82d18bcc`: coordinate names / order, raw bound, conditional-capsule binding, saved-storage schema ids and legacy decoding rules, and constructor mirrors, **before** the common pilot base is cut. Pilot authors may prepare independent work now and start from the committed amended base before its heavy suites finish, if the interfaces are then immutable.

*`SG-psywave` proof:* the X23 lanes, specifically the reviewer's list: exact (Pokémon damage boundaries, minimum one, overkill, level-100 and integral Substitute, miss, Protect, immunity, Wonder Guard, no crit / damage draw, direct versus Sleep Talk execution, suspended replay); matched public (surviving fractional hit, level-1 zero-truncated hit, subsequent whole hit with matching break timing); break divergence (51-HP Substitute, level 50, two 51% hits); the two binary64 controls against the **actual** simulator; the Double-Edge recoil consequence, with Baton Pass preservation and removal / recreation reset. The verifier independently derives the first divergent field / event; no lane-wide exemption.

### M12: callers (Metronome, Assist, Sleep Talk, Mirror Move, Nature Power)

*Batch:* W25-M12-wire (wave 26). *(sixth pass)* Verdict: **M12 ACCEPTED and frozen** (module `1b111ca964`; reviewer's M12-accept verdict section 1). The reviewer CLOSED all four required items: Mirror Move history (`callers.py:528-623`; tests `test_gpu_engine_gen3_callers.py:793-875`), Assist party order (`callers.py:365-401`; test `:594-624`), the Hidden Power statement (`callers.py:26-31`) and the Focus Punch statement (`callers.py:91-97`) (reviewer citations, [NV here]). The reviewer verified a receipt with callers 41/41 passing; that is unit evidence, not wire or simulator parity. The two-record argument is ruled sufficient for the singles model: one ordinary opposing action source and at most one delayed setter between actual turn-start prunings (`sim/battle.ts:1737-1744` [V]; `data/conditions.ts:389-419`, `sim/battle-actions.ts:1053-1056` [NV here]). **P14 is ACCEPTED** (rule 8). The Metronome candidate fix is correct (336 candidates, one canonical Hidden Power, ascending move number). `resolve` permits Metronome → Assist → Nature Power → Swift (three caller levels) and Metronome → Mirror Move, and G10's one-level claim is retired.

*Rules (the reviewer's "Binding wire rules — W25", all seven; rules 8 and 9 are from the reviewer's M12-accept verdict):*
1. **Pin the complete candidate identity and order.**
   - Require the count 336 **plus** the simulator's ordered ids, or an authoritative per-row `num`. `generate_teams.cjs:75-81` emits no number today (reviewer citation).
   - Do not accept alphabetical vocabulary order, a count-only match, or an unchecked supplied permutation.
   - Include the full reachable callee mechanics, or refuse admission.
2. **Dispatch at the real caller `onHit`.**
   - One outer `runMove`: one BeforeMove, one normal PP payment and one action count.
   - Every actual inner call runs `useMoveInner` again, including ModifyMove, its own targeting, TryMove, PrepareHit, Try, accuracy and protection / immunity.
   - Preserve the immediate `sourceEffect`, the inherited priority, normal target selection (not caller-self targeting), and every public move line. No fresh turn ordering.
   - Citations: `gen3/scripts.ts:138-217,287-320` (`:176-215` [V]); `sim/battle.ts:2523-2542` [NV here].
   - Do not use `res.ok` as a blanket outer-action success flag: a reached caller is still executed even if its inner move fails.
3. **History and Choice are distinct.**
   - `lastMove` / action history and the Choice lock use the **original selected caller**.
   - `lastMoveUsed` and its resolved type are updated on **each** actual use, ending on the deepest move reached.
   - A failed Sleep Talk selection leaves Sleep Talk recorded, not its rejected candidate.
   - AfterMove uses the active executed move, once.
   - Citations: `sim/battle-actions.ts:336-369,414-416`; `sim/pokemon.ts:925-936` [V] (`moveUsed` writes `lastMove`); `gen4/items.ts:33-40`; `gen4/conditions.ts:119-125` (X3).
   - Coordinate with M09c, M09d and M13 (P7a).
4. **Pressure's extra PP goes to the immediate caller's first matching slot.**
   - That is not necessarily the selected slot, and no slot means no deduction.
   - Charge it before TryMove / accuracy, even when the callee misses or fails.
   - For Metronome → Assist → Nature Power → Swift against Pressure, charge Nature Power if it is actually known, otherwise nothing extra.
   - Citations: `gen3/scripts.ts:196-210` [V] (`callerMoveForPressure` is the immediate `sourceEffect` when it has PP); `sim/pokemon.ts:868-876` [V] (pressure targets); `:909-923` [V] (`deductPP` finds the move's data and returns 0 without it); `callers.py:453-467` [NV here].
   - Avoid double-charging the existing Sleep Talk branch.
5. **Record actual `gotAttacked`, not positive HP damage.**
   - At `gen3/scripts.ts:486` [V], record the executed callee and the physical source identity. That includes Substitute hits and qualifying status / zero-damage results. It excludes misses, Protect, immunity, self, field / side moves, and a multi-hit failure before the first hit.
   - X7.11 must not accidentally exclude Substitute from the record (corrected *(fifth pass)*; the reviewer cited it as X7 `:225`, a line number that has since moved).
   - Incorporate M07's delayed impact (the module's two-record form, P14).
   - Clear on departure and faint, and do not Baton-copy. `clearVolatile` empties `lastMove`, `lastMoveUsed` and `attackedBy` (`sim/pokemon.ts:1564-1572` [V]).
   - Trim at the actual turn start, not at a request resume. The pruning keeps only entries whose source is active (`sim/battle.ts:1737-1744` [V]).
6. **Hidden Power.** The doubts are confirmed. The facts-loader repair, the identity rules and the `hpType` ingestion rule are X26, which has its own owner.
7. **Chance and suspension.**
   - Separate the Metronome, Assist, Sleep Talk and Conversion-type draws.
   - Preserve the caller draws across a queued-actor suspension, as `transition.py:704-727` does. Amend G01's current "no" saved-stream entries, or demonstrate equivalent replay (`g01_multi_hit.md` 3.3 now marks them OPEN for W25 *(fifth pass)*).
   - Count only reached samples, including singleton pools: precomputation is not consumption.
   - Fixed-bound modulo is valid for the engine's rank coordinates. It is **not** a replay of a raw Showdown RNG word (`sim/prng.ts:91-103,132-137` [NV here]).
   - Nature Power's self-roll needs Foresight's positive-evasion clamp (`data/moves.ts:6120-6123` [V]), and the **user's** Bright Powder / Lax Incense, not the foe's (`gen4/items.ts:24-31`; `gen3/items.ts:164-170`).
8. *(sixth pass)* **P14 ACCEPTED for W25 allocation** (reviewer, M12-accept verdict section 1): `prev_attacked_move` and `prev_attacker`, both `[B,2,6] int32`, defaults 0 / −1, the existing proposed resets (team build, the owner's switch-out including Baton Pass, faint, and every **actual** turn start), and **no Baton copy**. Registered in `g07_volatile_bits.md` 5.0. Retain the required forced delayed-impact comparisons.
9. *(sixth pass)* **Party order versus the absent-member sentinel (new W25 rule).** Reconcile `party_order_moves`' full-permutation contract (`callers.py:369-376`, reviewer citation [NV here]) with G07's absent-member sentinel (`g07_volatile_bits.md` 1.3, the `party_order` row: −1 for absent slots).
   - **A `-1` must never reach `take_along_axis`**: passed directly, it can select the last physical member.
   - Either supply a completed permutation with zero-padded absent members, or explicitly mask absent positions before candidate formation.
   - **Prove it on a short party after switching.** Full six-member inputs are unaffected.
   - (Reviewer's rule; no simulator line is cited for it.)

*Required simulator proofs (the reviewer's list):*
- **Metronome:** the full comparison of all 336 ordered ids. Boundary ranks and Hidden Power. A known move. Nested success and failure. Unknown charge / lock moves. Suspension.
- **Assist:** a party reordered after switches, Baton Pass and phazing. Fainted and zero-PP donors. Duplicates. Empty and singleton pools. Donor-versus-user Hidden Power. An independent Conversion draw.
- **Sleep Talk:** asleep and waking. Encore and Choice. An empty pool. Disabled and zero-PP selection. Nature Power nesting. A failed selection versus an actual Spit Up. A suspended action.
- **Mirror Move:**
  - no record, every exclusion, a source that no longer knows the move, and a source whose `lastMove` differs;
  - Substitute, status and zero damage; Protect, miss and immunity;
  - faint, switch and Baton Pass;
  - both delayed-attack sequences (Future Sight and Doom Desire), with the control where the delayed source is still active and Mirror Move fails through `noMirror`.
- **Nature Power:** self-roll boundaries and modifiers. A miss. Swift into Protect, Substitute and Ghost. Nested Pressure with a known and an unknown slot.
- **Every chain:** compare PP, caller and inner histories, Choice, target and priority, event order, public identity, draw consumption, and M15 redirection.

*Notes:*
- Cross-batch (reviewer): M07's delayed impact breaks M12's old history assumption. M11d owns the common party permutation (X16; Open design question 4). M13 owns the separate last-used leaves and the Conversion randomness (P7a, P7b).
- G07's existing M12 leaves do not collide with anything, but any additional history or saved chance leaf must be registered. The two new leaves are **P14, ACCEPTED** (rule 8; `g07_volatile_bits.md` 5.0; the shape and resets are in "Open design questions").
- The two-record form is ruled sufficient for the singles model (*Batch* line). W25 still runs the Mirror Move proofs and the forced delayed-impact comparisons.
- Assist's new input contract (`party_order_moves`, `ordered_party_moves`, `user_position`) takes Showdown's current party order, which M11d supplies (X16). Absent members must be completed or masked before `take_along_axis` (rule 9).

### Cross-batch items from the fifth pass (X25-X28)

**X25. Bide's self source** (reviewer, M03 amendment closure; module encoding from M03 amend 2). *Static inference: needs a forced comparison.* It is a blocking M03 / W06 finding. It does not block the five-move W03.
- **The counterexample.** A kick crash can leave a persistent self-sourced Bide:
  - **T1.** Metronome calls Bide. A slower opponent Encores Metronome.
  - **T2.** Bide's nonfinal BeforeMove activates. The executing move is the Encore-overridden Metronome, so Bide's move-specific `beforeMoveCallback` does not end the action (X7.2 item 11). Metronome calls Jump Kick or High Jump Kick, which misses an ordinary non-immune target, and the user survives the crash. No later opposing damage occurs.
    - Both kicks' `onMoveFail` call `this.damage(..., source, source, move)` (`gen3/moves.ts:357-366,372-381` [V]).
    - Bide's Damage handler at −101 accepts any Move effect with a source and stores that actual source (`data/moves.ts:1286-1291` [V]).
    - The crash comes **after** BeforeMove, at MoveFail (X7.13), so it does not cause MoveAborted.
  - **T3.** Bide's final turn reads its still-set self source. The holder is active, so it is not retargeted, and `tryMoveHit` runs against that target (`gen3/moves.ts:64-97` [V]: `target = this.effectState.lastDamageSource`; replacement only `if (!target.isActive)`).
  - Reachability (reviewer citations):
    - Bide has the `metronome` flag (`data/moves.ts:1273` [V]).
    - `:8912`, `:9854` and `:4760-4762` [NV here].
    - Gen 3 Metronome has no `failencore` (`gen4/moves.ts:859-876`; `:859-861` [V] in an earlier pass).
    - `gen3/moves.ts:251-259` [NV here].
    - Encore OverrideAction (`sim/battle-actions.ts:284-292` [V]) and BeforeMove → `beforeMoveCallback` (`:312-348` [V]).
- **The encoding change (registered in `g07_volatile_bits.md` 1.2):**
  - `bide_source [B,2,6] int32` keeps its leaf, shape and dtype. Its domain grows from `{-1, 0..5}` to **`{-1, 0..5, 6}`**: −1 = no source, 0..5 = an opposing party index, **6 = `BIDE_SOURCE_SELF`, the holder itself**.
  - A self source is always active while Bide is held, because switching out clears every lock volatile (module report).
  - `bide_accumulate` ignores any value outside 0..6 (module report; `BIDE_SOURCE_SELF = 6` at `gpu_engine/locked_moves.py:156`, READ by grep).
  - `BideTurn` is a function result, not state. It gains `self_target [B] bool`, and `BideTurn.target` is 6 on self-target release lanes.
  - **No new leaf.**
- **Release against the holder.** It deals **2 × the stored damage to the holder itself**, as fixed damage through `tryMoveHit(holder, holder, ...)`. The holder's own accuracy and evasion stages apply, with one accuracy roll. A Ghost holder is immune (Normal, Physical). `gotAttacked` is skipped (`pokemon === target`, `gen3/scripts.ts:486` [V]). Then Bide is removed and the handler returns false.
  - The module report READ this through `gen3/scripts.ts:290-499`.
  - It INFERS that the holder's own Substitute does not block the release (`gen4/moves.ts:1309-1312`: Substitute returns early for `target === source`).
  - It INFERS that Focus Band can activate on this damage and that the holder can faint.
- **Rules:**
  - Distinguish an active self source from opposing party ids and from no source.
  - Pass the holder's identity, or an explicit self-target result, through the release.
  - **Keep the confusion-abort rule separate** (M03.R2).
  - Accumulate the actual crash relay **after** the higher-priority survival handlers.
  - The module report adds one more rule: an activated Focus Band at 1 HP relays 0, which is falsy and stops `runEvent` before Bide's −101 handler, so nothing is accumulated and the source is unchanged. The basis is `data/items.ts:2271-2277` (module report READ) and `sim/battle.ts:929-937` [V] (a falsy relay breaks).
  - *(sixth pass)* **Two different zeroes (binding W06 / W07 rule; see M03.R9).** A crash whose **initial amount is zero** still dispatches the Damage event (`sim/battle.ts:2135-2155` [V]: a 0 amount passes `targetDamage || targetDamage === 0` and reaches `runEvent('Damage')`), and Bide's handler records the source even when adding 0 (`data/moves.ts:1286-1291` [V]: it returns nothing, so the relay continues). That is distinct from the **interrupted zero relay** above (activated Focus Band at 1 HP). Holder with 20 stored opposing damage, zero-amount kick crash, no later damage: total stays **20**, source becomes **SELF**, release deals **40 to the holder** (reviewer's example).
  - Later opposing damage replaces the source: the last source wins (`data/moves.ts:1290` [V]).
- **Proofs required (reviewer):**
  - replace the blanket non-opposing-source test with opposing, invalid and legitimate self-source cases;
  - both kick variants;
  - later opponent damage replacing the source;
  - a crash survived through Focus Band;
  - an ordinary abort;
  - the self-target release.
  - *(sixth pass)* At module level these are now CLOSED and M03 is frozen (M03.R9); the reviewer verified a receipt with 55/55 `locked_moves` tests passing (unit evidence only).
  - The two kick variants run the same crash sequence, because `bide_crash` does not know which move crashed. The crash amount and its `getDamage` roll belong to M11d (W17).
  - W06 owes the forced simulator comparison. *(sixth pass)* **Add both zeroes to the forced comparisons**: the initial-zero dispatch (total kept, SELF recorded, release against the holder) and the interrupted zero relay (activated Focus Band at 1 HP, opposing source kept).

**X26. Hidden Power identity and the facts loader.** *Owner: **facts-loader repair**, its own small batch **before W25**.* These come from the M12 verdict's rule 6.
- **The facts loader collapses all 17 Hidden Power entries to one key.**
  - `move_proof.py:113-118` READ: the generator keys `moves[m.id]`.
  - Every typed entry's id becomes `hiddenpower`, through `if (data.placeholderFor) this.id = toID(data.placeholderFor)` (`sim/dex-moves.ts:479` [V]).
  - So the survivor is the last entry inserted. The reviewer traced inherited insertion order (`sim/dex.ts:724-747` [NV here]) to **Hidden Power Water**, the final placeholder, not the base row. `hiddenpowerwater` is the last of the 17 keys in `data/mods/gen5/moves.ts:382-451` [V by grep].
  - **Repair:** preserve the canonical base data and independently keyed typed aliases.
- **The production generator does not have this overwrite.** `generate_teams.cjs:59-81` retrieves by vocabulary name (reviewer citation; not re-opened).
- **Rules for W25 and every Hidden Power consumer:**
  - Pass the active `hp_type` into **every** pick and into `resolve`. Resolve BP from the active `hidden_power_power`. Transform copies both (`transform.py:89-104`, reviewer citation).
  - **Print `Hidden Power`**, not the typed alias (`gen3/scripts.ts:181-182` [V]: `if (move.id === 'hiddenpower') movename = 'Hidden Power'`).
  - **Mimic / Sketch identity normalisation.** Mimic and Sketch currently write the donor's identity (`copy_moves.py:307-324`, reviewer citation). Normalise the Hidden Power family identity for comparison and execution, without leaking the donor's type.
  - Preserve the canonical family for Counter and for the freeze exceptions.
  - **Ingestion.** The simulator's `hpType` can come from `set.hpType`, not only from the IVs (M12 amend: `sim/pokemon.ts:430-432`, [NV here]). Honour, or reject at ingestion, a conflicting explicit `hpType` or typed alias.
  - The reviewer statically checked all 16 type-chart IV templates and the Gen 3 random-team IV adjustment, and found no mismatch. That settles random teams, not arbitrary supplied sets.

**X27. Items batch R4: cross-batch rules** (R4 verdict section 5; R4 amend; *(sixth pass)* R4 amendment verdict, and the R4 amendment-2 report). The R4 amendment verdict is **AMEND**: it approves the source and eight specific pin replacements, not final acceptance. The amendment-2 bytes need renewed review, and the pins they changed need new approval (README rule 7).
- **A type item's factor follows the item wherever Trick moves it**, including into the **switch-time Pursuit intercept**.
  - The intercept now passes its move type: `held.attack_modifier(..., False, move_type=typ)` with `typ = table.type[move]` (`gpu_engine/pursuit.py:65,70-75` READ).
  - Simulator basis: the intercept calls `useMove` with the active move `pursuit` (`gen3/moves.ts:513-516` [V]). Black Glasses' `onModifySpA` multiplies by 1.1 when `move?.type === 'Dark'`, reading the current holder's item (`gen3/items.ts:48-57` [V]).
  - The amendment retired R4's Black Glasses `invalid_if_holder` conditional (`ported/r4.json`, report). Black Glasses stays admitted by its listed row.
  - Every batch that changes the held item (M10 Trick / Thief / Covet) or computes damage reads the **current** item (X18).
  - *Open (report):* any Pursuit damage model **outside** `pursuit.py` (posterior, belief or witness paths) was not searched for, and would now disagree for a Black Glasses holder. Also, `items.py:116-117`'s docstring ("Pursuit's Dark intercept is no type item") is stale and is left for the next re-pin of `items.py`.
- **Pinch berries at the +6 cap.**
  - **The simulator eats the berry and prints a zero boost.**
    - `eatItem` prints `-enditem|X|<Berry>|[eat]` and runs `onEat` with no boost precondition (`sim/pokemon.ts:1802-1808` [V]).
    - `boost()` caps the request (`sim/battle.ts:2067` [V]; `getCappedBoost`, `sim/pokemon.ts:1231-1240` [V]).
    - With `boostBy` 0, the non-secondary, non-self branch prints `-boost|X|<stat>|0` with no `[from]` (`sim/battle.ts:2111-2114` [V]).
  - **The engine's numerical path matches**: it eats at the cap and the stage stays 6 (`items.py:180-189`, report).
  - *(sixth pass)* **The reviewer's ruling (R4 amendment verdict section 1): an explicit refusal is NOT acceptable for unrestricted FULL admission.** It is acceptable only as an interim diagnostic safeguard. Implement the zero-delta callback, the semantic payload and the FULL projection for all five stat berries, with both-owner tests; otherwise exclude the affected berries at FULL admission. Numerical consumption alone is insufficient. The reviewer cites `sim/pokemon.ts:1802-1808` and `sim/battle.ts:2111-2114` ([V] in this pass).
  - *(sixth pass)* **PROPOSED, NOT YET REVIEWED** (the R4 amendment-2 report's replacement text; the amendment is committed and awaits its review): **The public event at the cap is emitted, for all five berries.** The callback owns a zero-delta receipt (old 6, new 6; `engine_pinch_item_callbacks.owned`). The lifecycle semantic BOOST carries delta `raw[:,8]-raw[:,7]` (0 at the cap). The FULL writer selects a second schema per berry, `|-enditem|<mon>|<Berry>|[eat]` + `|-boost|<mon>|<stat>|0` (sim/pokemon.ts:1806; sim/battle.ts:2067, 2113-2114).
    - This pass re-opened those simulator lines [V]: `-enditem … '[eat]'` at `sim/pokemon.ts:1806`; `getCappedBoost` at `sim/battle.ts:2067` (its clamp at `sim/pokemon.ts:1237`); the zero-boost print at `sim/battle.ts:2113-2114` for a non-Ability, non-secondary, non-self effect.
    - The report's own doubts, unverified: whether the FULL compiler accepts the cap tuple, and how the v4 encoder and retained consumers handle a BOOST event of amount 0. The changed device files' pins and declared deltas need the reviewer's approval.
  - Below the cap, Apicot and Ganlon have FULL templates: CLOSED in source, execution pending (R4 amendment verdict section 1); the Ganlon not-eaten control the reviewer asked for is in the amendment-2 report (PROPOSED, NOT YET REVIEWED).

**X28. Registration fixes a wire batch must know** (M13/I4 registration fix; that session ran nothing).
- **`mimic_restore` dtype (W26).**
  - `copy_moves.MIMIC_RESTORE_DTYPE = jnp.int8`.
  - Mimic's write and Mimic revert's leaf output are cast to int8. Revert's restored PP keeps the PP array's dtype.
  - Sketch passes the leaf through uncast, and a test checks that it stays int8.
  - W26 keeps every write cast. The record's upper bound of 16 (Mimic's max PP, 10·8/5) comes from `g10_callers_copy.md:90` and was not re-derived from the simulator.
- *(eighth pass)* **`nature [B,2,6] int32` and `item_pick` move to W19** (W19 section below; `g13_nature_quick_claw.md` 2 and 4). G13's earlier "default 0, fallback to 0 as for `happiness`" is superseded for any real holder that can receive an I2 berry.
- **`g10_callers_copy.md:90` is stale.** It says `mimic_restore` "replaces `mimic_slot` + `mimic_pp`, 12 int32 = 48 bytes". The pair is 2 × 12 int32 = **96 bytes**, so the net is −48 (M13.R8). That file is outside this pass's write list; its owner corrects it.
- **`held_extra_draws` in G13 (W21).** `g13_nature_quick_claw.md` now describes `held_extra_draws [B,2,15] int32` as a named saved leaf restored through suspension, and lists it in its I4 wire list (`state.py`, `transition.py` save/restore). Its section 2 leaf table has **no** `held_extra_draws` row, because the session could not confirm a construction default or the exact reset sites. **W21 states both** when it allocates the leaf (`g07_volatile_bits.md` 5.0 gives the INFERRED default).

---

## Eighth pass: proposal H as ruled (W18, W19, W20, W22, W23) and gates G2, G3, G7, G8, G9

*(eighth pass)* Sources: proposal H (the proposed sections for these five batches and the gate notes) and the **module reviewer's verdict on it** ("module-H verdict"), which accepts, amends or replaces specific proposal lines. Each section below is proposal H's text **as amended**: every "replace H :n with" instruction is applied literally, and the verdict's binding quote blocks are verbatim. Markings: as stated for the eighth pass under "Adding sections" (simulator citations [NV here]; repository citations are the reviewer's or proposal H's). Choices proposal H left to the reviewer are recorded as decided.

**Gate state after this pass:** **G2 CLOSED** (these five sections). **G3 CLOSED** (M03.R10). **G7 CLOSED** (M09d *Batch* line). **G8** and **G9** carry the module reviewer's binding text (W18 below; M15.R6) and **still require the reviewer's wire-chance review**.

**Module review of these five batches (module-H verdict section 9).** No standalone module verdict exists for F-CRIT, I2, I3, I6 or A2. **Each wiring batch's own static review may stand as the mechanism review**, provided it explicitly rules the helper / table behaviour, pin fidelity, chance and state changes, public consequences, tests and admission delta, not just the transition call sites. No separate pre-wire module package is required. This is not advance acceptance of unwritten code.

**Classes and waves** follow the v3 plan, not v2 (proposal H's classifications were based on v2): W18 BEHAVIOURAL (wave 9); W19 ADDITIVE (wave 6; its new leaves and saved coordinate are additive under the relaxed rule); W20 ADDITIVE (wave 11, after W18, W19 and W24); W22 ADDITIVE (wave 9); W23 ADDITIVE (wave 6). See "Waves".

### W18: F-CRIT (Focus Energy, Scope Lens, Lucky Punch, Stick in full) *(eighth pass)*

*Batch:* **W18-F-CRIT**. Verdict on proposal H: **AMEND**; **G8: ACCEPT the saved copy** (module-H section 1), subject to the wire-chance review. Proposal H's admissions, both B00 retirements, the exact ratio table, the Focus Energy lifecycle, the holder-specific modifiers and per-hit indexing are **accepted**. Design: `g14_crit_ratio.md`; code: `gpu_engine/critical.py`.

*Admits (exact ids):* move `focusenergy`; items `scopelens`, `luckypunch` (none is in a ported fragment today, proposal H).

*Retires:* `B00:stick` (`ported/b00_baseline.json:365-367`: a Farfetch'd holder of a high-crit move, a Transform holder and a Trick holder) and `B00:trick` (`:368-370`). Stick is already admitted conditionally (PF `I-stick`, "non-high-crit moves only"); W18 owes its `conditional_reproofs`.

*Required behaviour at the pin:*
- **Crit roll** (`getDamage`): `critRatio = runEvent('ModifyCritRatio', source, target, move, move.critRatio || 0)`, default `move.critRatio` 1 (`sim/battle-actions.ts:1682`; `sim/dex-moves.ts:486`). Gen ≤ 5 clamps it to 0..5 with `critMult = [0,16,8,4,3,2]` (`:1683-1685`). The crit is `randomChance(1, critMult[ratio])`, only when `move.willCrit === undefined` (`:1695-1701`), then CriticalHit (Battle Armor, Shell Armor; `:1703-1705`). The roll comes after `basePowerCallback` and immunity (`:1660-1679`) and before BasePower (`:1708`). A `damageCallback` or OHKO move returns earlier (`:1664-1670`).
- **Exact ratio table:** 1 → 1/16, 2 → 1/8, 3 → 1/4, **4 → 1/3**, 5 → 1/2. **Scope Lens alone plus a high-crit move is ratio 3, not 4** (correcting proposal H's G8 example).
- **`focusenergy`:** Status, accuracy `true`, target **`self`**, flags `snatch` and `metronome`, `volatileStatus: 'focusenergy'` (`data/moves.ts:5977-6006`). Its start prints `-start <mon> move: Focus Energy`, silent only for costar / imposter / psychup / transform effects (`:5988-5997`); `onModifyCritRatio` +2 (`:5998-6000`). No `onRestart`, so a second use fails (`sim/pokemon.ts:2006-2007`). No Gen 3-8 override (proposal H's grep).
- **`scopelens`** +1 (`data/items.ts:5580-5591`). **`luckypunch`** +2 when `user.species.name === 'Chansey'`; **`stick`** +2 when `user.species.id === 'farfetchd'` (`data/mods/gen4/items.ts:279-286,431-438`).
- **Species under Transform:** `transformInto` calls `setSpecies(donor)` and sets `transformed = true` (`sim/pokemon.ts:1310-1312,1412`), so Lucky Punch and Stick test the **transformed** species (engine: `transform_species`, `state.py:104-105`).
- **Beat Up (confirmed by the reviewer):** Gen 3 replaces the Atk/Def stat calculations through its Special handlers, not the `ModifyCritRatio` source (`gen3/moves.ts:31-55`; `sim/battle-actions.ts:1682-1705`). **The executing attacker supplies the item, species and Focus Energy on each eligible hit**, not the contributing teammate.

*Order (X7):*
- The crit roll is at **10.3**, inside each hit's damage calculation: per hit inside W05's loop, plus the second hit at `effect[s][0]` (`transition.py:1493-1497`).
- *(replaces proposal H :65-67, 96)* **All three Pursuit sites must use the full ratio.** Prefer computing the crit once in `pursuit.intercept` and returning the resolved result to both device consumers. Otherwise all three must use the identical pre-interception state, item, effective species, Focus Energy, target ability and roll. `pursuit.py:81-83` and `transition.py:824-826,839-841` cannot retain the current shortcut. Also include **W17's failed-kick `getDamage` calculation** (`gen3/moves.ts:360-364,375-379`).
- *(replaces proposal H :67)* **Focus Energy is `self`, not a field / side target**; it follows ordinary `tryMoveHit` after Try (`gen3/scripts.ts:306-322`). Accuracy `true` means **no accuracy draw**.

*Draws:*
- *(replaces proposal H :86, 97-98, adapter included)* **One actual roll per eligible hit**, even when armor subsequently vetoes it. **No crit roll** for a fixed callback, OHKO, a zero / null BP return, a `willCrit` override (Future Sight and Doom Desire are `willCrit: false`) or a stopped hit.
- Ratios 1, 2, 3 and 5 keep their existing per-hit 16-way coordinates (`draws[s][4]` at hit 1, `effect[s][0]` at hit 2, the `multihit` crit columns at hits 3-6; X22), thresholds 1, 2, 4, 8 (`critical.py:21`). **The 5/16 approximation for ratio 4 is removed**, in the simulator adapter as well (`chance_hooks.cjs:301-305`).
- **G8 binding text (module reviewer; subject to the reviewer's wire-chance review):**

  > `crit_third [B,2,6] int32`, bound 3, salt 3605551; `crit_third_draws [B,2,6] int32` is mandatory saved state. Save on suspension, preserve through replacement/hazard chains, restore before resumed execution. Ratio 4 reads `crit_third[actor,hit−1] == 0`; other ratios retain their existing per-hit 16-way coordinates. Both planners and conditional-law replay must use the saved draw or refuse unsupported replay.

- The faster-Baton-Pass / slower-Focus-Energy high-crit actor is a sufficient counterexample for saving (`transition.py:2787-2795`). G01 3.2 rule 4 governs; G01's old "no" for `crit_third` is superseded (pending edit to `g01_multi_hit.md`, held by another session).
- Saved streams replay the **original** draw through repeated suspension and are never overwritten with fresh input on a resumed pause ("Waves").
- G01 3.2 rule 5 mirrors: `fidelity.py` and `v2e_regress.py` gain salt 3605551. The CUDA chance kernel does not draw appended streams; W18's RESULT adds `crit_third` to the registered CUDA gap.

*State:*
- Bit 9 `FOCUS_ENERGY` (`g07_volatile_bits.md:31`): set by Focus Energy and Lansat (W20); Baton-copied (X8 F-CRIT row); not cleared by Gen 3 Haze; not copied by Transform; cleared on departure and faint (X8).
- `CriticalTable` appended columns `scope_lens [I]`, `lucky_punch [I]`, `chansey [S]`. `ratio(...)` gains `focus_energy` and reads the attacker's **current** item and **current** species (`transform_species` when transformed).
- `crit_third_draws [B,2,6] int32`, appended to `BattleState` (G8 text); allocation position in "Waves".

*Restrictions this batch must place:*
1. **Snatch × Focus Energy** (Focus Energy carries `snatch`, `data/moves.ts:5985`). Write the bit to the effective user (X13), or refuse `focusenergy` alongside `snatch` (pool-level `invalid_with.moves: ["snatch"]`) naming W27 as the retiring batch. If `snatch` is not admitted, no refusal is needed (INFERRED, proposal H); W18 checks the loaded list.
2. *(replaces proposal H :83)* **Sleep Talk is already admitted (`b00_baseline.json:151`). Wire and prove successful called Focus Energy and the zero-PP nonexecution case now, or explicitly refuse the combination until W25. Other unadmitted callers remain refused.** Focus Energy lacks `nosleeptalk` and `charge` (`data/moves.ts:5985`; `gen3/moves.ts:565-577`).
3. **Psych Up** does not copy Focus Energy (M13.R7). Nothing to do until W26.

*Earlier refusals it retires:* `B00:stick`, `B00:trick`. The planner refusal `CRIT_RATIO_UNREPRESENTABLE` (`chance_consumers.py:419-425`; `phase_d_chance.py:478`) is **replaced, not deleted**: *(replaces proposal H :86)* both planners and the simulator adapter **emit cuts for every reachable ratio at each hit index, including later hits**, not merely a new hit-one `<8` cut, and declare `crit_third.{s}.{h}` live only at ratio 4.

*Public consequences (per-wire audit list)* *(replaces proposal H :89-91)*:
- **Preserve the public Focus Energy start and the silent Baton transfer.** A repeat failure prints a fail line (INFERRED, proposal H).
- **No automatic Scope Lens, Lucky Punch or Stick reveal from a crit.** The existing posterior kernels condition damage on the observed crit (`device_set_posterior.py:465`, `device_set_posterior_out.py:176`); the reviewer found no crit-frequency likelihood there. **Audit the actual model-facing fields and live-world reconstruction**, not a mandatory new model column. `showdown.py:5170-5190` already recognises Focus Energy transfer but warns of narrower downstream materialisation.
- No leak of `crit_third` before the crit shows.

*Conditions of acceptance (binding):*
1. **Admit `focusenergy`, `scopelens`, `luckypunch`; retire `B00:stick` and `B00:trick`.** X24 literal delta `_ids('move', 'focusenergy') | _ids('item', 'scopelens luckypunch')`, retirements `{'B00:stick', 'B00:trick'}`, no other admissions.
2. **One crit function.** Every crit site uses the full ratio with the attacker's current item, current (transformed) species and Focus Energy: hit 1, hit 2, W05's loop, Beat Up's per-hit path (W17), W17's failed-kick `getDamage`, and **all three Pursuit sites** (Order above). Delete the `None` = no-Stick shortcut wherever a holder can reach it.
3. **Exact ratio 4:** `crit = (ratio == 4) ? (crit_third[s][hit-1] == 0) : (roll16 < CRIT_THRESHOLD[ratio])`, with one actual roll per eligible hit (Draws). *(replaces proposal H :97's "trajectories that never reach ratio 4 stay bit-identical")* **"Previously admitted trajectories with unchanged resolved crit ratio and no corrected dispatch defect retain their original draw coordinates and results."** New Scope Lens and Focus Energy intentionally change ratios other than 4 too. The armor veto follows the chance event.
4. **Register `crit_third`** in `ChanceInputs`, the sampler and the mirrors, **and the saved `crit_third_draws`** (G8 text). Both planners and `conditional_law` use the saved draw or refuse the replay.
5. **Focus Energy lifecycle.** Fails if already set. `FOCUS_ENERGY` ORed into the Baton mask (X8, named constant), the faint clear and departure. Haze leaves it set. Transform does not copy it. `move_proof_contract` maps `focusenergy`.
6. **X20.** No same-turn later draw is created by Focus Energy's success (its user has no second action that turn; INFERRED, proposal H). State it in both planners' declarations, with a test that both speed orders produce no new same-turn cut.
7. *(amends proposal H :101)* **Mirrors.** `damage_calc.py:77-78` does omit Razor Wind. Correct any enabled mirror claiming those crit probabilities, or explicitly retain its unsupported boundary.

*Proof (owed by W18):* every ratio 1-5 at its boundary draw, ratio 4 at all three `crit_third` values, **at hit 1 and at later hit indices**; Focus Energy with a high-crit move, Scope Lens, and both together (ratio 5); **Scope Lens plus a high-crit move (ratio 3)**; Lucky Punch on Chansey, on a non-Chansey, and on a Ditto transformed into Chansey; Stick on Farfetch'd with a high-crit move (the I-stick re-proof), Transform and Trick; Battle Armor / Shell Armor after a successful roll (roll still consumed); no roll for a fixed callback, OHKO, zero BP, `willCrit` and a stopped hit; Focus Energy repeat failure, Baton Pass, Haze, switch and faint; the Pursuit interception at a non-default ratio, identical at all three sites; W17's failed-kick crit; Beat Up per hit with the executing attacker's item; **a resumed turn with a queued ratio-4 actor** (the Baton Pass counterexample), across repeated suspension; Sleep Talk calling Focus Energy and the zero-PP nonexecution case, or the explicit refusal. PF families `SG-focusenergy`, `I-scopelens`, `I-luckypunch`, `I-stick` (`conditional_reproofs`), cross `D02`. Wave-9 cross test with W22: a crit against a boosted Metal Powder Ditto ("Waves").

### W19: I2 (Oran, Sitrus and the five flavour berries) *(eighth pass)*

*Batch:* **W19-I2**. Verdict on proposal H: **AMEND; coordinate (A) chosen** (module-H section 2). No standalone I2 module verdict; the batch's own static review stands as the mechanism review (section intro). Design: `g13_nature_quick_claw.md` (code in `berries.py`, `items.py`, `state.py`, `state_from_pool`).

*Admits (exact ids):* `oranberry`, `sitrusberry` (PF I-oranberry, I-sitrusberry); `figyberry`, `wikiberry`, `magoberry`, `aguavberry`, `iapapaberry` (PF I-confuseberry). None is in a ported fragment today (proposal H).

*Retires:* nothing.

*Required behaviour at the pin:*
- **Confirmed: residual order 10, subOrder 4, not Update, for all seven berries.** The Gen 3 overrides explicitly remove `onUpdate` (`gen3/items.ts:2-12,91-101,127-137,214-224,269-279,358-371,417-427`). Each eats when `hp <= maxhp/2`.
- **Heal:** Oran 10, Sitrus 30 (Gen 3 override), the flavour berries `max(1, floor(maxhp/8))`, through `heal` (positive amount ≤ 1 becomes 1, truncated; false at 0 HP, inactive or full HP; prints `-heal <mon> <hp> [from] item: <Berry>`; `sim/battle.ts:2294-2309,2329-2330`). `eatItem` refuses at 0 HP or when inactive, then prints `-enditem <mon> <Berry> [eat]`, runs `onEat`, sets `lastItem`, clears the item and sets `ateBerry` (`sim/pokemon.ts:1791-1829`).
- **Minus-stat mappings (confirmed):** Figy atk, Wiki spa, Mago spe, Aguav spd, Iapapa def (Gen 6 `onEat`, `data/mods/gen6/items.ts:32-45,190-203,98-111,2-15,50-63`).
- *(replaces proposal H :159)* **Duration read iff confusion Start actually runs.** The present Gen 3 implementation of that rule is the mask `eaten & disliked & ~already_confused & ~own_tempo`. An already-confused or Own Tempo holder eats and heals **without a duration draw**. **Safeguard does not block self-inflicted confusion** (`sim/pokemon.ts:1795-1808,2000-2017`; `data/moves.ts:15610-15616`). A started confusion prints `-start <mon> confusion` (no `[from]`).
- **Superseded:** "Berries at W09's Update sites" (v2 / v3 plans) is wrong for these seven. W09's I1 berries keep `onUpdate` (no Gen 3 override for them).

*Order (X7):* position **17**, residual 10/4: the engine's existing "heal" event pair (events 2-3, `EVENT_SUBORDER` 4, tie pair 1 = `draws[:,0,9]`; `residual_order.py:30-38`; `transition.py:2919-2923`), shared with Leftovers and the pinch berries. *(replaces proposal H :194's "one event")* **One existing event pair, one handler per side, both tied orders.** No new residual event and **no extra tie pair**. X12 row added.

*Draws:*
- **Binding coordinate (module reviewer):**

  > W19 registers `item_pick [B,2] int32`, bound 60, salt 4123105, and saved `item_pick_draws [B,2] int32`. The residual holder's side indexes it. A successful flavour-berry confusion **Start** consumes `2 + v % 4`. Oran and Sitrus consume nothing. W20 reuses this stream for Starf; a holder has only one current item at its residual item event.

- **No reuse of the actor's action-duration coordinate** (`draws[s][7]`). No extra tie pair. 60 is divisible by 4, so the duration is unbiased (G01 3.2 rule 3).
- The stream is consumed in the residual, so it is saved (G01 3.2 rule 4); saved streams replay the original draw through repeated suspension ("Waves").
- Update G01 `:167` (owner W19, both consumers; pending edit, another session holds G01), G13 and the wave allocation ledger. Mirrors per G01 3.2 rule 5; W19's RESULT adds `item_pick` to the CUDA gap.

*State:*
- *(replaces proposal H :162, 184)* **`nature [B,2,6] int32`, immutable constructor metadata.** Zero fallback is for **legacy inactive fixtures only**. **A real holder capable of receiving an I2 berry must have verified nature provenance**, including after Trick. Reject missing / unknown nature metadata rather than silently assigning a neutral nature. Transform, Baton, switch and ability changes do not replace the individual's nature (`sim/pokemon.ts:1988-1990`). The minus-stat table lives in `berries.py`, checked at table build against the `natures` vocabulary (G13).
- `item_pick_draws [B,2] int32` (saved). Allocation positions in "Waves".
- The item clears through the existing residual item write (`transition.py:3021`).

*Restrictions this batch must place:*
1. **`last_item`.** `eatItem` sets `lastItem`. **W19 precedes W24 in v3, so W24 must retrofit its `last_item` writes** at W19's eat site (M10.R3). W19 marks its eat site with a named hook. Recycle is not admitted before W24.
2. **Own Tempo** blocks the start, so W19 needs no Update code for it (INFERRED, proposal H).
3. **Transfer.** Trick and Knock Off are wired; the residual reads the **current** item (X18).

*Earlier refusals it retires:* none.

*Public consequences (per-wire audit list):*
- `-enditem <mon> <Berry> [eat]` and `-heal … [from] item: <Berry>`: public item consumption and HP. Berry consumption narrows the item belief (existing pinch-berry pattern).
- *(replaces proposal H :175-176)* **A successful confusion start reveals the corresponding minus-stat predicate, not the full nature. Absence is negative evidence only when other blockers are ruled out; it is not evidence of a non-disliked nature if already confused or potentially protected by Own Tempo.** Do not narrow from inaccessible private ability / nature state.

*Conditions of acceptance (binding):*
1. **Admit exactly the seven ids.** X24 literal `_ids('item', 'oranberry sitrusberry figyberry wikiberry magoberry aguavberry iapapaberry')`, no retirements.
2. **Residual 10/4 only.** No Update-site eat. Thresholds as integer cross-multiplication (`hp*2 <= max_hp`); never on a fainted or inactive holder.
3. **Heal arithmetic** as above (Oran 10, Sitrus 30, flavours `max(1, max_hp // 8)`; capped; nothing at full HP). `baseMaxhp` equals `maxhp` in Gen 3 (INFERRED: no Dynamax).
4. **Confusion through the existing confusion start**, duration `2 + item_pick[side] % 4`, read iff the Start runs. Safeguard does not block.
5. **`nature` leaf** as ruled (State), covered by the state-schema and storage tests for every complete intermediate layout ("Waves").
6. **Both planners** declare `item_pick.{s}` live iff the flavour-berry confusion Start runs (X20: the next turn's confusion self-hit, nothing on the same turn, INFERRED), and use the saved copy or refuse the replay.
7. **G01 3.3 amendment** (`item_pick` owner W19, both consumers) and the mirrors (G01 3.2 rule 5).
8. *(replaces proposal H :200; mandatory)* **The proof-family subject amendment:** `residual_event` / `residual_lines` for `I-confuseberry`, `I-oranberry`, `I-sitrusberry`, including the **item, HP and confusion-absence controls**.

*Proof (owed by W19):* each berry at the half threshold and one HP above; odd max HP; flavour berries with a disliked and a neutral nature; already confused; Own Tempo; Safeguard (does not block); lethal residual damage earlier in the same residual (no eat); a Leftovers holder versus a berry holder at equal Speed (one existing event pair, one handler per side, both tied orders); a resumed turn whose residual eats a flavour berry (saved `item_pick_draws`); Trick or Knock Off of the berry before the residual, and a berry Tricked onto a holder (verified nature provenance); missing / unknown nature metadata rejected. Wave-6 cross tests: **charge / interruption through residual 10/4** (W07×W19) and **Rain Dish 10/3 → berry 10/4 with threshold crossing** (W19×W23) ("Waves").

### W20: I3 (Lansat, Starf) *(eighth pass)*

*Batch:* **W20-I3**. Verdict on proposal H: **ACCEPT with two amendments** (module-H section 3). **W20 must follow both W18 and W19**; W24 is in its base (wave 11). **It adds no stream and no saved leaf.** No standalone I3 module verdict; the batch's own static review stands as the mechanism review.

*Admits (exact ids):* `lansatberry`, `starfberry` (PF I-lansatberry, I-starfberry). *Retires:* nothing.

*Required behaviour at the pin:*
- **Lansat:** Gen 3 removes `onUpdate`; residual 10/4 at `hp <= maxhp/4` (`gen3/items.ts:153-163`). `onEat` is `addVolatile('focusenergy')` (`data/items.ts:3281-3283`): silent failure if already set (`sim/pokemon.ts:2006-2007`), otherwise `-start <mon> move: Focus Energy`. Lansat **does not consume Starf's selection draw**, does not restart an existing Focus Energy and does not generate a second start.
- **Starf:** residual 10/4 at `hp <= maxhp/4` (`gen3/items.ts:396-406`). Candidate order **atk, def, spa, spd, spe**, excluding capped stats. `sample` really does call `random(1)` for one candidate (`data/items.ts:6029-6042`; `sim/pokemon.ts:440`; `sim/prng.ts:132-137`). **Zero candidates still eats the berry**, with no selection draw and no boost line. +2, capped; **at +5 the printed increase is 1**. Prints `-boost <mon> <stat> <n> [from] item: Starf Berry`.

*Order (X7):* position **17**, residual 10/4, the same existing "heal" event pair as W19. No new event or tie.

*Draws:*
- *(replaces proposal H :249)*

  > Reuse W19's `item_pick`. The Starf selection event is live iff a Starf eat occurs and `n > 0`; choose the eligible stat at `v % n` in boost-key order. At `n=1` retain the simulator draw witness even though the outcome is deterministic. At `n=0` consume no coordinate. The planner must preserve W19's alternate flavour-duration use.

- Lansat draws nothing at the eat; it changes later crit coordinates, which belong to W18.

*State:* no new leaf. Lansat sets bit 9 `FOCUS_ENERGY` (W18 lifecycle). The boost is written to the existing `boosts`.

*Dependencies and restrictions:*
1. **W20 needs W18** (Lansat's +2 is meaningful only once `critical.ratio` reads Focus Energy, and ratio 4 needs `crit_third`) **and W19** (`item_pick`). In v3, W18 is wave 9, W19 wave 6, W24 wave 10 and W20 wave 11. *(Supersedes proposal H's v2 wave numbers.)*
2. **Snatch, Psych Up, Haze:** as W18.
3. *(replaces proposal H :236)*

   > W24 is already in W20's base in wave v3. Write the position's `last_item` on every real Lansat or Starf eat before the item clears, including already-set Focus Energy and all-stats-capped cases.

*Public consequences (per-wire audit list):* `-enditem … [eat]`, then `-start <mon> move: Focus Energy` (Lansat; the same public tracker as W18) or `-boost … [from] item: Starf Berry` (Starf). The boosted stat is public once printed. No leak of `item_pick` before the line. The quarter-HP threshold reveals the berry only by its eat (item posterior).

*Conditions of acceptance (binding):*
1. X24 literal `_ids('item', 'lansatberry starfberry')`, no retirements.
2. Residual 10/4 eat at `hp*4 <= max_hp`, alive and active, current item (X18).
3. Starf samples among stages < 6 in atk, def, spa, spd, spe order through `item_pick` (Draws text): live iff a Starf eat occurs and `n > 0`; the `n=1` witness retained; nothing consumed at `n=0`; +2 capped.
4. Lansat sets bit 9 through W18's lifecycle (Baton copy, faint / departure clear, Haze keeps it); no second start.
5. Both planners declare `item_pick.{s}` with the cut `v % n` on a Starf eat, preserving W19's flavour-duration use; the saved copy is replayed on resume.
6. `last_item` written at every real Lansat / Starf eat (restriction 3). G01's `item_pick` consumer cell already names Starf.
7. PF subjects are residual, as for W19 (`residual_event` / `residual_lines`).

*Proof (owed by W20):* both berries at the quarter threshold and one HP above; Starf with 5, 3 and 1 eligible stats (the `n=1` witness) and with all five at +6 (eaten, no draw, no boost line); Starf at +5 (prints 1); Lansat with Focus Energy already set (no second start, `last_item` written); Lansat then a high-crit move next turn (ratio 4 through W18); Baton Pass of Lansat's Focus Energy; a resumed turn with a residual Starf eat; `last_item` at every real eat. The reviewer's wave-plan condition: **prove that confusion duration and Starf selection cannot both consume the same `item_pick` coordinate in a reachable turn** (the module reviewer's basis: one current item per holder at its residual item event), otherwise allocate independent draws. PF families `I-lansatberry` (cross `D02`), `I-starfberry`.

### W22: I6 (Metal Powder) *(eighth pass)*

*Batch:* **W22-I6**. Verdict on proposal H: **AMEND; required input (a) chosen** (module-H section 4). **Proposal (b), the holder-level refusal, is rejected.** No standalone I6 module verdict; the batch's own static review stands as the mechanism review. Home: `gpu_engine/items.py` (`defense_modifier`).

*Admits (exact id):* `metalpowder` (PF I-metalpowder). *Retires:* nothing.

*Required behaviour at the pin:*
- **Defense ×2 only, untransformed Ditto only:** `onModifyDef` returns `chainModify(2)` when `pokemon.species.name === 'Ditto' && !pokemon.transformed` (`data/items.ts:3996-4012`). No Gen 3-7 override. **Never Special Defense.** A transformed Ditto and a non-Ditto transformed into Ditto both lose it (`transformed` is true, `sim/pokemon.ts:1312`).
- **The item modifier survives a critical hit:** the crit ignores positive defensive **stages**, then the simulator applies ModifyDef (`sim/battle-actions.ts:1744-1769`).
- **Confusion** explicitly calls physical `getDamage(..., 40)` (`gen4/conditions.ts:77`; `sim/battle-actions.ts:1649-1655`), so the holder's own Metal Powder applies to its self-hit.
- **Beat Up is unaffected** (Gen 3 Special; replaces the defender's SpD with base Def, `gen3/moves.ts:31-55`).

*Order (X7):* position **10.3**, the Defense stat inside every physical damage calculation, and the confusion self-hit at position 2 (priority 3). One ModifyDef chain with the holder's ability, through Q12.

*Draws:* none. *State:* no new leaf; reads the existing `transformed [B,2]` (`state.py:104`).

*Required change* *(replaces proposal H :294, 302, 307-309)*: a **required keyword `transformed`, no default**, on `items.defense_modifier`, and:

> Thread `transformed=` through every shared defense-modifier caller: normal and per-hit damage, confusion self-hit, Pursuit, `device_set_posterior.py:451`, **`device_set_posterior_out.py:161`**, and direct test callers. The confusion path currently applies only `traits.defense_modifier` (`transition.py:1199–1209`); compose the item and ability factors through the same Q12 chain as ordinary damage. Include delayed physical launch and kick-crash damage if independently calculated. Preserve the existing transformed-strike posterior refusal, explicitly passing false only on a proven untransformed domain. The engine damage path itself must support transformed combatants.

*Mirror finding (module reviewer):* `tier2.py:841-851` lacks Metal Powder, as does the defensive chain in `damage_calc.py:776`. A device helper change alone will not establish host parity. **Implement the same likelihood where enabled or apply an aligned, explicit inference refusal. Do not refuse the underlying Ditto battle.**

*Public consequences:* no reveal line; the only public effect is damage taken. The device set-posterior producers' defender-item support includes Metal Powder through the threaded helper; the host mirrors agree or carry the aligned inference refusal above.

*Conditions of acceptance (binding):*
1. X24 literal `_ids('item', 'metalpowder')`, no retirements.
2. Def ×2 only, for an untransformed Ditto holding the item **now** (X18). Never SpD. Never Beat Up. The factor survives a crit.
3. The threading text above: one `defense_modifier` with the required `transformed`, at every caller, the confusion self-hit composed through Q12.
4. Host parity (`tier2.py`, `damage_calc.py`) or an aligned explicit inference refusal; the battle itself is not refused.
5. Mirror statement (README rule 8).

*Proof (owed by W22):* a physical hit on an untransformed Ditto holder versus no item and versus a non-Ditto holder; a special hit (unchanged); a transformed Ditto (lost); **crit plus positive Defense stages** (stages ignored, item kept); a confused Ditto's self-hit; **Explosion's post-modifier Defense halving**; the **transformed-into-Ditto negative control**; Trick moving the item away mid-battle; W05's multi-hit into a Metal Powder Ditto; Beat Up unaffected. Wave-9 cross test with W18: **a crit against a boosted Metal Powder Ditto**. PF family `I-metalpowder` ("Defense doubled for Ditto", Def only at the pin).

### W23: A2 (Rain Dish) *(eighth pass)*

*Batch:* **W23-A2**. Verdict on proposal H: **ACCEPT** (module-H section 5): proposal H's W23 section (its lines 333-369) matches the pin. No standalone A2 module verdict; the batch's own static review stands as the mechanism review.

*Admits (exact id):* ability `raindish` (PF A-raindish). *Retires:* nothing.

*Required behaviour at the pin:*
- Rain Dish is the **existing ability residual event, 10/3, not `onWeather`** (`gen3/abilities.ts:189-199`). With **effective rain at that handler** and an **active living holder**, heal `min(missing_hp, max(1, baseMaxhp // 16))`. **No `active_turns > 0` condition.**
- `effectiveWeather` is `''` while any active, non-fainted Pokémon has a weather-suppressing ability (`sim/field.ts:101-112`; `sim/pokemon.ts:2213-2215`); the engine's `weather.effective` implements Air Lock / Cloud Nine (`weather.py:34,38-40`).
- `heal` prints `-heal <mon> <hp> [from] ability: Rain Dish` (no `[of]`). Weather's own residual is order 8, so rain that expires this turn gives no heal (INFERRED, proposal H).
- **Added by the reviewer (binding):**

  > Evaluate the current ability and effective weather at the handler, not a pre-weather snapshot. Read the updated HP at the following item event. Rain Dish can prevent a half-HP berry from being eaten by healing above its threshold. A positive heal alone produces the ability-attributed HP line. Preserve Trace/ability replacement attribution; do not infer the copied ability as the original set ability.

*Order (X7):* position **17**, residual 10/3: the existing "ability" event pair (Speed Boost, Shed Skin). **The existing `residual_order.py:30-38` pair suffices**: no new event, no new tie. Speed sorts before subOrder across holders (`sim/battle.ts:419-425`): **Rain Dish precedes the same holder's Leftovers or berry, not necessarily every opposing item event.**

*Draws:* none. *State:* none (reads `weather`, the effective-weather predicate and the current `ability`).

*Public consequences:* a positive heal is a public ability reveal (`device_public.reveal_ability` pattern) plus public HP, in both folds; no line and no reveal at full HP or under Air Lock / Cloud Nine. Copied abilities keep their Trace / replacement attribution.

*Conditions of acceptance (binding):* X24 literal `_ids('ability', 'raindish')`, no retirements; the heal inside the existing "ability" event, gated by `weather.effective(...) == RAIN` at the handler, amount `min(missing_hp, max(1, max_hp // 16))`, no heal at full HP or 0 HP, no `active_turns` gate; reveal on a positive heal only, in both folds; X12 row "Rain Dish, 10/3" (added); mirrors: none expected, stated by W23.

*Proof (owed by W23):* rain versus no rain; Rain Dance's last turn (no heal); Drizzle rain; Air Lock / Cloud Nine on either side; full HP; max HP below 16; Rain Dish then the **same holder's** Leftovers (3 before 4); equal Speed against the opponent's Speed Boost or Shed Skin (one tie pair); a Traced Rain Dish (attribution); **Rain Dish 10/3 → berry 10/4 threshold crossing** (the berry not eaten because the heal lifts HP above half; wave-6 cross test with W19). PF family `A-raindish`, cross `S07` and `A-weathersuppress`.

---

## Waves *(eighth pass)*

Sources: the reviewer's relaxed wave-limit verdict, the reviewer's wave-plan-v3 verdict (**G11 ACCEPT: retain the 13-wave plan; G10 CLOSED; writing ahead approved, subject to the amended W03b interface freeze**) and the module-H verdict section 9. The full plan with per-wave allocation tables is wave plan v3.1 (a planning document, not in this repository); this section is the binding summary.

1. **Behavioural versus additive.** **Additive** schema extensions (an appended leaf, independent slot counters, a new saved draw; adding a move to an existing refusal set) **do not** consume the structural-owner allowance. Changing existing field semantics, execution order, hit dispatch, survival handling, caller dispatch or the posterior evidence algorithm does; changing evidence production or interpretation does. **11 BEHAVIOURAL owners, confirmed:** W05, W06, W07, W09, W10, W18, W21, W24, W25, W26, W27 (W09: Update timing for existing consumers; W18: replaces an existing crit probability; W24: mid-turn item ownership and retrofitted consumption sites; W26: departure, slot replacement and ability-installation order). **ADDITIVE:** W08, W11, W12, W13, W14, W15, W16, W17 (if G1 = (a)), W19, W20, W22, W23. W07 must actually raise the existing semi-invulnerability refusal in both device producers; W12 must prove Revenge's existing `hit_by` predicate across Substitute and multihit (`device_set_posterior.py:648-650`, `engine_device_law.py:238-240`).
2. **Limits.** At most **three** independent batches per wave (**two** for the pilot), at most **one** behavioural owner per wave. **W05, W25 and W27 stand alone** (hit dispatch, caller dispatch, interception); W06 and W21 are also alone in this plan. Also isolate genuinely new posterior algorithms and shared survival / order rewrites. Several additive owners in a wave need names, types, shapes, bounds, salts, integrated positions and reset / Baton / suspension policies **frozen before authorship**; no consumer reads a field by position.
3. **The 13 waves** (integration order within a wave):

   | Wave | Batches | Behavioural owner |
   |---|---|---|
   | 1 (pilot) | W13, W15 | none |
   | 2 | W05 | W05 (alone) |
   | 3 | W08, W12 | none |
   | 4 | W09, W14, W16 | W09 |
   | 5 | W06 | W06 (alone) |
   | 6 | W07, W19, W23 | W07 |
   | 7 | W10, W11, W17 | W10 |
   | 8 | W21 | W21 (alone) |
   | 9 | W18, W22 | W18 |
   | 10 | W24 | W24 |
   | 11 | W26, W20 | W26 |
   | 12 | W27 | W27 (alone) |
   | 13 | W25 | W25 (alone) |

   W19 (with `nature`, `item_pick`, `item_pick_draws`) stays additive in wave 6; W20 stays additive in wave 11, after W18, W19 and W24; W18 behavioural and W22 additive in wave 9; W27 isolated. Allocation positions after wave 5 are regenerated in plan v3.1 for W19's three rows and W27's `bounce_accuracy` pair.
4. **Authorship base versus integration base.** The **authorship base** is immutable: wave 1's pilot and the write-ahead batches are authored from the same immutable base carrying W03b's **amended** interfaces. **W05, W08 and W12 may be written ahead** from that base, as **provisional patches, not integrated acceptances**; W08 may use the frozen W13 interface contract and W12 may target W05's agreed hit-loop interface. Each wave's **integration base** is the closure commit of the previous integrated wave. Before serial integration, each write-ahead batch is **rebased onto its actual predecessor and rechecked**: W05 against W15's resolved power, Present / Substitute branch and per-hit secondary handling, and W13's residual / faint paths; W08 against W13's actual residual table and tie coordinate, suspended impacts included; W12 against W05's hit loop, Revenge aggregation, Dream Eater drain and action-counter boundaries; and all affected public consequences, state positions, planner partitions, saved schemas and cross tests. Semantic refits need renewed static review. **Authoritative deltas and pins come only from consecutive integrated commits.** The integration checklist's step 0 (common-parent check) distinguishes the two bases.
5. **Integration checklist amendments (binding).**
   - Every **complete intermediate layout** of the wave is written and tested: each decodes, current roots round-trip, partial or ambiguous layouts are refused, and historical defaults are allowed only where provenance makes them safe.
   - **Old PRNG streams unchanged** and key advancement unchanged; **new streams independent: test distinct salts and exact reference samples, not that random outputs always differ** (independent finite draws can coincide).
   - A **mixed suspension / resumption test** with deliberately different fresh and saved values for every new stream of the wave together.
   - **Saved streams replay the original draw through repeated suspension**, never overwritten with fresh input on a resumed pause.
   - Planner partitions, conditioned identities and predecessor digests verified at **every** integration step. Dropping a sibling requires mechanical regeneration and revalidation of the remaining allocations.
   - Per-batch static acceptance, and one final heavy pass per integrated wave.
6. **Gate state.** G0 (amended W03b interfaces frozen): owed before wave 1's base. G1 (`party_order`): open. **G2, G3, G7: CLOSED** (this pass). G4, G5: open (W25). G6: every integrated merge. **G8, G9: binding text recorded (W18; M15.R6), pending the reviewer's wire-chance review.** **G10: CLOSED.** **G11: ACCEPTED** (classes confirmed; W11's posterior form ruled, M09a.R2). W09 P6 stays with the Captain. Later wire-level approvals remain the reviewer's: W06 allocation order, W10 `last_move`, W21 defaults, G5, and jointly G8 / G9.
7. **Allocation freeze for waves 1-3: approved as written**, with: the committed W03b baseline has 82 `BattleState` and nine `ChanceInputs` fields (reconfirm against the amended base); the **`residual_ties` columns frozen** (M09b.R1); W05's bounds and per-hit indexing agree with G01; W08's slot defaults, landing-side accuracy and W12's action-count policy agree with G05 and M11b.R2.
8. **Same-wave cross tests changed by this pass:** wave 6: **W07×W19 charge / interruption through residual 10/4**, and **W19×W23 Rain Dish 10/3 → berry 10/4 with threshold crossing** (they replace the earlier "berry at W09's Update" tests); wave 9: **W18×W22 crit against a boosted Metal Powder Ditto**.

---

## Rulings of 17 December (ninth pass)

Sources, all of 17 December 2026: the reviewer's **W03b amendment verdict** (W03b amendment closure, the held pins, the F1 ordinary comparator, the G8 / G9 / W19 wire-chance allocations); the reviewer's **wave-batches verdict** (W15 accepted with named changes; W13, W08 and W12 amend); the reviewer's **W05 verdict** (amend: Mental Herb, Rough Skin); the reviewer's **pilot-amendments verdict** (wave 1 cleared with named changes; W08 amend, Forecast). Where the pilot-amendments verdict corrects the wave-batches verdict, the later text binds. Repository and simulator citations behind these rules are the reviewer's, [NV here]; nothing was run for this pass. Each list below is **binding on later authors**. The G8 / G9 / W19 allocations and the `multihit` / `residual_ties` positions are in `g01_multi_hit.md` 3.3 (rows `crit_third`, `item_pick`, `bounce_accuracy`, `multihit`, `residual_ties`) and are not repeated here.

### W03b (Psywave)
1. **Planner axis:** as "W03b", "Amendment rulings", *Planner axis* (raw bound 30300, 101 equal-mass cells of 300 raw members each). Both planners use the closed selected set.
2. **Own refusal-list fragment:** as "W03b", "Amendment rulings", correction 3 (`ported/m11a_psywave.json`, batch `W03b`, conditional `W03b:psywave`; `m11a.json` keeps its five admissions and changes only explanatory notes).
3. **Temporary whole-request refusal, `SAVED_RANDOM_POWER_QUEUED_MOVE`.** Native resume refuses the whole request when the queued active's known moves (Sleep Talk included) can reach a random-power consumer. The name is `SAVED_RANDOM_POWER_QUEUED_MOVE` (formerly `..._QUEUED_PSYWAVE`); the private predicate is renamed with it; no compatibility alias. W15 may broaden it to all four readers. W25 revisits the reachability predicate once callers can select moves outside the active's own moveset. A refused case is a named native-oracle gap: never counted as agreement, never silently dropped from a required population; it blocks only a selected training / search / evaluation / proof path that requires that native comparison, or a required independent mechanics proof.
4. **Before the refusal lifts, native resume wire version 2 must:** keep the existing 15 wire keys and add **`random_power_draws`**, exactly two integral values in `[0, 30300)`, in both input and returned carry; include the other saved banks any further admitted resumed consumer needs (this field alone proves no other mechanic); change the Rust capsule type, validators, serializers, both resume entry points, the Python binding and successor comparison together, strictly distinguishing v1 from v2; prove actual native execution consumes the saved actor's raw coordinate, preserves it through repeated suspension and clears it on completion (both seats, Sleep Talk, contradictory fresh draws, wrong-seat and wrong-residue mutants); add no new ordinary chance branch on resume.
5. **Ordinary comparator (F1).** The native ordinary request keeps **exactly six** chance fields. `random_power` is excluded from it, like `effect` and `shed_skin`, and so is every later JAX-only bank (`residual_ties`, `multihit`; W13 and W05 below). Excluded banks are carried in the **Python** external bank: capsule, validation and both output constructions carry the two bound-30300 raw copies, as symbolic `Copy(random_power.s)` when pending and `Constant(0)` otherwise, never an observed residue or a representative constant. Refuse native physical execution of an unsupported random-power consumer; never strip a needed operand. Controls: a strict six-field ordinary-request regression, suspended and closed output tests, and a mutant dropping or changing a saved raw value within the same modulo-101 class; legacy evidence schema distinctions preserved; `_complete_key` callers pass the fifth saved-power argument, with no default restored. F1 lands before W03b is called fully closed or ordinary native coverage is claimed.

### W15 (Magnitude, Present, Tri Attack)
1. **Order and draws:** M11c.R1 stands (Magnitude and Present resolve **before accuracy**; Tri Attack's status is a **separate uniform three-way choice** after the existing secondary chance, `random_power % 3`, G01 3.3). No new state or stream: reuse W03b's executing-seat `random_power`, refined per seat by every reachable interpretation ("W03b", *Planner axis*). The static `MoveTable.random_power` field is accepted.
2. **Public lines are proven as oracle cases, with no new model column:** Magnitude's announced band and both Present failure lines get simulator-oracle cases (miss, Protect, immunity, Substitute, full HP). No new model column or event hook for them; never expose the raw draw.
3. **The Magnitude message comes from `onUseMoveMessage`**, after TryMove and before accuracy. A pre-execution cancellation fabricates no draw.
4. Present's heal suppresses crit and damage, respects Substitute and full-HP failure, and distinguishes a successful from a failed heal for Focus Punch (with M11c.R2-R3).
5. Before proof, the simulator adapter recognises the Magnitude, Present and Tri Attack draws (the Psywave-only adapter is insufficient): exactly one consumption per reached draw, none on a failed secondary or prevented callback. Magnitude bands are half-open: `[15,35)` is Magnitude 6, `[35,65)` is Magnitude 7.

### W13 (Ingrain, Nightmare, Ghost Curse, Memento)
1. **The Ghost Curse cost is damage TAKEN** by the user (untagged self-damage), not damage dealt. Memento's no-HP-line faint stays separate.
2. **Baton:** M09b.R1 and X8 stand. The public Baton copy transfers Ingrain and Curse and **never Nightmare**; no private call-site patch.
3. **Pressure:** Ingrain is self-targeted (it joins `_NEVER_PRESSURED_POOL_MOVES`; regenerate the catalog digest, do not special-case readers to keep it). Curse targets the foe only for a user that is **Ghost by its current public types AT THE DECLARATION**: not its final type, not its species at reconstruction time, not the historic carrier species. This holds for selected and called Curse, type changes and Transform; traced Pressure uses the running ability. Host and device change together, and wave-1 integration owns the remaining dynamic Curse-target consumers (direct-versus-called payment and transformed-slot separation preserved; a static `foe_targeted=False` row never discards a historical Ghost Curse). The Ghost test uses the **static ten-species list** with an exhaustive **dex-backed equality test** against the pinned Gen 3 dex; no runtime simulator-data loading. Reconcile the admitted self-target set against `pressure.NON_FOE_MOVES`.
4. **Residual ordering classes for negative-item evidence:** Ingrain is **pre-item**; Nightmare and Curse residuals are **post-item**; the initial Curse cost is **action-phase**. Replace "unreachable" assumptions with reachable regression cases; the Lum lane 3 case is valid and is executed.
5. **`residual_ties` binding** (allocation and frozen columns: G01 3.3 and M09b.R1): all eight bound-2 axes saved and replayed; only reachable columns branch. Saved banks enter `_complete_key` as **required keyword-only** arguments (`saved_residual_ties`); **W03b's five positional arguments are kept**; no silent zero default for a current suspended root. **No native wire widening:** Rust v1 `CAPSULE_FIELDS` unchanged, the bank excluded from the six-field native ordinary request; extend instead the Python external banks, both ordinary output constructions, symbolic `Copy` / zero carry, validation, saved layouts (a complete W03b predecessor schema added, historical layouts kept), Baton receipts and every constructor mirror. Keep a named refusal wherever a native consumer cannot reproduce a required residual ordering; no silent native-zero substitution.

### W08 (Future Sight, Doom Desire)
1. **Landing evidence: `HP_UNKNOWN`.** The delayed landing's untagged residual damage falls through to discard under the present host policy; it never overwrites the pre-item snapshot. Admission needs a non-optional real-belief exclusion check.
2. **Faint rule (corrected; supersedes the wave-batches verdict's "Forecast after each order-11 callback").** A delayed KO is **QUEUED**. The hit's Update stays where it is. The pre-resolution source ability, stages and suppression **persist to the actual faint-resolution boundary**, through any next expiry callback; **Forecast and boost clearing happen there**. Compose with the existing Perish queued-faint handling. `hp > 0` alone is not proof that an active's ability and stages have reset. Basis: the simulator's field-event loop continues after a duration-expiry end handler without the normal faint resolution, Gen 3's hit loop resolves no queued faint there, and the victory check reads a count decremented only at faint resolution. Required simulator controls: two due impacts where the first KO removes a suppressor; a first KO of the second attack's source (copied Compound Eyes or an accuracy stage); both last members taking lethal delayed hits, and a delayed KO plus lethal Perish; a single delayed KO with a surviving Castform.
3. **A departed or fainted source keeps its ability modifier** (for example Compound Eyes: current active ability, or the restored base identity), **not its stages**. Test switched-out and fainted sources separately; proof needs an actual Trace → switch / faint sequence.
4. **The public countdown belongs to E5**, the v6 batch that owns delayed-state inputs, whose ownership extends to the public carry and wire producers. It reads **3, 2, 1, 0**, keyed to the **target side**, starts on a successful `future_start`, survives switches and Baton, and clears at the expiry event (landing or silent wasted expiry), not merely on reaching the landing turn. A busy-slot failure does not refresh it; a missed landing still clears it; no dedicated fail / miss columns. Correct the v6 fold rather than reuse the legacy divisor-two reader; leak no private stored damage or source.
5. The order-11 tie reads `residual_tie_draws[:, 6]` at integration (G01 3.3, `residual_ties`).

### W12 (Dream Eater, Snore, Fake Out, Smelling Salts, Revenge, Weather Ball)
1. **The simulator id is `smellingsalts`** everywhere; the `smellingsalt` spelling is a defect. Show actual refusal paths with valid-but-uncomputed rows, not static membership alone.
2. **Weather Ball's weather-resolved type is used in every accuracy closure** of both planners (Hustle in sun / rain / hail versus sand / none, weather suppression, a nontrivial accuracy / evasion stage).
3. **`active_move_actions` [B,2] int32:** initialised zero; **increments once per actual `runMove`** (M11b.R2); **resets on every entrant**; **never Baton-transferred**. Every mirror that reconstructs departure state (the Whirlwind receipt included) clears it too. No extra stream.
4. **Revenge reads the LAST executed hit's actual HP loss** (zero on a last Substitute or zero-damage hit), not total damage, not Substitute loss, not Counter's last qualifying record. The separate conservative posterior predicate is kept.
5. **Gen 3 prints the sleep `cant` before a sleep-usable move** runs. Sleep and skipped-turn counters match, with switch refund, flinch / confusion interruption and no double counting. No new raw miss / immune fields.

### W05 (multi-hit)
1. **Hit loop:** M01.R1-R6 and G01 1.1a-1.1b stand, and the reviewer accepts the design and all 15 move rows. A broken Substitute does not stop later hits; a fainted participant or a newly sleeping user does (Sleep Talk excepted); Endure permits later zero-damage hits without positive-damage contact callbacks; target types, statuses and item / ability modifiers are re-read per hit. Once Bright Powder / Lax Incense are admitted, all three Triple Kick rolls are item-aware.
2. **Mental Herb's Update runs between hits:** the infatuation Update runs under the hit's `ran` mask, with the source-validity check, and the separate post-move Update stays. It is not deferred to W09.
3. **Rough Skin publishes the attacker's HP line** (`HP_ACTION`) immediately after its HP write, guarded on the public hook being present, on the single-hit contact path too; Pursuit's separate no-hook route is kept.
4. **Gen 3 pinch berries do NOT fire between hits:** Apicot, Ganlon, Liechi, Petaya, Salac, and Oran / Sitrus, stay at residual 10/4. No new refusal for them.
5. **Triple Kick's later failed roll prints no `-miss`:** the loop breaks silently, then `-hitcount`. No public miss hook; a first-roll miss stays distinct.
6. **The hit count is consumed by derived evidence:** no new raw model column, but derived-evidence agreement and a proof-side count witness are required; use the executed count, never the sampled count.
7. **Focus Band / King's Rock stay refused** in all 15 W05 conditionals until the held-extra batch (W21 / I4: `held_extra_draws`, per-hit survival / flinch, Shell Bell). Twineedle's King's Rock exclusion stays; Shell Bell stays unadmitted until its total-damage consumer exists. W08 reuses `MoveTable.held_extra`.

### Wave procedure (as accepted)
1. **At most three batches per wave; at most one behaviour-changing batch per wave** ("Waves", item 2).
2. **Per-batch static review** before that batch is integrated.
3. **One pin refresh, one heavy pass and one closure per wave.** A temporary refresh confers no by-site acceptance ("Waves", item 4: authoritative pins come only from consecutive integrated commits).
4. **Before integrating each batch:** green focused numerical and public tests, and a **disposable refreshed-pin diagnostic run of that batch's actual planners**, or explicit attribution of each outstanding diagnostic failure to an unavailable predecessor interface. Never disable guards.

---

## Owner exceptions

Decisions made by the owner, not reviewer rulings.

1. **Past-generation items and Berry Juice (17 December 2026).** The 13 past-generation items and Berry Juice are left out of the full Gen 3 run. Each is refused by name and has no id. A pool carrying any of them is refused; it is never mapped to the shared no-effect id, and never mapped to "no item".
2. **Psywave against a Substitute (17 December 2026, item 71): named difference G3-PSYWAVE-INTEGER-SUBSTITUTE.** Already recorded in X23 and checked against the owner's wording: the Substitute's HP stays a whole number; Psywave's non-whole damage truncates; the difference from the simulator, including the one-HP recoil consequence on a later breaking hit (X23's Double-Edge example), is **one** named difference, not a second exception. See X23; not restated here.

---

## DECISION GATES BY WIRE BATCH

Each row names the batch, the ruling that must be recorded **before** that batch is written, and who decides. No owner decision below has been made; none is presented as made. ~~No change of batch order is warranted.~~ *(eighth pass: superseded; the batch order is now the 13-wave plan in "Waves", accepted by the reviewer as G11.)*

| Before | Required ruling | Decision-maker |
|---|---|---|
| **W03** | **Cleared for five moves only** (Eruption, Water Spout, Endeavor, Super Fang, False Swipe) under the six conditions of section "W03 (five moves; Psywave deferred)". *(sixth pass)* **Written and committed** (section "W03 as written"): `formula_moves` follows `ohko` in `MoveTable`; `GEN3_W03_TRANSITION_DELTA` is declared. Its report's section 0.3 (module lists and `'0'` pins for `formula_moves` and `ohko`) is **PENDING REVIEW**; the W03 batch's own review is not among this pass's inputs [NV here]. X10 and P9 are not consumed. *(seventh pass)* X23 was not needed for this scope; the owner has since decided it (W03b). | Reviewer (split ruled; 0.3 and batch review pending). *(seventh pass)* The owner's X23 decision is **made** (item 71) and was not needed for this scope. |
| *(sixth pass)* **W04** (next) | M05.R1-R5, M09b.R2, X12, X13, X15 / W01.R1-R4, X20, X24 (all ruled). Compose W04's declared transition delta with `GEN3_W03_TRANSITION_DELTA`, latest first; append `MoveTable` fields after `formula_moves`. See "WHAT IS NEXT IN THE CHAIN". *(seventh pass)* **Early ruling, W04 AMEND before merge** (M05, "W04 early ruling"): **T0** the four counters' layout and order accepted, name-based mapping mandatory; **T1** the device set-inference refusal on either defender screen is mandatory (actual BattleState fields on production paths), the mixed-run law's unreachable list drops `'unvalidated:screen'` with its identity regenerated, the historical declaration preserved; **T2** refuse-while-up acceptable for W04 merge and training admission, not for certification by the native planners; **T3** named retirements in W04b (next row), W25 and W27; **T4** v6 side-timer facts belong to E1 with the convention text; **proof comparison**: side-condition durations exported by name from the simulator and compared, before proof is awarded. T0, T1 and T2 code: **COMMITTED, NOT YET REVIEWED**. The duration export and comparator: in the worktree, not committed, not reviewed. | Reviewer (ruled; early ruling, not package acceptance). No owner decision. |
| *(seventh pass)* **W04b** (closure batch, **before W05**) | Retire and replace W04's temporary restrictions with their still-outstanding caller restrictions: Safeguard × secondary statuses / confusion; Safeguard × contact and Synchronize (Pursuit included); Mist × secondary drops (all three paths); Mist × Intimidate; Light Screen × Pursuit (`screen_flag(..., physical=False)`). See M05, "W04 early ruling", T3. Not committed when this pass was written; not reviewed. | Reviewer (ruled). No owner decision. |
| *(seventh pass)* **W03b** (Psywave; completes M11a), **after W04 closes** | **Owner gate CLOSED:** X23 decided (item 71; named difference G3-PSYWAVE-INTEGER-SUBSTITUTE; no Substitute storage pending). Owed: (i) **X10**: register the `random_power` stream (`[B,2]`, bound 30300, salt 2828427) and its one saved suspended-turn copy if W15 has not landed; both chance planners and the simulator adapter recognise the conditional callback draw. (ii) **Conditional item refusal:** `focusband` and `kingsrock` refused against the `psywave` move subject until the P9 interactions land. (iii) **Proof obligations:** X23's `SG-psywave` contract (exact, matched-public, expected-difference and negative controls; no lane-wide or field-wide allowlist; pinned exception id and independent witness); the family moves `WAIT_OWNER_DECISION` → `WAIT` → `TODAY`. Also M11a.R1 and R4, the literal X24 delta `_ids('move', 'psywave')`, and no caller admission before W25 supports it (section "W03b: Psywave (completes M11a)"). The relative order of W03b and W04b is not ruled. | Reviewer (W03b ruled YES). The owner has decided X23. |
| **W05** | P12 already accepted. Use the approved hit coordinates. P9 only if held branches are enabled; no unsaved held row. *(fifth pass)* P9 is now ACCEPTED at 15 columns (`held_extra_draws [B,2,15] int32`). If W05 enables held branches it allocates that leaf, at that width. | ~~Reviewer for P9;~~ W05 allocates P12 (and P9 if it enables held branches). |
| **W06**, reused W07 | P1–P4: concurrent lock representation, insertion ordering, Baton copying including charge/recharge treatment, fatigue coordinate, its salt and saved leaf. The current oldest-answerer inference still needs the required simulator comparison. *(fifth pass)* **P1-P4 ACCEPTED** (M03.R8): Baton copies live non-`noCopy` locks with ordering and payload, not Defense Curl; preserve the external recharge answer; P4 = salt 4358898, bound 4, `lock_fatigue_draws [B,2]`, registered before W06. **Still owed:** the self-source Bide encoding and its proofs (X25), the forced simulator comparisons (oldest answerer, X25). ~~P3's Baton treatment for charge / recharge stamps is **OPEN** (not stated by the ruling).~~ *(eighth pass: superseded)* **G3 CLOSED:** Baton Pass copies each live `twoturnmove` / `mustrecharge` payload with its `charge_stamp` / `recharge_stamp`, insertion order preserved, clock copied or consistently rebased, no restamp; `baton.py` adds both stamps and the live recharge payload (binding text: M03.R10). W06 owns the lifecycle; W07 reuses it. *(sixth pass)* **M03 ACCEPTED and frozen** (M03.R9). **New binding rule:** pass M11d's `CrashEvent.applies`, not positive HP loss, into Bide's crash accumulation; preserve the initial-zero dispatch versus interrupted-zero-relay distinction; add both to X25's forced comparisons. | Reviewer (ruled; *(eighth pass)* P3's Baton treatment ruled, M03.R10); W06 allocates P1-P4 and supplies the proofs. |
| **W08** | P9 delayed column 12 if admitting Focus Band. *(fifth pass)* P9 is ACCEPTED at 15 columns. *(seventh pass)* No fractional storage bridge: X23 is decided with whole-number Substitute HP. *(eighth pass)* W08's order-11 tie reads **`residual_ties` column 6** (frozen, M09b.R1). W08 may be written ahead from the authorship base and is rebased onto W13's actual residual table before integration ("Waves", item 4). | Same P9 ruling; no separate delayed storage design. |
| **W09** | Determine whether already admitted histories permit Sketch/Transform plus Leppa. If yes, P6 must land before their use, not await W26. Otherwise preserve the explicit boundary. *(fifth pass)* P6 is ACCEPTED: `pp_ups` is immutable through Sketch, Transform and switch, and `berries.py:155-168` is not a valid substitute. W09 consumes the registered contract where it needs it, or keeps those histories refused. | Captain verifies admission; reviewer ~~approves~~ *(fifth pass)* has approved P6. |
| **W10** | P11 already accepted. Allocate it and resolve the separate `last_move` identity issue in README `:74` ("`last_move` semantics"); do not silently alias P7a's `lastMoveUsed`. | W10 implements the accepted ID; reviewer approves any additional history allocation. |
| *(eighth pass)* **W11** | **Ruled (G11):** `astonish`, `extrasensory`, `needlearm` join host and device `CONDITIONAL_POWER_MOVES` alongside Stomp; test all four against Minimized and ordinary targets (M09a.R2). | Reviewer (ruled). |
| *(eighth pass)* **W13** (pilot, wave 1) | `residual_ties` columns frozen (0 Ingrain, 1 Nightmare, 2 Curse, 3 Uproar, 4 Taunt, 5 Disable, 6 delayed order-11 pair, 7 spare); Nightmare cleared on every sleep cure and new sleep start (M09b.R1). Base: W03b's amended interfaces (G0). | Reviewer (ruled). |
| *(eighth pass)* **W16** | **G7 CLOSED:** M09d ACCEPT WITH NAMED CHANGES (modules-B verdict); R1 and R2 are wire contracts; no closure verdict owed. | Module reviewer (ruled). |
| **W17**, reused W25 | **G1 CLOSED — option (a), completed permutation, W17 owner; W25 mandatory reuse** (Open §4): `BattleState.party_order [B,2,6] int32`, every row a full permutation of `0..5`, position 0 the active; an invalid installation poisons the row to −1 and nothing repairs it. The ruling closes the design choice; W17's wire proofs are still owed. P9 crash column if enabled (W21; Focus Band and King's Rock stay refused with the five W17 moves until then). | Reviewer (ruled); W17 allocates the leaf and supplies the switch proofs. |
| **W21** | P8 sentinel allocation; final P9 width, suspension copy, current-item semantics and caller mapping. *(fifth pass)* **P8 and P9 ACCEPTED** (I4.R5): `quick_claw_draw [B]` sentinel −1; `held_extra_draws [B,2,15] int32`, saved; 70 combined coordinates; False Swipe's relay rule. W21 states the default and reset sites of `held_extra_draws` (X28). | Reviewer (ruled); W21 allocates. |
| *(eighth pass)* **W18** | **G2 CLOSED** (section "W18"). **G8:** `crit_third [B,2,6]` (bound 3, salt 3605551) with the mandatory saved `crit_third_draws [B,2,6] int32`; binding text recorded, **pending the reviewer's wire-chance review**. | Module reviewer (ruled); reviewer (wire-chance review of G8). |
| *(eighth pass)* **W19** | **G2 CLOSED** (section "W19"): residual 10/4; `item_pick [B,2]` (bound 60, salt 4123105) and saved `item_pick_draws [B,2]` registered by W19; `nature [B,2,6] int32` with verified provenance; G01 `:167` amended (pending edit). | Module reviewer (ruled). |
| *(eighth pass)* **W20** | **G2 CLOSED** (section "W20"): after W18, W19 and W24; reuses `item_pick`; no new stream or leaf. | Module reviewer (ruled). |
| *(eighth pass)* **W22** | **G2 CLOSED** (section "W22"): required `transformed` keyword threaded at every defense-modifier caller; host parity or aligned inference refusal. | Module reviewer (ruled). |
| *(eighth pass)* **W23** | **G2 CLOSED** (section "W23"): existing 10/3 ability event. | Module reviewer (ruled). |
| *(eighth pass)* **W27** | **G9:** `bounce_accuracy [B,2]` (bound 100, salt 4582575) with saved `bounce_accuracy_draws [B,2]`, registered in G01 before consumption; binding text M15.R6, **pending the reviewer's wire-chance review**. W27 alone in wave 12. | Module reviewer (ruled); reviewer (wire-chance review of G9). |
| *(fifth pass)* **Facts-loader repair** (its own small batch, before W25) | X26: keep canonical Hidden Power base data plus independently keyed typed aliases in the facts loader (`move_proof.py`). | Reviewer checks the repair. |
| *(fifth pass)* **W25** | *(sixth pass)* **M12 ACCEPTED and frozen; P14 ACCEPTED** (`prev_attacked_move`, `prev_attacker`, both `[B,2,6] int32`, defaults 0 / −1, existing resets, no Baton copy; M12.R8). **New rule M12.R9:** reconcile `party_order_moves`' full-permutation contract with G07's absent-member sentinel (−1 must not reach `take_along_axis`; prove on a short party after switching). **Still required before W25:** X26's facts-loader repair landed; G01 `caller_pick` / `metronome` saved-stream entries amended or equivalent replay shown (M12.R7); the party permutation from W17 (Open §4). | Reviewer (M12 and P14 ruled); W25 allocates P14 and supplies the proofs. |
| **W26** | P5/P6/P7a/P7b; P6 earlier if W09 requires it. Separate the Conversion sample and amend G01's `caller_pick` semantics. *(fifth pass)* **ACCEPTED** with corrections (M13.R8): `mimic_restore` int8 (net −48 bytes), `pp_ups` immutable, Conversion out of `caller_pick` with `conversion_type_draws`, `lastMoveUsed` separate from `lastMove`. Wire proofs still owed. | Reviewer (ruled); W26 allocates. |
| *(fifth pass)* **R4 (items) before merge** | The amended bytes re-reviewed and the new pins approved. *(sixth pass)* **Ruled:** an explicit refusal of the pinch-berry public event at +6 is **not** acceptable for unrestricted FULL admission (interim diagnostic safeguard only): implement the zero-delta callback, semantic payload and FULL projection for all five stat berries with both-owner tests, or exclude them at FULL admission (X27). The amendment-2 implementation is committed and **PROPOSED, NOT YET REVIEWED**; its pins and declared deltas await approval. Pinch compiler / owning, FULL, cap controls and source gates must pass before final acceptance. | Reviewer (ruled; amendment-2 review pending). |
| *(sixth pass)* **B00 before operational admission; lineage 2 before v6 admission** | The four operational consumers call the pool guard (X24 table: evaluation bank, b4 canary `Backend`, s0 transfer, `engine_request_source` constructor); replacement-pool negatives on all four, guard suites and real December preparation green. The lineage-2 adapter selected explicitly, requiring the frozen sorted item order. The B00 amendment-2 placement (`ported.admit_lineage2_vocabulary`, `AUTHORED_COMPONENT_POOL` exception, the `engine_request_source.py` pin) is **PROPOSED, NOT YET REVIEWED**. | Reviewer (ruled; amendment-2 review pending). |
| **R1 before merge** | P13 implementation verification and the additional chance-planner pin approvals. X20 is already binding on every later batch. | Source/pin reviewer; not a new owner decision or a blanket W03 design approval. |

X24's B00/Trace co-landing rule is a branch-operability constraint, not a new permission to admit either mechanism.

**W03 in brief.** W03 is written for five moves under section "W03 (five moves; Psywave deferred)": Psywave excluded and refused; no move draws `random_power`; `focusband` and `kingsrock` refused on the five move subjects, so no P9 layout is consumed. *(seventh pass)* The owner's X23 decision **has been made** (item 71: whole-number Substitute HP, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE); Psywave goes in **W03b**, after W04 closes.

---

## Open design questions

*(closure)* The module closure reviewers have now ruled on three of these. **P11 and P12 are ACCEPTED by the module reviewer**, to be allocated by their wire batches (W10 and W05). *(seventh pass)* **P10 is REJECTED** (X23 decided by the owner: whole-number Substitute HP, **zero added Substitute storage**). Every other row in the table below is still **PROPOSED, NOT APPROVED**: no wire batch appends those leaves or draws those coordinates until a reviewer rules, and `g07_volatile_bits.md` lists them in its section 5 (the two accepted leaves are in its section 5.0). *(fifth pass)* **P1-P9 are now ACCEPTED BY THE MODULE REVIEWER, each allocated by its wire batch** (P1-P4 by W06; P5, P7a and P7b by W26; P6 by W26, or by W09 if W09 needs it; P8 and P9 by W21, or P9 by an earlier batch that enables a held branch), with the corrections in the STATUS column. They are in `g07_volatile_bits.md` 5.0. *(sixth pass)* **P14** (M12's two history leaves) is **ACCEPTED**, allocated by W25 (M12.R8). P13 is unchanged. *(seventh pass)* P10 is REJECTED, with zero added Substitute storage (X23).

1. **Psywave's fractional damage against a Substitute** (M11a.R1). *(seventh pass)* **DECIDED by the owner** (17 December 2026, item 71; X23): keep whole-number Substitute HP, truncate Psywave's Substitute damage with no minimum of one, and register the named difference G3-PSYWAVE-INTEGER-SUBSTITUTE. P10 and the binary64-remainder design are rejected (X23, "Rejected design history"). W03b implements it, after W04 closes. (Background: the Psywave callback is `(random(50,151) · level) / 100`, fix session citing `data/moves.ts:14297-14313`, [NV] here.)
2. **Multi-hit per-hit contact draw layout** (M01.R1). *(closure)* **DECIDED: accepted by the module reviewer** (Design 2). `multihit [B,2,20]`, the saved `multihit_draws [B,2,20]`, the per-hit coordinate table for both streams, totals (+40 for `multihit`, +26 for the 13-column `held_extra` row, 66 combined), order and stop rules: X22. W05 allocates the saved leaf.
3. **Disabled-move identity payload** (M08.R3). *(closure)* **DECIDED: accepted by the module reviewer.** Register `disable_move [B,2,6] int32` before W10: zero is neutral; reset at expiry, departure and faint; not Baton-copied. The fix session showed that the id can outlive every matching slot, through a double Transform (`g06_move_restriction.md:39,76-77`).
4. **Party order** (M11d.R2). **CLOSED — option (a), completed permutation, W17 owner; W25 mandatory reuse.** The authority is the `BattleState.party_order` leaf (`g07_volatile_bits.md` 1.3), written only by `gpu_engine/party_order.py` at each actual installation. `engine_request_order.Order` stays a separate ledger and is only cross-checked in tests. W25's Assist (X16) must read the same leaf through the same accessor, with its presence and validity masks; it may not add a second order. This closes the design question only: W17's wire proofs are still owed.

**Proposals awaiting the reviewer** (*(closure)* except P11 and P12, accepted, and *(seventh pass)* P10, rejected; see the STATUS column).
- "Draw width" is the number of chance coordinates the proposal adds to one turn's draw plan, both sides counted. A state leaf adds 0 draw width. Its storage is given separately, per mon (`[B,2,6]` position, 12 per battle row) or per battle row.
- All widths are counts from the proposals' tables, not measurements.
- "First batch" is the earliest wire batch in wave order that needs the item.

| P | Source (fix session) | Proposal, one line | New leaf / bit / counter / chance coordinate: shape, reset | Draw width per turn | Storage added | First batch | STATUS |
|---|---|---|---|---|---|---|---|
| P1 | M03 fix session (review item 1) | One slot per lock volatile key, so concurrent locks are kept independently | **Reshape** existing `locked_move`, `locked_counter`, `locked_aux` from `[B,2,6]` to `[B,2,6,5]` int32 (slots: lockedmove, rollout, iceball, uproar, bide), default 0. A slot is zeroed when its volatile ends; all slots are zeroed at switch-out and faint. **Copied by Baton Pass** (M03.R6). No bit | 0 | +12 int32 per mon (+144 per row). Compression offered: `locked_aux` needs only 3 slots (−2); `locked_move` could shrink to a lockedmove-only `[B,2,6]` leaf (−4) | W06-M03-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W06** (slots sound; Baton copies live non-`noCopy` locks with ordering and payload, not Defense Curl; M03.R8) |
| P2 | M03 fix session (review item 1) | The oldest present LockMove answerer decides, by insertion stamp | New `locked_stamp` `[B,2,6,5]` int32, 0 = absent, set from the clock at insertion. New `lock_clock` `[B,2,6]` int32 counter, +1 per LockMove volatile added; reset to 0 only at switch-out and faint, not at per-slot removal. Both copied by Baton Pass. No bit | 0 | +6 int32 per mon (+72 per row). Alternative offered: compacted ranks 1..7 instead of a clock | W06-M03-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W06** (insertion stamps sound; oldest-answerer order confirmed statically, simulator comparison still owed) |
| P3 | M03 fix session (review item 1) | Charge and recharge take part in the oldest-answerer choice, instead of `charge_move` winning absolutely | New `charge_stamp`, `recharge_stamp` `[B,2,6]` int32, default 0. Set by `take_stamp` when the existing charge / recharge starts; zeroed with `charge_move` / `recharge_counter` | 0 | +2 int32 per mon (+24 per row) | W06-M03-wire (W07-M04-wire reuses it) | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W06** (preserve the actual external recharge answer; ~~Baton treatment of these two stamps not stated by the ruling~~). *(eighth pass)* **Baton RULED (G3):** each live charge / recharge payload is copied with its stamp, insertion order preserved, no restamp; absent = zero payload and stamp (M03.R10) |
| P4 | M03 fix session (chance) | Fatigue confusion length gets its own draw, because with concurrent locks it can share a turn with an Uproar start | New chance coordinate `lock_fatigue_draw`: one per side, bound 4 (length 2 + draw), saved through suspension "with the residual block". **No salt and no saved-leaf name proposed.** The start draws (Thrash `trueDuration`, Uproar duration) stay on `draws[s][7]` | +2 (1 per side) | a saved copy, INFERRED `[B,2]` (+2 per row) | W06-M03-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W06**, completed by the ruling: salt **4358898**, bound 4, saved leaf **`lock_fatigue_draws [B,2]`** (+2 int32 per row), residual-block suspension rules; registered before W06 (G01 3.3) |
| P5 | M13 fix session (review item 4) | Several temporary Mimic restores per mon | New `mimic_restore` `[B,2,6,4]` int8, default −1 (−1 = no record, otherwise the PP the slot returns to Mimic with, 0..16). **Replaces** existing `mimic_slot` + `mimic_pp`. At switch-out and faint, after `transform.revert`, every slot ≥ 0 reverts to Mimic, then −1. Not Baton-copied | 0 | *(final read: corrected)* **−48 bytes per row** at int8: `[B,2,6,4]` int8 is 48 bytes, replacing 2 × `[B,2,6]` int32 = 96 bytes (G07 1.2 `mimic_slot`, `mimic_pp`). If int32, 192 bytes, **+96** per row | W26-M13-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W26**, standardised on **int8** (explicit casts on writes, dtype tested), **net −48 bytes** (M13.R8) |
| P6 | M13 fix session (review item 3) | Immutable constructor PP Ups per slot, so a Sketched slot's maximum PP is right | New `pp_ups` `[B,2,6,4]` int8, values {0, 3}, written once at team build (`constructor_pp_ups`). Never reset, never Baton-copied. `berries.py` `slot_max_pp` reads it | 0 | +48 bytes per row | W26-M13-wire. W09-I1-wire if an admitted set can hold both Sketch and Leppa (INFERRED, not checked) | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W26** (or W09 if needed): immutable through Sketch, Transform and switch; `berries.py:155-168` is not a substitute |
| P7a | M13 fix session (review item 5) | Showdown's `lastMoveUsed` history, kept apart from `last_move` | New `last_used_move` `[B,2,6]` int32, default 0. New `last_used_type` `[B,2,6]` int8, 0 = '???'. Both are written at use time, caller then callee; both are 0 at switch-out and faint; neither is Baton-copied | 0 | +60 bytes per row | W26-M13-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W26**; `lastMoveUsed` kept separate from W10's `lastMove` |
| P7b | M13 fix session (review item 2) | Conversion / Conversion 2 type pick on its own stream, independent of `caller_pick` | New ChanceInputs `conversion_type` `[B,2]` int32, bound 12252240 = lcm(1..17), salt 4472135, drawn per step. New saved leaf `conversion_type_draws` `[B,2]` int32, overwritten at suspension and read on resume | +2 (1 per side) | +8 bytes per row (saved leaf); +8 per step input | W26-M13-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W26**; Conversion removed from G01's `caller_pick` before W26 (X17) |
| P8 | I4 fix session (review item 3) | Quick Claw "no roll" sentinel −1 | `quick_claw_draw` `[B]` int32, already named in `g01_multi_hit.md` 3.3 as the saved copy of `quick_claw`. **Changed default 0 → −1.** Set to the fresh draw on each step that answers a move request; kept on resumed and replacement-only steps; −1 at battle construction | 0 new (the `quick_claw` `[B]` coordinate, 1 per turn, already exists in G01) | +1 int32 per row | W21-I4-wire | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by W21** |
| P9 | I4 fix session (review items 1, 2) | Final `held_extra` layout with its own confusion-self-hit and crash columns | ChanceInputs `held_extra` `[B,2,15]` int32, salt 4242640 (reserved in G01; *(final read)* G01 `:167,200` distinguishes the ruled 13 columns from these 15, and `held_extra.py:175-181` implements 15 without an approved wire allocation), drawn per step. *(final read: the proposal's "not saved" is REJECTED.)* Whichever width is approved has a **named saved `[B,2,N]` row, restored on resume** (X17, M01.R5, X22, G01 `:72,150,167`). Columns: 0-5 King's Rock hits 1-6 (bound 100); 6-11 Focus Band of the target, hits 1-6 (bound 10; Pursuit interception and Bide's release use hit 1); 12 delayed impact on the landing side; 13 confusion self-hit; 14 kick crash (each bound 10) | +30 for the whole stream (15 per side), of which +4 (2 per side) over the first 13-wide draft; *(final read)* **70 combined** with `multihit` if 15-wide (66 at 13) | *(final read: corrected from "none saved")* the saved row: **+30 int32 per battle row** at 15 wide (+26 at 13 wide, INFERRED by the same arithmetic) | W21-I4-wire. W03, W05, W08 and W17 precede it: each threads its column or refuses Focus Band / King's Rock holders until W21 (INFERRED from M11d.R1's "or refuse") | *(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER at 15 columns, allocated by W21** (or the first earlier batch that enables a held branch; W03 refuses instead): saved leaf **`held_extra_draws [B,2,15] int32`**, 30 int32 per row, 70 combined per-turn M01/I4 coordinates; "not saved" rejected (I4.R5) |
| P10 | M11a fix session (review item 1) | Exact Psywave against a Substitute: keep the integer leaf as ceil(remaining HP) and add a 1/100 deficit | New `substitute_deficit` `[B,2,6]` int32, 0..99, so exact HP = (100 · `substitute_hp` − deficit) / 100. `substitute_hp` **changes meaning** to ceil(R): unchanged for integer histories. 0 at creation; zeroed when the Substitute breaks and wherever `substitute_hp` is cleared; copied with it by Baton Pass. Only a Psywave hit writes a non-zero deficit. Binary64 exact ties at levels that are not multiples of 25: refuse those lanes, or settle them by a host-side binary64 enumeration on the cluster | 0 | +12 int32 per row | W03-M11a-wire | *(seventh pass)* **REJECTED: zero added Substitute storage** (X23, decided by the owner, item 71: whole-number `substitute_hp`, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE). *(closure)* The module reviewer had found it inexact against binary64 at arbitrary levels |
| P11 | M08 fix session (review item 3c) | Disable records the move id, which can outlive every matching slot | New `disable_move` `[B,2,6]` int32, default 0 (canonical id; Hidden Power ids fold to one). Set by `disable_start`, cleared at expiry (`disable_tick`), departure and faint. Not Baton-copied (`noCopy`). The existing `disabled` `[B,2,6,4]` becomes derived (`disable_mask`) | 0 (the Disable duration stays on `draws[s][7]`) | +12 int32 per row | W10-M08-wire | **ACCEPTED by the module reviewer**, to be allocated by W10 *(closure)* |
| P12 | M01 fix session (review items 1, 3) | Independent contact events on hits 2-5 of the six contact multi-hit moves; the draws survive suspension | `multihit` ChanceInputs grows from `[B,2,12]` to `[B,2,20]`: columns 12-15 contact-ability roll of hits 2-5 (bound 60, the `phazing` law), columns 16-19 Effect Spore sleep length of hits 2-5 (bound 4). Hit 1 keeps `phazing[s]` / `effect[s][2]`. New saved leaf `multihit_draws` `[B,2,20]` int32 | +16 (8 per side). The whole `multihit` stream is 40 per turn | +40 int32 per row (saved leaf) | W05-M01-wire | **ACCEPTED by the module reviewer** (Design 2), to be allocated by W05; event contract corrected in X22 *(closure)* |
| P13 | R1 chance-planner fix session | Declare `secondary.target_drops` accuracy/evasion changes in both planners | No new coordinate. A new observation cut on the existing `draws.{foe}.6` accuracy coordinate (`chance_consumers.py:331`, `phase_d_chance.py:383`) | 0 (cells split; no new axis) | none | R1, before merge (the verdict's blocking requirement); binds every later batch (X20) | requirement RULED (R1.R1); implementation and its pins PROPOSED, awaiting review and pin approval |
| P14 *(fifth pass)* | M12 amendment (review item 1) | Mirror Move history survives a delayed impact and turn-start pruning: keep the newest entry from a source other than `last_attacker` | New `prev_attacked_move` `[B,2,6]` int32, default 0; new `prev_attacker` `[B,2,6]` int32, default −1 (otherwise an opposing party index). Set to 0 / −1 at team build, at the owner's switch-out (Baton Pass included) and at faint, wherever `last_attacked_move` is cleared (`callers.clear_record`), and for every mon at each **actual** turn start (`callers.turn_start_trim`), not at a request resume. Not Baton-copied. Persistent state, no chance content, no saved stream | 0 | +96 bytes per row (2 × 12 int32; the report's arithmetic, INFERRED) | W25-M12-wire | *(sixth pass)* **ACCEPTED BY THE REVIEWER for W25 allocation** (M12-accept verdict): both `[B,2,6] int32`, defaults 0 / −1, the existing proposed resets, no Baton copy; retain the forced delayed-impact comparisons (M12.R8) |

Conflicts between proposals, and with existing allocations (details and the full collision check: `g07_volatile_bits.md` section 5):
- **No two proposals want the same bit, the same leaf name or the same salt.** No proposal adds a volatile bit.
- **P5 replaces existing allocations** (`mimic_slot`, `mimic_pp`, G07 1.2). **P1 reshapes existing allocations** (`locked_move`, `locked_counter`, `locked_aux`, G07 1.2, whose text says "at most one is active"). *(seventh pass)* **P10 is rejected**: `substitute_hp` keeps its existing whole-number meaning and no Substitute storage is added (X23). **P11 makes** the existing `disabled` derived (*(closure)* accepted, so W10 makes that change). If approved, each one amends G07 1.2 or `state.py` semantics. None is a free addition.
- **P7b overlaps the meaning** of G01's `caller_pick` row, which still lists Conversion and Conversion 2 as consumers. Approving P7b requires removing them from that row (X17).
- **P1/P2 (Baton copies the locks)** contradict the G07 1.2 "see G2" Baton entries and the old G2 rule. X8 gets no M03 row until the reviewer rules.
- **P4 has no salt.** The only spare salt G01 lists is 4358898, and no proposal claims it (P7b deliberately avoided it). *(fifth pass)* **Resolved:** the reviewer assigned 4358898 to P4 (`lock_fatigue_draws`). G01 now has no listed spare salt; the next new stream must register a fresh salt in G01 3.3. *(eighth pass)* The module reviewer assigned the fresh salt **4582575** to G9's `bounce_accuracy` (W27; M15.R6), found unused in its engine / design search; it is registered in G01 3.3 before consumption, subject to the wire-chance review.
- *(fifth pass)* **P1/P2 Baton contradiction resolved** by the ruling (M03.R6, R8): the locks are copied. G07 1.2's "see G2" Baton entries for the lock rows are superseded when W06 allocates P1. **P7b's `caller_pick` overlap resolved**: Conversion leaves `caller_pick` before W26. **P14** extends G07 1.2's `last_attacked_move` / `last_attacker` pair with no name collision (grep of `state.py`: no match).
- *(final read)* **P9 versus X17 / M01.R5 / X22 / G01:** P9 as proposed said "not saved"; that clause is **rejected** (see the P9 row). The width (13 or 15) is still to be ruled; the saved row is not optional at either width. *(fifth pass)* **Ruled: 15 wide**, `held_extra_draws [B,2,15] int32`.
- **P12 and P9 both serve multi-hit hits**, on different streams (`multihit` for contact abilities, `held_extra` for Focus Band and King's Rock). They do not overlap. Twineedle's hit-2 poison stays on the existing `multihit` column 11.
