# Gen 3 wire rulings: what every WIRE batch must read

Every Gen 3 WIRE batch, which connects a standalone module to `gpu_engine/transition.py`, reads this file before coding. Each section lists one module's wire-time requirements from a reviewer's verdict. They are numbered so that each can be tested. The list ends with the scenarios the batch owes as simulator comparisons (**Proof**). The **Cross-batch** section binds every wire batch.

Markings (see `README.md`):
- **[V]**: this author re-opened the cited simulator lines at the pinned commit and they say what the rule says.
- **[NV]**: cited by the reviewer but not re-opened for this note. The wire batch must re-check it before relying on it.
- **[NF]**: the cited file could not be found. Re-locate it before relying on it.
- Repository citations (`gpu_engine/...`, `tests/...`) give line numbers in the reviewed module versions. They were not re-verified unless marked [V].

Nothing was run to write this note.

**Batch ids.** The id of each wire batch comes from the batch names in the reviewer's text and in the existing design notes. These ids are INFERRED because the plan's batch list could not be opened when this note was written. Sources: `g01_multi_hit.md:158` (W15-M11c), `g11_low_kick_weight.md:55` (W17-M11d), `g09_item_state.md:3` (W24-M10), `g10_callers_copy.md:119` (W27-M15). From the verdict's own text: W14 for M09c, W16 for M09d, W12 for M11b. **The wire batch id for I1 is not confirmed.** Before starting, each batch must confirm its id against the plan's batch list.

**Adding sections.** Each module has one `## <module>` section with the same four parts: *Batch*, *Rules*, *Proof*, *Notes*. A later verdict on the other modules appends sections under "Modules, verdict B2 and later" and adds its own items to Cross-batch. Do not renumber existing rules. Cite a rule as `<module>.R<n>`, for example `M11b.R1`.

---

## Modules, verdict B (eight module batches)

### M09c: power markers (Charge, Mud Sport, Water Sport, Rage)

*Batch:* W14 (INFERRED from the verdict's "W14 must use ...").

*Rules:*
1. **Lost focus clears Charge.** A Focus Punch that loses focus still reaches AfterMove, so Charge (bit 14) is cleared. Gen 3 inherits Gen 4's Focus Punch: `beforeMoveCallback` is removed and the lost-focus check moves to `onTry`, which returns null inside `useMove` (`data/mods/gen4/moves.ts:521-534` [V]). AfterMove runs after `useMove` whatever the result (`sim/battle-actions.ts:365-369` [V]). Charge's AfterMove and MoveAborted handlers remove it for any move id other than `charge` (`data/mods/gen8/moves.ts:59-73` [V]). The comments at `power_markers.py:40-42,184-185` and `tests/test_gpu_engine_gen3_power_markers.py:225` say the opposite and must be corrected. A behaviour test is needed: Charge, then Focus Punch hit during charge, then Charge is gone.
2. **Clear by the move actually executed.** `clear_after_move` receives the move that was actually executed. A Sleep Talk selection that could not execute does not count. `transition.py:1248-1255` [V] assigns `move = called` for every sleep-usable caller, even when `executes` is false. The switch-time Pursuit path also runs AfterMove and must be covered. See Cross-batch X3.
3. **One BasePower rounding.** Charge, Mud Sport and Water Sport join the existing BasePower chain with pinch abilities and Thick Fat (`combat.py:106-121`), which is rounded once. Where that chain exists, do not apply `apply_base_power` separately. (Showdown chains BasePower modifiers and rounds once, `sim/battle.ts:2365-2376` [V] for `modify`. That the chain is rounded once was not re-traced: INFERRED.)
4. **State lifecycle.** Bits 14-17 are cleared on departure and faint. Baton Pass copies them according to `copyVolatileFrom`, which skips only `noCopy` conditions (`sim/pokemon.ts:1267-1284` [V]). Charge and Rage will normally have ended before Baton Pass completes.

*Proof:* Charge into Electric and non-Electric attacks, into immobilization, and into lost focus. Both Sports, on either side and on both sides. Odd BP with Thick Fat and pinch. Switch and Baton Pass. Rage into Substitute, KO, repeated hits, the +6 cap, and the holder's next failed move attempt.

### M09d: Stockpile, Spit Up, Swallow

*Batch:* W16 (INFERRED from the verdict's "W16's Try gate").

*Rules:*
1. **Consume layers only for an executed Spit Up.** The AfterMove layer removal must not be gated by `caller_acts` with the selected `move` alone. A Sleep Talk selection of a zero-PP Spit Up prints `cant ... nopp` and returns before `useMove` (`data/mods/gen3/moves.ts:572-577` [V]), so it must keep its layers. A Spit Up that is actually called reaches AfterMove even after a miss, Protect or immunity (`sim/battle-actions.ts:365-369` [V], `:414-416` [V]), and its layers are removed. See X3.
2. **Try gates run after Snatch.** The Spit Up and Swallow `onTry` gates (`data/mods/gen4/moves.ts:1353-1358` [V] for Swallow) run after M15's Snatch PrepareHit. An original user with three layers can still have Stockpile stolen. A stolen Swallow checks the snatcher's layers, not the original user's. See X1.
3. **State.** `stockpile_layers` `[B,2,6]` (G07 1.2) is zeroed on departure and faint. It is not copied by Baton Pass (`noCopy`, `data/mods/gen3/moves.ts:595` [V]). No random draw.

*Proof:* layers 1 to 3 and a failing fourth Stockpile, with no stat boosts. Spit Up at zero layers and at 100, 200 and 300 BP. Spit Up into miss, Protect and Ghost. Spit Up aborted, called by a successful Sleep Talk, and selected by a failed Sleep Talk. Swallow at odd maximum HP, at full HP, and with layer removal. Switch and Baton Pass. Both snatched moves.

### M10: item transfer (Thief, Covet, Recycle, Trick, Mail)

*Batch:* W24 (includes I7) (`g09_item_state.md:3`).

*Rules:*
1. **`last_item` is `[B,2]` by active position.** On every switch-in that replaces an active Pokémon, a fainted one included, Gen 3 moves `lastItem` from the old active to the new one and clears the old value (`sim/battle-actions.ts:145-150` [V]). The value stays with the position through faint replacement, switching, phazing and Baton Pass. No departure, faint or Baton handler resets it. The corrected `g09_item_state.md` section 2 has the details.
2. **Frozen item vocabulary.** 0 = no item. 1 = the one shared no-effect item, which is a real held item. Mail has its own id. Each of the 60 effect items has its own id. A stolen no-effect item stays **1**, blocks another theft, and can be swapped by Trick. Being stolen does not make it recyclable. (The reviewer cites `v6_run_inputs.md:266-282` for this decision [NF in this repository]. `item_transfer.py:41-44` states the same rule.)
3. **Record consumption at each eat/use site.** Write `last_item` at each real eat or use site, not when an item merely disappears (`lastItem` is written only by `eatItem`/`useItem`, `item_transfer.py:33-35` citing `sim/pokemon.ts:1823,1864` [NV]).
4. **Received items.** A received item's Start effect runs immediately. A received Choice Band locks at AfterMove. Thief and Covet take the item at AfterHit, which in Gen 3 runs before DamagingHit (`sim/battle-actions.ts:1171-1191` [V]; the proposed site after Knock Off is `transition.py:2424-2454`). The existing Choice lock site, `transition.py:2366-2370`, is earlier than that. Lock the original caller where appropriate.
5. **AfterHit conditions.** AfterHit needs a target that took numeric damage (a Substitute hit sets the target to null, `sim/battle-actions.ts:1122-1125` [V]) and an attacker with HP (`:1184` [V]). A target KO'd by the hit still loses its item.

*Proof:* both thieves against a held item and an empty hand, Sticky Hold, Substitute, Protect, and KO. Mail on both sides of Trick, and Mail removal where it is allowed. A `pokeball` round trip as id 1. Received White Herb, Choice Band and berry. Recycle after consumption, after theft or Knock Off, after switching, and after faint replacement, including a second consumption.

### M11b: gated moves (Dream Eater, Snore, Fake Out, Smelling Salts, Revenge, Weather Ball)

*Batch:* W12 (INFERRED from the verdict's "Register `active_move_actions` before W12"). Verdict: **AMEND**.

*Rules:*
1. **Dream Eater bypasses Liquid Ooze.** Gen 3's Liquid Ooze reverses `drain` and `leechseed` heals only when `this.activeMove?.id !== 'dreameater'` (`data/mods/gen4/abilities.ts:274-283` [V]). Today `transition.py:1662-1668` [V] reverses every qualifying drain against Ooze. The wire, or a module-level exemption, must let Dream Eater heal normally against a sleeping Liquid Ooze target. Every other eligible drain keeps the Ooze reversal. A behaviour test must check the HP direction, not just the denominator (the existing test, `tests/test_gpu_engine_gen3_gated_moves.py:278-282`, does not).
2. **Register and maintain `active_move_actions` `[B,2]`.** Register it before this batch (done: `g07_volatile_bits.md` 1.3). Increment it once per `runMove` (`sim/battle-actions.ts:274` [V]), including immobilized turns and switch-time Pursuit. A `useMove` inside a caller does not increment it. Reset it to 0 on every switch-in (`sim/battle-actions.ts:158` [V]). Do not substitute `active_turns`: a Gen 3 singles faint cancels the survivor's queued action without a `runMove` (`sim/battle.ts:2655-2664` [V]).
3. **Snore's sleep check is separate from Sleep Talk dispatch.** Snore's sleep eligibility is separate from the Sleep Talk dispatch mask (`transition.py:1112-1115,1248-1268`), including the skipped-time bookkeeping. Snore must not dispatch Sleep Talk.
4. **King's Rock.** Where applicable, King's Rock stays a separate secondary. Gen 3 King's Rock appends its own 10% flinch secondary for listed moves, among them `snore` (`data/mods/gen3/items.ts:138-150` [V]).

*Proof:* Dream Eater against asleep, awake and Substitute targets, and against Liquid Ooze. Snore with wake, Sleep Talk, Soundproof, flinch, and the switch sleep refund. Fake Out on first and second turns, on immobilized and faint-cancelled turns, and against Inner Focus. Smelling Salts with paralysis, Substitute and KO. Revenge with damage, Substitute, Endure and multi-hit. Weather Ball in all four weather states, with suppression, type immunity and freeze.

### M11c: random power (Magnitude, Present, Tri Attack)

*Batch:* W15 (`g01_multi_hit.md:158`). Verdict: ACCEPT.

*Rules:*
1. **One stream.** Use the G01 `random_power` stream (`[B,2]`, bound 30300, salt 2828427, `g01_multi_hit.md` section 3). Psywave (M11a) shares it (X2). Magnitude and Present draw before accuracy. Tri Attack's status choice depends on its 20% secondary event and is not the same roll as that event.
2. **Present heal into Substitute.** Gen 3 Substitute ignores `infiltrates`, and its `onTryPrimaryHit` prints `-fail` when `getDamage` returns no damage (`data/mods/gen4/moves.ts:1309-1318` [V]). A zero base power gives `undefined` damage (`sim/battle-actions.ts:1674-1679` [V]). W15 must emit that Substitute failure separately. The helper's `failed` means only the full-HP heal failure.
3. **A successful Present heal is not damage.** The heal is floored and capped, has no damage and no crit, and does not fill Counter's damage record. Keep Hit and DamagingHit distinct.
4. **Mirrors.** Extend the chance mirrors and secondary admission without changing other rows.

*Proof:* every Magnitude band, and the Dig interaction. Each Present branch at damaged and full HP, and into Substitute, Protect, Ghost, Wonder Guard and Counter. Tri Attack with all three statuses, immunity, sun, an existing status, Shield Dust, Serene Grace, Substitute and Safeguard.

### M11d: special damage (Low Kick, Fury Cutter, Beat Up, High Jump Kick, Jump Kick)

*Batch:* W17 (`g11_low_kick_weight.md:55`).

*Rules:*
1. **Crash damage goes through the Damage event.** Both kicks deal crash damage with the move as its effect, so Showdown runs the user's Damage event (`sim/battle.ts:2155-2171` [V], `:2229-2238` [V]). Focus Band can save the crashing user at 1/10 (`data/items.ts:2271-2276` [V]: it checks `effect?.effectType === 'Move'`). `special_damage.py:313-320` subtracts HP directly. Route crash damage through the I4 survival gate with its own eligible draw, or refuse that interaction explicitly until I4 is wired.
2. **Species data and party order before W17.** No generated full species table exists yet. Beat Up needs the actual party order. HP and status alone cannot recover it, because Showdown swaps `side.pokemon` positions on switch-in (`sim/battle-actions.ts:145-153` [V]). Use the registered `party_order` leaf, or one authoritative installed-switch permutation (`gpu_engine/engine_request_order.py:147-156`). The decision is in `g07_volatile_bits.md` 1.3 (reuse is **OPEN**). Verify the initial lead order and every installation.
3. **Beat Up uses the per-hit path.** Beat Up goes through M01's per-hit path, not `beat_up_apply_unsubstituted`. Apply Substitute, Endure, Focus Band, King's Rock, Update and last-hit bookkeeping on each hit (`data/mods/gen3/scripts.ts:431-492` [V], per-hit Update at `:472` [V]). With no eligible ally there is no damage and no crit or damage draw (`data/mods/gen4/moves.ts:72-78` [V]: `basePowerCallback` returns null without allies).
4. **Fury Cutter into Substitute and KO.** Against a Substitute, damage is calculated but `onHit` is suppressed, because the target is nulled (`sim/battle-actions.ts:1122-1125` [V], `:1255` [V]). A Pokémon KO'd by the hit still reaches `onHit` (`:1337-1339` [V]).
5. **Crash immunity is the resolved Fighting immunity.** Use the resolved Fighting immunity, including Foresight's `NegateImmunity`, not the plain type-chart product (`sim/pokemon.ts:2259-2276` [V]). Wonder Guard is not that immunity.
6. **State.** G07's `fury_cutter_mult` and `fury_cutter_turns` tick at residual, clear on departure and faint, and are copied by Baton Pass.

*Proof:* Low Kick at threshold boundaries and against a transformed target. Fury Cutter with hit, miss, Protect, Substitute, KO and Baton Pass. Beat Up with zero to six participants, a reordered party, status exclusions, Transform, Light Screen, different rolls per hit, a Substitute break and an early KO. Both kicks into miss, Protect, Ghost with and without Foresight, Wonder Guard, the target-half-HP cap, self-KO, and Focus Band survival.

### M15: Magic Coat and Snatch

*Batch:* W27 (`g10_callers_copy.md:119`).

*Rules:*
1. **Snatch comes before move-specific Try gates.** Order: TryMove (`data/mods/gen3/scripts.ts:212-215` [V]), then the move's own PrepareHit, then Snatch's `onAnyPrepareHit`, then the original move's Try (`:292-304` [V]: `singleEvent('PrepareHit')` then `runEvent('PrepareHit')` then `singleEvent('Try')`). Do not reject the original user's Rest, Stockpile or Swallow before Snatch. Re-run the stolen move's gates for the snatcher. See X1.
2. **Reflectable spread moves are not single-target.** Growl, Leer, String Shot, Sweet Scent and Tail Whip are reflectable `allAdjacentFoes` moves. In singles they reach TryHit once per target (`data/mods/gen3/scripts.ts:232-254` [V]). Dispatch must not filter on target `normal` only. Correct the claim at `reflect_steal.py:39-41,181-184` and `tests/test_gpu_engine_gen3_reflect_steal.py:209-211`.
3. **Snatch dispatches with fresh targets.** The stolen move runs as `useMove(move.id, snatchUser)` (`data/mods/gen4/moves.ts:1254` [V]), which picks a fresh target (`data/mods/gen3/scripts.ts:144-163` [V]; `sim/battle.ts:2534-2542` [V]). Aromatherapy, Heal Bell, Light Screen, Mist, Reflect and Safeguard affect the snatcher's side or team. Psych Up targets the opponent.
4. **Lifecycle and order.**
   - Both moves are priority +4 setters. Each is used once and clears after one turn.
   - Magic Coat runs after the original move passes accuracy, before natural-immunity rejection and Soundproof, and before Substitute. Its TryHit is in `:390-401` [V], after accuracy at `:386` [V].
   - The bounced copy has its own accuracy check and carries `hasBounced` (`data/mods/gen4/moves.ts:814-824` [V]).
   - Only Snatch takes the extra Pressure deduction, from the holder's Snatch slot, when it steals from a Pressure holder (`data/mods/gen4/moves.ts:1247-1252` [V]; `data/mods/gen4/abilities.ts:377-380` [V]).
   - Neither redirect is a fresh `runMove`, so neither increments `active_move_actions` (M11b.R2).
5. **State.** Bits 23 and 24 survive suspended mid-turn requests until the actual residual. They are cleared on departure and faint.

*Proof:* Snatch against Swords Dance, Pressure, capped Stockpile, zero-layer Swallow, Rest, side and team moves, and Psych Up. Magic Coat with Toxic on hit and on miss, and a bounced miss. Thunder Wave into Ground. A sound move into Soundproof. Substitute. `allAdjacentFoes` moves. Tickle (bounced). Taunt, Disable and Spikes (not bounced). An already-bounced move, and Magic Coat expiring unused. Compare the actual caller history, PP and event order.

### I1: status and PP berries (Cheri, Chesto, Pecha, Rawst, Aspear, Persim, Leppa)

*Batch:* I1 wire. **The W-id is not confirmed.**

*Rules:*
1. **New berries use the ordinary Update after recoil.** Gen 3's ordinary post-hit Update comes after recoil (`data/mods/gen3/scripts.ts:482-492` [V]: `applyRecoilDamage` at `:483`, Update at `:492`). Do not place the new berries at the existing `_lum_update` sites (`transition.py:2474-2475`), which run before recoil (`:2486-2487`). A recoil KO cannot consume a newly triggered Update-only berry. Lum's immediate AfterSetStatus path stays separate.
2. **Two more Update points.** Add the per-hit Update (`data/mods/gen3/scripts.ts:472` [V]). Add the post-residual Update when no replacement request intervenes: residual at `sim/battle.ts:2868-2875` [V], then `makeRequest('switch')` returns before the Gen <5 `eachEvent('Update')` at `:2981-2990` [V]. Today Yawn's sleep (`transition.py:3059-3087`) has no later `_lum_update` before the request. Chesto must cure that sleep on the same turn. See X1.
3. **Leppa needs valid PP metadata.** Tables with Leppa enabled must have valid PP metadata for every populated move. `berries.py:103-114` silently gives zero maximum PP to missing non-empty rows. Reject missing or misordered rows. Add a frozen-vocabulary test that covers id 1 and Mail (neither has a berry action).
4. **State.** No new berry leaf. I1 clears M09b's Nightmare bit 18 on a sleep cure and uses M10's positional `last_item` (M10.R1, R3). Reset sleep bookkeeping on cure. No new draws.

*Proof:* each status berry with the right and the wrong condition. Pecha with the toxic counter. Rest then Chesto. Yawn then Chesto. Nightmare. Persim alongside a major status. Recoil KO. Contact status from a multi-hit move. Leppa with several empty slots, Pressure depletion, Transform and Recycle. Holders of the shared no-effect item and of Mail stay unchanged.

*Note on I1 citations:* the berry handler lines the verdict cites in its acceptance paragraph (`data/items.ts:300-309,...`, `sim/pokemon.ts:382-394,...`) are [NV]. None of them is a wire-time rule.

---

## Cross-batch (binding for every wire batch)

**X1. Hook order in the central step.**
1. Per move execution: **TryMove**, then **the move's own PrepareHit**, then **Snatch PrepareHit** (M15), then **the original move's Try gates** (M09d Spit Up and Swallow, Rest, and the other move-specific `onTry` gates the authors propose inserting near `transition.py:1274-1297`). (`data/mods/gen3/scripts.ts:212-215`, `:292-304` [V].) M15 must come before M09d and every other Try gate.
2. Then Invulnerability (`:322-327` [V]), immunity (`:333-340` [V]), accuracy (`:342-388` [V]), and TryHit, where Magic Coat runs (`:390-401` [V]).
3. **Update points** in Gen 3:
   - (a) **per hit** inside the multi-hit loop (`:472` [V]);
   - (b) **after recoil** for the whole move (`:482-492` [V]);
   - (c) **after residual**, only when no switch request intervenes (`sim/battle.ts:2868-2875`, `:2981-2990` [V]).

   M01 must expose per-hit Rage, berry Update, and last-hit Revenge/Counter inputs.

**X2. Shared random streams.**
- M11a Psywave and M11c's random-power moves use **one** G01 `random_power` stream, not separate samplers.
- M11d Beat Up uses M01's multi-hit columns.
- I4 must cover per-hit held effects (Focus Band, King's Rock) and kick crash survival (M11d.R1).
- M09a's Foresight must feed both Present's Ghost immunity and the kick crash immunity (M11d.R5).

**X3. Identity rule.** Every AfterMove consumer (M09c Charge clear, M09d Spit Up layer removal, and later Choice lock) uses **the move actually executed, not a failed Sleep Talk selection**. `transition.py:1248-1255` [V] sets `move = called` even when the Sleep Talk does not execute. A zero-PP selection never reaches `useMove` (`data/mods/gen3/moves.ts:572-577` [V]). AfterMove follows `useMove` for any executed move (`sim/battle-actions.ts:365-369` [V]). M11b Snore must not dispatch Sleep Talk.

**X4. Helper-name clash.** `gpu_engine/random_power.py:154` and `gpu_engine/special_damage.py:323` both define `resolve_power` [V]. Call each one qualified by module (`random_power.resolve_power`, `special_damage.resolve_power`). Never use `from ... import resolve_power`. Pass each call the power resolved by the previous one.

**X5. State decisions.**
- No bit collision (M09c 14-17; M09b Nightmare 18, which I1 clears; M15 23-24).
- `active_move_actions` and `party_order` are registered in `g07_volatile_bits.md` 1.3 (reuse of the request-order permutation is OPEN).
- `last_item` is `[B,2]` with the frozen vocabulary (`g09_item_state.md`).
- M04 supplies Magnitude/Dig. M05 supplies screens and Safeguard.

**X6. One-hit-KO with Lock-On against a semi-invulnerable target** (first reviewer, early finding on `gpu_engine/ohko.py`).
- In Gen 3 `tryMoveHit`, Lock-On's `onSourceInvulnerability` returns 0. This passes the `hitResult === false` check (`data/mods/gen3/scripts.ts:322-327` [V]).
- The OHKO block sets accuracy 30 and applies the level-fail **only if the target is not semi-invulnerable** (`:368-377` [V]).
- Then the Accuracy event runs, and Lock-On returns true (`:381-386` [V]).
- So a **lower-level** attacker locked onto a Fly/Dig/Dive/Bounce target skips the level check and hits.
- `ohko.accuracy(table, move, user_level, target_level, roll, *, ordinary_hit, sure_hit=False)` (`gpu_engine/ohko.py:72` [V]) has no semi-invulnerable input, so it always applies the level fail. It cannot represent this case.
- **Required:** an optional keyword `semi_invulnerable` (default False, so existing behaviour is unchanged) that skips the level check and the 30 + level-difference accuracy when true. Thread it in when the Lock-On (M09a) and semi-invulnerable (M04/W07) batches are wired.
- **Proof:** a lower-level OHKO user under Lock-On against Fly and Dig targets. The same without Lock-On (miss through Invulnerability). The same against a non-semi-invulnerable target (level fail).

---

## Modules, verdict B2 and later

(Reserved. The second reviewer's verdict on the other nine modules is appended here, one section per module in the format above, and its cross-batch items are added to the Cross-batch section as X7 onward.)
