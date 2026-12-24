# G1: multi-hit moves, random-power moves, and the chance-stream registry

Design note for M01 (multi-hit), M11c (Magnitude, Present, Tri Attack), Psywave (M11a) and Beat Up (M11d). **Section 3 is the binding registry of new chance streams for every later batch.** It covers callers (G10), Quick Claw (G13), crit (G14), delayed attacks (G5) and new residual tie pairs. A batch that needs randomness not listed there amends this note first.

Markings follow `README.md`: **READ** means I opened the cited lines, **INFERRED** means deduced from them. Showdown paths are in the pinned export. `gpu_engine/` paths are in this repository.

---

## 1. Simulator behaviour

### 1.1 The Gen 3 hit loop
Gen 3 overrides `tryMoveHit` (READ `data/mods/gen3/scripts.ts:287-500`). The generic `hitStepMoveHitLoop` in `sim/battle-actions.ts:920-1042` is **not** the Gen 3 path. Order inside Gen 3 `tryMoveHit`:

1. PrepareHit, Try, then Invulnerability (`:292-327`).
2. Natural immunity is recorded (`:333-340`). The accuracy roll happens once, before any hit (`:342-389`).
3. TryHit (`:391`), then immunity (`:398-401`).
4. Hit count (`:415-425`):
   - `multihit: [2,5]` gives `sample([2,2,2,3,3,3,4,5])`, which is P(2)=P(3)=3/8 and P(4)=P(5)=1/8 (`:419-420`).
   - Any other array gives `random(lo, hi+1)` (`:422`).
   - A number is a fixed count.
5. The loop runs `i < hits && target.hp && pokemon.hp` (`:431`):
   - It breaks if the user is asleep and the move is not sleep-usable (`:432`).
   - It sets `move.hit = i+1` (`:433`).
   - With `multiaccuracy`, hits 2 and later re-roll accuracy and break on a miss (`:436-463`).
   - Each hit calls `moveHit` (`:465`). That runs `getDamage` per hit: a fresh crit roll (READ `sim/battle-actions.ts:1682-1701`) and a fresh damage roll (`randomizer`, READ `sim/battle.ts:2424-2427`). Secondaries also run per hit (READ `sim/battle-actions.ts:1159-1160`, `:1396-1411`), and in Gen 3 so does DamagingHit (READ `:1189-1191`).
   - It breaks if `moveHit` returns false (`:466`).
   - After each hit it records that hit's damage (`:470`), adds it to `totalDamage` (`:471`) and runs `eachEvent('Update')` (`:472`, READ).
6. `-hitcount` gives the actual count (`:476`). Recoil uses the total (`:482-484`). `gotAttacked` records only the **last** hit's damage (`:470`, `:486`).
7. AfterMoveSecondary runs once, after the loop (`:494-497`).

Consequences (READ from the loop unless marked):
- A target that faints mid-loop stops the loop; so does a user at 0 HP (Rough Skin) and a user put to sleep (Effect Spore) unless Sleep Talk called the move (`:429-432`).
- A Substitute that breaks mid-loop does not stop it. A Substitute hit returns `HIT_SUBSTITUTE` from the gen4 Substitute's `onTryPrimaryHit` (READ `data/mods/gen4/moves.ts:1309-1340`, which calls `getDamage` itself, so the crit and damage rolls are drawn), `spreadMoveHit` turns it into `true` with a `null` target (READ `sim/battle-actions.ts:1122-1126`), and `moveHit` returns `undefined`, not false (READ `:1435-1436`).
- Crit and damage are drawn per hit.

### 1.1a Draws of one hit, in order (amended by the M01 review and the Design 2 ruling)
READ `data/mods/gen3/scripts.ts:431-472`, `sim/battle-actions.ts:1084-1195`, `:1396-1412`, `sim/battle.ts:791-794`, `data/abilities.ts:4229-4234`, `data/mods/gen3/abilities.ts`, `data/mods/gen3/conditions.ts:12`, `data/mods/gen4/abilities.ts:54-65`, `data/mods/gen3/items.ts:138-151`.

**Per-hit ORDER** (the reviewer's list, binding on W05):
1. **Later accuracy**: Triple Kick hits 2 and 3 only, one `random(100)` for the re-rolled accuracy (`:461`). It is **not** drawn when the Accuracy event returns true (Lock-On / Mind Reader against this target, READ `data/moves.ts:10424-10426`).
2. **Crit / damage**: `getDamage`'s crit roll, then its damage roll (also when a Substitute takes the hit, see above).
3. **Real-target Damage and Focus Band**: Focus Band's `random(10)` on the real target (I4, `held_extra`; not on a Substitute hit).
4. **Move effects and self drops** (READ `sim/battle-actions.ts:1147`, `:1157`).
5. **Surviving secondaries** (READ `:1160`, `:1396-1411`): `ModifySecondaries` runs on the target **first** (`:1400-1401`), then one `random(100)` per secondary that survives it, in array order.
   - Shield Dust keeps only self secondaries (READ `data/abilities.ts:4229-4234`): a **direct hit on a Shield Dust holder draws no Twineedle roll**.
   - A Substitute hit leaves the target `null`, not `false` (READ `:1122-1126`), and `secondaries` skips only `false` (READ `:1399`). `runEvent` with a null target runs on the battle (READ `sim/battle.ts:791-794`), so the holder's Shield Dust does not take part: **the roll is drawn, but no poison lands**.
   - Module rule (`multihit.secondary_event`, with the current target's Shield Dust as a required input): `drawn = ran & twineedle & (substitute_hit | ~shield_dust)`, `reaches_target = drawn & ~substitute_hit`.
   - **Twineedle gets no King's Rock flinch in Gen 3.** The Gen 3 King's Rock list (READ `data/mods/gen3/items.ts:142`) does not include Twineedle. It does include every other M01 member (Triple Kick among them), plus Beat Up, Double Kick and Bonemerang. Their King's Rock roll follows the same draw-versus-application rule at wire time (Shield Dust removes it on a direct hit).
6. **AfterHit** (READ `:1184-1188`).
7. **DamagingHit / contact** (READ `:1189-1191`), only when the hit's damage is a number on a non-null target (READ `:1171-1180`). **Contact requires positive real damage**, not merely a move that ran, so it never runs on a Substitute hit. The target has one ability; each checks `damage && move.flags['contact']`:
   - Static (`:224`), Poison Point (`:175`), Flame Body (`:55`), Cute Charm (`:20`): `randomChance(1, 3)`;
   - Effect Spore (`:46`): `randomChance(1, 10)`, then `sample(['slp','par','psn'])` (`:48`), then for slp the slp `onStart`'s `random(2, 6)` (`data/mods/gen3/conditions.ts:12`);
   - **Rough Skin (`:202`) and Color Change (`data/mods/gen4/abilities.ts:54-65`) have no contact draw.**
8. **Update** (`:472`): berries and the other Update handlers.

**STOP rules**:
- Check KO (target and user HP), sleep eligibility and the previous hit's failure **before** the next hit's accuracy draw (`:431-432` come before `:436-462`).
- Stop on `moveHit === false` (`:465-466`). A Substitute result is **`undefined`, not `false`** (READ `sim/battle-actions.ts:1430-1436`), so a Substitute hit does not stop the loop.
- A cured sleep need not stop the next hit: the guard reads the current sleep state.

**Outcome-law equivalence**: the 60-way contact draw is **OUTCOME-law equivalent** to the simulator. It is not the same number of simulator random calls. `<20` gives the 1/3 abilities. `<6`, then `roll//2`, gives Effect Spore's three equal 1/30 choices. The bound-4 sleep length is consumed only on an actual sleep Start. **The comparator must expand Effect Spore to its ordered calls**: the chance, the conditional sample, then the conditional duration.

The six contact members (Arm Thrust, Comet Punch, Double Slap, Fury Attack, Fury Swipes, Triple Kick) and **Double Kick** (contact, READ `data/moves.ts:3944-3945`) therefore need one contact event per hit. Double Kick keeps its existing count and damage coordinates (`damage_moves.hits`, hit 2 on `effect[s][0/1]`) and uses the same hit-1 / hit-2 contact selectors (`multihit.PER_HIT_CONTACT_ROWS`). Bonemerang (READ `data/moves.ts:1670`) and Beat Up (READ `data/moves.ts:1164`) are not contact, so they need no contact draw.

### 1.1b Per-hit loop contract (the reviewer's ruling; binding on W05)
- Run **Update after each hit**, not just a repeated damage calculation.
- Resolve each hit's secondaries, DamagingHit / contact abilities, Color Change, berries and survival (Substitute, Endure, Focus Band) **before** the next hit's loop guard reads HP and status.
- Record the last qualifying hit for Counter / Mirror Coat, and sum the actual damage separately for Shell Bell.
- Do not double-run the old post-move hooks: rows handled per hit are excluded from the step's single post-move `secondaries.apply` and `secondaries.apply_contact` calls.
- Twineedle draws an independent 20% roll per hit when its psn survives ModifySecondaries: no roll on a direct hit against Shield Dust; a roll but no poison on a Substitute hit (`sim/battle-actions.ts:1122-1126`, `:1396-1408`; see 1.1a).
- Preserve the existing Bonemerang / Double Kick count and damage path. Route Double Kick's two hits through the per-hit contact selectors, not the step's single contact callback.
- **Suspension (wire contract):** both per-hit streams, `multihit` and I4's `held_extra`, are restored through a suspended turn. Save `multihit` in leaf `multihit_draws` (section 3.3; pattern `transition.py:715-727`, `:3210-3211`), and save the held row the same way.
- **Planners (wire contract):** `gpu_engine/chance_consumers.py:211-215` and `gpu_engine/phase_d_chance.py:263-267` currently refuse multi-hit contact moves. They must be **amended**, not have that refusal simply deleted: declare the independent later hits, the conditional sleep, the held rolls and their stop predicates.

### 1.2 Members

| Move | Simulator source (Gen 3 view) | Hits | Per-move rule |
|---|---|---|---|
| Arm Thrust | `data/moves.ts:542`, `multihit: [2,5]` at `:551` (READ) | 2-5 | none |
| Barrage | `data/mods/gen7/moves.ts:23` (isNonstandard only, INFERRED from the gen7 pattern); base `multihit: [2,5]` at `data/moves.ts:1069` (READ grep; entry identity INFERRED by line proximity) | 2-5 | none |
| Bone Rush | `data/mods/gen4/moves.ts:156-159` accuracy 80 (READ); base `multihit` `data/moves.ts:1686` (READ grep; identity INFERRED) | 2-5 | none |
| Bullet Seed | `data/mods/gen4/moves.ts:164-167` BP 10 (READ); base `data/moves.ts:2016` (READ grep; identity INFERRED) | 2-5 | none |
| Comet Punch | `data/mods/gen7/moves.ts:101` (INFERRED isNonstandard only); base `data/moves.ts:2678` (READ grep; identity INFERRED) | 2-5 | none |
| Double Slap | `data/mods/gen7/moves.ts:166` (INFERRED); base `data/moves.ts:3986` (READ grep; identity INFERRED) | 2-5 | none |
| Fury Attack | `data/moves.ts:6297`, `multihit` `:6306` (READ) | 2-5 | none |
| Fury Swipes | `data/moves.ts:6344`, `multihit` `:6353` (READ) | 2-5 | none |
| Icicle Spear | `data/mods/gen4/moves.ts:683-686` BP 10 (READ); base `data/moves.ts:9468` (READ grep; identity INFERRED) | 2-5 | none |
| Pin Missile | `data/mods/gen5/moves.ts:613-617` accuracy 85, BP 14 (READ); base `data/moves.ts:13386` (READ grep; identity INFERRED) | 2-5 | none |
| Rock Blast | `data/mods/gen4/moves.ts:1170-1173` accuracy 80 (READ); base `data/moves.ts:15202` (READ grep; identity INFERRED) | 2-5 | none |
| Spike Cannon | `data/mods/gen7/moves.ts:909` (INFERRED); base `data/moves.ts:17501` (READ grep; identity INFERRED) | 2-5 | none |
| Twineedle | `data/moves.ts:20142-20161` (READ); gen7 `:1056-1059` isNonstandard only (READ) | fixed 2 | `secondary: {chance: 20, status: 'psn'}` (`:20153-20156`), rolled per hit (INFERRED from 1.1) |
| Triple Kick | `data/moves.ts:20044-20063` (READ) | fixed 3 | BP = 10 × `move.hit` (`:20048-20050`); `multiaccuracy` (`:20057`): hits 2 and 3 re-roll accuracy and stop on a miss (`gen3/scripts.ts:436-463`). The re-roll reads the target's evasion through ModifyBoost (Foresight zeroes a positive stage, `data/moves.ts:6120-6124`), ModifyAccuracy on the target including Bright Powder ×0.9 (`data/mods/gen4/items.ts:24-31`) and Lax Incense ×0.95 (`data/mods/gen3/items.ts:164-170`), and the Accuracy event (Lock-On returns true, no roll). The module takes the item-aware law (`held_extra.accuracy_hit`), the Foresight bit and the Lock-On result as inputs |
| Magnitude (M11c) | `data/moves.ts:10897-10940`; gen7 `:563-566` isNonstandard only (READ) | 1 | `random(100)`: <5 BP 10, <15 30, <35 50, <65 70, <85 90, <95 110, else 150 (`:10907-10930`). Hits Dig users ×2 (G3) |
| Present (M11c) | `data/moves.ts:13924-13949` (READ) | 1 | `random(10)`: <2 heals the target 1/4 (`heal: [1,4]`, `infiltrates`); <6 BP 40; <9 BP 80; else BP 120 (`:13933-13945`) |
| Tri Attack (M11c) | `data/moves.ts:19852-19871` (READ) | 1 | 20% secondary; `sample(['brn','par','frz'])` then `trySetStatus` (`:19861-19866`) |
| Psywave (M11a) | `data/moves.ts:14297-14313`; Gen 5 accuracy 80, `data/mods/gen5/moves.ts:651-654` (READ) | 1 | damage = `random(50,151) × level / 100` (`:14301-14303`); rounding: open question 3. *(fifth pass)* **Deferred** to a later Psywave batch (`WIRE-RULINGS.md` "W03 (five moves; Psywave deferred)"). W03 neither admits nor dispatches it, and X23 (owner decision) binds that later batch |
| Beat Up (M11d) | `data/mods/gen3/moves.ts:31-56` (READ) | one per party member that is not fainted and has no status (`:37-38`) | type `???`, Special. Each hit uses that ally's base Atk as SpA and the target's base Def as SpD (`:42-54`) |

Already implemented and kept as is: Double Kick (R3 adds `hits 2`), Bonemerang (`damage_moves.py:43`, GEN3-PLAN section 1 row 54). They use the existing second-hit columns (section 3.1).

### 1.3 Public observation
`-hitcount` is public (READ `data/mods/gen3/scripts.ts:476`). The model needs no new input (GEN3-PLAN section 5, G1).

---

## 2. New engine state

**No persistent `BattleState` leaf for M01 or M11c.** The hit count, per-hit damage and per-hit crit are all decided inside one move execution (INFERRED from 1.1). Beat Up's ally list comes from party `status` and `hp` at use time (READ `data/mods/gen3/moves.ts:37`). Those already exist (`gpu_engine/state.py:42,44`).

`damage_moves.py`'s `hits` column (R3 owns that file in wave 1) gets a new meaning in W05:
- `hits = 2` or `3`: a fixed count;
- `hits = -1`: the [2,5] distribution;
- Beat Up: the party count.

W05 owns that change. The existing Bonemerang row (`hits 2`) keeps its meaning.

---

## 3. Chance-stream registry (binding for all groups)

### 3.1 What exists today (READ `gpu_engine/transition.py:433-498`)
- `draws` [B,2,12], bounds `2,100,100,100,16,16,100,4,8,2,2,2`. Per-actor column use (READ from call sites):
  - [0] speed-tie coin (`:1051`);
  - [1] thaw (`:1141`);
  - [2] paralysis (`:1142`);
  - [3] confusion (`:1142`);
  - [4] crit, [0,16) (`:1398-1401`);
  - [5] damage roll, 85 + d (`:1202`, `:1417`);
  - [6] accuracy, [0,100) (`:1477`);
  - [7] "duration" [0,4), the attacker's column: sleep 2+d, confusion 2+d, Wrap 3+d, Encore (`:2088`, `:2219`, `:2340`, `:2353`);
  - [8] Protect stall (`:1318`, `:1762`);
  - [9]: no use found (grep for `chance[:,9]` found nothing);
  - [10] entry coin (`:896`);
  - [11] switch coin (`:888`).
- `phazing` [B,2] bound 60, `secondary` [B,2] bound 100, `sleep_talk` [B,2] bound 60, `entry_ties`, `initial_tie`.
- `effect` [B,2,5] (salt 1732050):
  - [0] second-hit crit;
  - [1] second-hit damage;
  - [2] Yawn and Effect Spore sleep length;
  - [3] residual pair ties;
  - [4] infatuation (salt 2236067).
- `shed_skin` [B,2] (salt 2449489).
- Saved copies for suspended turns: `residual_draws`, `effect_draws` and `shed_skin_draws` live in `BattleState` (READ `gpu_engine/state.py:78-81,94,110`).
- Salts in use: 271828, 1618033, 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489 (READ `transition.py:457-465,493-497`; mirrored in `gpu_engine/fidelity.py:42-49,136-162` and `gpu_engine/v2e_regress.py:227-228`).

### 3.2 Rules for a new stream
1. **Append only.** Add a new `ChanceInputs` field with default `None`, exactly as `effect` and `shed_skin` were added (READ `transition.py:451-452`). `None` means "the value `sample_chance_inputs` draws", so existing explicit callers keep their trajectories (READ `:441-443`).
2. Use **its own `fold_in` salt** on the same split key (`keys = split(state.keys, 2)[:, 1]`, READ `:487`). Never advance the key. Never change an existing field's bound.
3. **Bounds are static and unbiased.** A selection among n options uses a bound divisible by every possible n. This is the Sleep Talk pattern (READ `gpu_engine/sleep_talk.py:31-38`).
4. A stream consumed in the **residual or after a suspension** must be saved in a `BattleState` leaf, the way `shed_skin_draws` is (READ `state.py:110`, `transition.py:724`). The column below says so where it applies.
5. Update the mirrors together: `transition.sample_chance_inputs`, `gpu_engine/fidelity.py` (sampler mirror, READ `:42-49,136-162`), `gpu_engine/v2e_regress.py` (salt list, READ `:227-228`). The CUDA kernel does not draw appended streams yet (READ `transition.py:460-461`). Each new stream widens that known gap. The wire batch must say so in its RESULT. *(W03b amendment: registered gap)* The appended streams the hand-written CUDA chance kernel (`v2e_cuda.chance`) does not draw are `effect` (salt 1732050/2236067; `v2e_cuda_check p2` and `v2e_diff chance` report it as differing), `shed_skin` (salt 2449489) and **`random_power`** (W03b: salt 2828427, bound 30300, `[B,2]`; Psywave's `50 + v % 101`; its saved copy `random_power_draws` is not carried either). *(eighth pass)* Each later appended stream joins this list when its wire batch lands, unless that batch implements it in the kernel: `item_pick` (W19), `crit_third` (W18), `bounce_accuracy` (W27), with their saved copies. *(ninth pass)* `multihit` (W05) likewise may remain a registered independent CUDA gap (W05 verdict, 17 December 2026, section 3 item 6). The mismatch stays visible: no CUDA chance path may claim complete parity with `transition.sample_chance_inputs` while a Psywave is reachable, and any such path refuses until the kernel draws `random_power`. Not a blocker to JAX wiring (W03b verdict, TOP 8).
6. Exact-chance planners (`chance_consumers.py`, `phase_d_chance.py`, `conditional_law.py`) are sha256-pinned and list the modules they cover (READ GEN3-PLAN section 0 items 3-4). A new stream is a new chance coordinate for them. The wire batch extends them, or the planners must refuse states that reach the new coordinate.

### 3.3 Allocation

| Field (appended to `ChanceInputs`) | Shape | Bounds | Salt | Consumers | Saved leaf |
|---|---|---|---|---|---|
| `multihit` | [B,2,20] | col0: 8; cols1-8: 16; cols9-11: 100; cols12-15: 60; cols16-19: 4 | **2645751** | col0: index into `[2,2,2,3,3,3,4,5]` (M01); cols1-8: crit and damage for hits 3, 4, 5, 6, as (crit, dmg) pairs (M01; Beat Up up to 6); col9 and col10: Triple Kick accuracy for hits 2 and 3; col11: Twineedle hit-2 secondary; cols12-15: the contact-ability roll of hits 2, 3, 4, 5 (the `phazing[s]` law: <20 for Static / Poison Point / Flame Body / Cute Charm; <6 for Effect Spore, status `[slp,par,psn][roll//2]`); cols16-19: the Effect Spore sleep length of hits 2, 3, 4, 5 (2 + roll, the `effect[s][2]` law). *(ninth pass)* **Allocation ACCEPTED** (W05 verdict, 17 December 2026, section 2), owner **W05**: zero-based **ChanceInputs 10** `multihit`, after W13's `residual_ties` (not immediately after `random_power` in the integrated tree); **BattleState 83** `multihit_draws`, after W13's `residual_tie_draws` (W08's fields follow it; W12's `active_move_actions` follows W08's). `[B,2,20] int32`, salt 2645751, 20 columns with bounds `8 \| 16×8 \| 100×3 \| 60×4 \| 4×4`; no collision found. **Columns 7-8 stay reserved (dormant) for Beat Up's sixth hit.** The finite law registers `multihit.{seat}.{column}` (40 raw coordinates) after the preceding wave's fields, with col 0's exact masses 3/8, 3/8, 1/8, 1/8 | **yes**: `multihit_draws` [B,2,20] (a queued actor's move can run in a resumed step). *(ninth pass)* Added to `conditioned_future.CAPSULE_FIELDS` (integral per-column bounds, shape `[2,20]`) and to the complete key as a keyword-only saved bank; listed in `engine_baton_pass_callbacks.SUSPENSION_FIELDS` as a suspension field, not a transferred volatile; excluded from the six-field native ordinary request; `SAVED_MULTIHIT_QUEUED_MEMBER` stays wherever native execution cannot reproduce the saved draw |
| `random_power` | [B,2] | 30300 = lcm(100,10,101,3) | **2828427** | Magnitude `v%100`; Present `v%10`; Psywave `v%101` (+50); Tri Attack status `v%3` (index into brn, par, frz). One actor executes at most one of these per action (INFERRED) | **yes, required** (`WIRE-RULINGS.md` X10: a queued actor's Psywave, Magnitude or Present can run in a resumed step and must read the same value). A named saved `[B,2]` copy, ~~its name and registered allocation are **not yet settled**~~ *(eighth pass: settled)* **`random_power_draws` [B,2] int32**, registered by W03b and accepted by the reviewer at `0f82d18bcc` (replay from the saved copy; clear after completion). W15 reuses it and refines the planner partition by every reachable observation (100, 10, 101, 3). *(ninth pass)* Excluded from the six-field native ordinary request and carried in the Python external bank (W03b F1; `WIRE-RULINGS.md` "Rulings of 17 December (ninth pass)", W03b). **The stream and its one saved copy are registered by whichever lands first: W03b (Psywave) or W15-M11c** *(seventh pass: W03b registers it, bound 30300, salt 2828427, one saved suspended-turn copy, if W15 has not landed; W15 reuses it; both chance planners and the simulator adapter recognise Psywave's conditional callback draw, `WIRE-RULINGS.md` W03b condition 2)* (`WIRE-RULINGS.md` X10, "DECISION GATES BY WIRE BATCH"). One stream, one saved copy, no duplicate sampler. W03's five moves draw nothing from this stream |
| `caller_pick` | [B,2] | 232792560 = lcm(1..20) | **3162277** | Assist (≤ 20 teammate slots, READ `data/mods/gen4/moves.ts:47-69`); ~~Conversion (≤ 4); Conversion 2 (≤ 17 types)~~ *(fifth pass: Conversion and Conversion 2 are **removed**: P7b is ACCEPTED, and they draw from `conversion_type` below; remove them before W26)*; Starf is **not** here | **yes** (W25, M12.R7): `caller_pick_draws` [B,2] int32, written when the step suspends, replayed on resume, 0 otherwise. *(Was "no", then OPEN for W25.)* |
| `metronome` | [B,2] | `N_METRONOME`, a module constant | **3316624** | Metronome pick (READ `data/mods/gen4/moves.ts:859-878`). M12 computes N from the Gen 3 move list and **refuses at table build** if the vocabulary disagrees. *(fifth pass)* The M12 verdict: N = 336 in the simulator's order (ascending move number, one canonical Hidden Power); W25 pins the full ordered ids, not only the count. The stream's static bound is `caller_wire.METRONOME_BOUND` = 336; a table without the order leaves Metronome unwired | **yes** (W25, M12.R7): `metronome_draws` [B,2] int32, as for `caller_pick` |
| *(fifth pass)* `conversion_type` | [B,2] | 12252240 = lcm(1..17) | **4472135** | Conversion (≤ 4 types) and Conversion 2 (≤ 17 types), independent of the caller's pick (P7b ACCEPTED; `WIRE-RULINGS.md` X17, M13.R8) | **yes**: `conversion_type_draws` [B,2] int32 (W26) |
| `quick_claw` | [B] | 5 | **3464101** | Gen 3 `quickClawRoll = randomChance(1,5)`, one per turn for the whole battle (G13) | **yes**: `quick_claw_draw` [B]. *(fifth pass)* P8 ACCEPTED: default **−1** = no roll (battle construction; kept on resumed and replacement-only steps) |
| `crit_third` | [B,2,6] | 3 | **3605551** | crit at ratio 4 only (1/3), per hit (G14): ratio 4 reads `crit_third[actor, hit−1] == 0`; other ratios keep their existing per-hit 16-way coordinates. One actual roll per eligible hit; none for a fixed callback, OHKO, zero / null BP, `willCrit` override or stopped hit. Owner **W18** (`WIRE-RULINGS.md` W18) | *(eighth pass; G8, module reviewer, subject to the reviewer's wire-chance review)* **yes, mandatory**: `crit_third_draws` [B,2,6] int32. Save on suspension, preserve through replacement / hazard chains, restore before resumed execution; both planners and conditional-law replay use the saved draw or refuse unsupported replay. Rule 4 governs; the earlier "no" is superseded. *(ninth pass)* **ACCEPTED in the reviewer's wire-chance review** (W03b amendment verdict, 17 December 2026, section 5): zero-based **ChanceInputs 16** `crit_third`, **BattleState 113** `crit_third_draws`; `[B,2,6] int32`, salt 3605551, bound 3; ratio 4 alone uses `v == 0`, exact 1/3 by actor and hit−1. Planner cuts are ratio-specific at **every reachable hit index**, not merely hit one. The saved copy keeps the original turn block through later replacement / hazard pauses, replays on resume and is zeroed on completion; neither Baton transfer nor a new request resamples it. Positions assume wave plan v3.1's default preceding allocations (W17's `party_order` included); regenerate them if an earlier allocation changes |
| `delayed_accuracy` | [B,2] | 100 | **3741657** | Future Sight / Doom Desire accuracy at the end-of-turn hit, per target side (G5) | **yes**: `delayed_accuracy_draws` [B,2] |
| `residual_ties` | [B,8] | 2 | **3872983** | tie bits for the new residual pairs. *(eighth pass; columns FROZEN by the reviewer, wave-plan-v3 verdict)* **0 Ingrain (10/1), 1 Nightmare (10/7), 2 Curse (10/8), 3 Uproar (10/11), 4 Taunt (10/15), 5 Disable, 6 delayed order-11 pair (W08), 7 spare.** Earlier residual tie sources (`draws` / `effect` tie bits) are preserved. Owner W13 (wave 1). *(ninth pass)* **Allocation accepted** (wave-batches verdict, 17 December 2026, W13): eight bound-2 axes, salt 3872983; columns 0 Ingrain, 1 Nightmare, 2 Curse, 3-5 reserved for their registered consumers (the frozen Uproar, Taunt, Disable above), 6 delayed impacts, 7 spare. All eight are saved and replayed; only reachable columns branch; the frozen assignments are preserved (pilot-amendments verdict). At wave-3 integration W08 reads the resolved column 6, including the key-derived `None` and resumed cases; no permanent side-zero fallback. Binding rules: `WIRE-RULINGS.md` "Rulings of 17 December (ninth pass)", W13 | **yes**: `residual_tie_draws` [B,8]. *(ninth pass)* Excluded from the six-field native ordinary request; the Rust v1 wire is not widened |
| `item_pick` | [B,2] | 60 = lcm(1..5) | **4123105** | *(eighth pass; module reviewer, coordinate (A))* **Registered by W19 (I2)**, indexed by the residual holder's side. (1) Flavour-berry confusion duration: a successful Figy / Wiki / Mago / Aguav / Iapapa confusion **Start** consumes `2 + v % 4` (read iff the Start actually runs; 60 is divisible by 4). Oran and Sitrus consume nothing. (2) **W20 (I3) reuses it** for Starf: live iff a Starf eat occurs and `n > 0`, `eligible[v % n]` in boost-key order (atk, def, spa, spd, spe), the `n = 1` witness retained, nothing at `n = 0` (READ `data/items.ts:6029-6043`). A holder has only one current item at its residual item event. No reuse of the actor's `draws[s][7]`. *(ninth pass)* **ACCEPTED in the reviewer's wire-chance review** (W03b amendment verdict, 17 December 2026, section 5), owners **W19 / W20**: zero-based **ChanceInputs 13** `item_pick`, **BattleState 102** `item_pick_draws`, following BattleState 101 `nature`; `[B,2] int32`, salt 4123105, bound 60. `% 4` has 15 representatives per duration; `% n` for n = 1...5 has 60, 30, 20, 15, 12. Sharing rests on the single current item at the residual holder's item event: preserve that exclusivity, Trick / Knock Off and earlier consumption included. Planner partitions preserve every reachable interpretation. Positions assume wave plan v3.1's default preceding allocations; regenerate them if an earlier allocation changes | **yes**: `item_pick_draws` [B,2] int32 (residual eat), owner W19. *(ninth pass)* Mandatory: saved, retained through later pauses, replayed on resume, zeroed on completion; never resampled by Baton transfer or a new request |
| `held_extra` | [B,2,15] (P9 ACCEPTED at 15 columns; `gpu_engine/held_extra.py:180`) | King's Rock 100; Focus Band 10 | **4242640** | King's Rock 10% per hit, cols 0-5 (READ `data/mods/gen3/items.ts:138-151`); Focus Band 1/10 per hit, cols 6-11 (READ `data/items.ts:2273`); col 12 delayed Focus Band, indexed by the landing side; cols 13 and 14 confusion and crash Focus Band | **yes**: saved leaf **`held_extra_draws` [B,2,15] int32**, restored through suspension; 30 int32 per battle row (`WIRE-RULINGS.md` I4.R5) |
| *(fifth pass)* `lock_fatigue` | [B,2] | 4 | **4358898** (formerly the spare) | lockedmove fatigue confusion length, 2 + draw, independent of `draws[s][7]` (P4 ACCEPTED; `WIRE-RULINGS.md` M03.R8). **Registered before W06** | **yes**: `lock_fatigue_draws` [B,2] int32, with the residual block's suspension rules |
| *(eighth pass)* `bounce_accuracy` | [B,2] | 100 | **4582575** | Magic Coat's bounced `hasBounced` copy (W27): its complete accuracy pipeline with reversed source / target and current modifiers; read at `bounce_accuracy[holder]` (the reflecting holder) **only when that copy actually reaches a numeric accuracy roll**; a guaranteed hit or earlier failure consumes nothing. The original actor's own accuracy uses its original coordinate. G9, module reviewer (`WIRE-RULINGS.md` M15.R6); **subject to the reviewer's wire-chance review**. The salt was found unused in the module reviewer's engine / design search. *(ninth pass)* **ACCEPTED in the reviewer's wire-chance review** (W03b amendment verdict, 17 December 2026, section 5), owner **W27**: zero-based **ChanceInputs 18** `bounce_accuracy`, **BattleState 120** `bounce_accuracy_draws`; `[B,2] int32`, salt 4582575, bound 100; an independent reflecting-holder coordinate, read only on an actual numeric bounced-copy accuracy roll; the original roll stays distinct. The complete reversed-source accuracy pipeline is required, without consuming either coordinate twice. No collision found. Positions assume wave plan v3.1's default preceding allocations; regenerate them if an earlier allocation changes | **yes**: `bounce_accuracy_draws` [B,2] int32, saved and replayed through suspended turns. *(ninth pass)* Mandatory: retained through later pauses, zeroed on completion; never resampled by Baton transfer or a new request |
| - | - | - | - | *(fifth pass)* **no spare salt is listed now**: 4358898 went to `lock_fatigue`. A new stream registers a fresh salt here first. *(eighth pass)* 4582575 is registered above for `bounce_accuracy` | - |

Draws that reuse existing columns, so no new stream (INFERRED: in each case the actor's move has no other consumer of that column):
- Disable duration `random(2,6)`: 2 + `draws[s][7]` (READ `data/mods/gen3/moves.ts:207-209`).
- Uproar duration `random(2,6)`: 2 + `draws[s][7]` (READ `data/mods/gen3/moves.ts:647-649`).
- Spite amount `random(2,6)`: 2 + `draws[s][7]` (READ `data/mods/gen3/moves.ts:583`).
- lockedmove `trueDuration random(2,4)`: `draws[s][7] & 1` (READ `data/conditions.ts:265`). *(fifth pass)* The lockedmove **fatigue** confusion length no longer reuses `draws[s][7]`: it has its own `lock_fatigue` stream (above). The start draws stay on `draws[s][7]`.
- Future Sight / Doom Desire damage roll at use: `draws[s][5]`, with crit forced off (`willCrit: false`, READ `data/mods/gen4/moves.ts:565`, `data/mods/gen3/moves.ts:227`).
- Hits 1 and 2 of every multi-hit move use the existing columns: hit 1 uses `draws[s][4]`/`[s][5]`, hit 2 uses `effect[s][0]`/`[s][1]`, exactly as Bonemerang does today (READ `transition.py:1428-1448`). Single-hit and Bonemerang trajectories stay unchanged.
- Twineedle hit 1's secondary uses `secondary[s]`.
- The contact event of hit 1 of every move keeps `phazing[s]` and `effect[s][2]` (READ `transition.py:2454-2465`). Hits 2-5 use `multihit` cols 12-15 and 16-19.

Per-turn width (amended by the M01 review): the per-hit contact layout adds **8 coordinates per side, 16 per turn** (cols 12-19 on each side) over the earlier 12-column allocation. The whole `multihit` stream is 20 per side, 40 per turn, none of which the wired engine draws yet. For the exact-chance planners the new coordinates are `multihit.{s}.{12..15}` (observations as `phazing.{s}` for contact: `less_than` 20, 6, 4, 2) and `multihit.{s}.{16..19}` (as `effect.{s}.2`: the sleep value). Each is read only when that hit runs, is not a Substitute hit, deals damage, and the move is a contact member against a holder of the matching ability. Triple Kick's re-roll coordinate (cols 9, 10) is not read on a sure hit (Lock-On) or once the loop has stopped (`multihit.accuracy_roll_read`).

#### Per-hit coordinates of both streams (Design 2 ruling: allocation ACCEPTED)
Both streams use the **acting** side's row, not the victim's, with 1-based actor-hit indexing. The one exception is delayed Focus Band, which uses the landing side (`held_extra.py`).

| Hit | Crit / damage | Contact / sleep | King's Rock / Focus Band (`held_extra`) |
|---:|---|---|---|
| 1 | `draws[4,5]` | `phazing`, `effect[2]` | 0 / 6 |
| 2 | `effect[0,1]` | 12 / 16 | 1 / 7 |
| 3 | 1 / 2 | 13 / 17 | 2 / 8 |
| 4 | 3 / 4 | 14 / 18 | 3 / 9 |
| 5 | 5 / 6 | 15 / 19 | 4 / 10 |
| 6 | 7 / 8 | none; Beat Up is non-contact | 5 / 11 |

Bare numbers in the middle two columns are `multihit` columns. `multihit` col 0 is the count; cols 9 and 10 are Triple Kick's later accuracy checks; col 11 is Twineedle's second roll. Twineedle has no King's Rock column use: it is not on the Gen 3 list (`data/mods/gen3/items.ts:142`).

Totals as the ruling gives them:
- **The `multihit` stream is 20 columns wide**: 20 per side, so it adds **40 coordinates per turn** to the currently wired baseline. The per-hit contact allocation is 8 per side, 16 per turn, of that.
- **The `held_extra` row is 13 columns**: 13 per side, which adds **26** per turn.
- **The combined per-turn addition is 66**, before any later independent I4 amendments.
- Note: `gpu_engine/held_extra.py:180` now sets `HELD_EXTRA_WIDTH = 15`. Cols 13 and 14 are confusion and crash Focus Band (`:178-179`), from a later I4 amendment. At that width the held row adds 30 per turn and the combined figure is 70 (arithmetic on those lines). *(fifth pass)* **The reviewer accepted the 15-column width** (P9). So the held row adds **30** per turn, and the combined M01/I4 figure is **70**. The M01 closure says P12 stands; register the combined row at I4's 15 columns.

Per-hit order and stop rules: section 1.1a.

---

## 4. Engine files, in order

1. **M01-mod** (wave 2): `gpu_engine/multihit.py`.
   - `MultiHitTable.from_metadata`: Gen 3 hit kinds from metadata (`multihit` is not in the emitted move row, READ `gpu_engine/generate_teams.cjs:78-81`, so the table names the moves, citing section 1.2).
   - `hit_count(kind, col0)`, `triple_kick_power(h)`.
   - Unit tests for the distribution and per-hit rules.
2. **M11c-mod** (wave 5): `gpu_engine/random_power.py` (Magnitude, Present, Tri Attack).
3. **W05-M01-wire** (wave 6):
   - `transition.py`:
     - `ChanceInputs` field `multihit`;
     - `sample_chance_inputs`;
     - the hit loop that generalises `_second` (GEN3-PLAN cites `:1678`; the second-hit block I read is at `:1428-1467`);
     - per-hit secondary for Twineedle.
   - `damage_moves.py` `hits` semantics.
   - `fidelity.py` mirror and `v2e_regress.py` salts.
   - The three module lists.
   - Ported fragment.
4. **W15-M11c** wire: the `random_power` stream and the Present heal branch. *(fifth pass)* W15 registers the stream and its saved copy unless W03b (the Psywave batch) has already done so (X10). *(seventh pass)* W03b may proceed after W04 closes, so if W15 has not landed by then, W03b registers it and W15 reuses it.
5. The other streams in 3.3 are added by their owning wire batches (G5, G10, G13, G14, I3, I4).

---

## 5. Open questions

1. Resolved (M01 review): each hit runs its secondaries, with their own `random(100)`, and DamagingHit (READ `sim/battle-actions.ts:1159-1160`, `:1189-1191`, `:1396-1411`); see 1.1a.
2. Resolved (M01 review): the loop continues onto the real target after the Substitute breaks (see 1.1).
3. Psywave's damage `random(50,151) × level / 100` is not floored in the callback (READ `data/moves.ts:14302`). I did not read where Showdown truncates a fractional damage value (`spreadDamage` / `damage`). M11a must read it before choosing the integer rule. *(seventh pass)* **Resolved** (`WIRE-RULINGS.md` X23, decided by the owner): on the Pokémon, `max(1, numerator // 100)`; on a Substitute, `min(substitute_hp, numerator // 100)` with **no minimum of one**, under the named difference G3-PSYWAVE-INTEGER-SUBSTITUTE (the simulator subtracts its unfloored binary64 callback from the Substitute).
4. Present's heal branch (`heal: [1,4]`, `infiltrates`): how a `heal` field on a damaging move with `basePower` 0 resolves in Gen 3 (`getDamage` returns `undefined` for BP 0, READ `sim/battle-actions.ts:1678`). M11c must trace it.
5. `draws` column 9 has no consumer that I could find. It may be free for reuse, but I recommend leaving it alone: changing the use of an existing column re-correlates old trajectories.
6. Where the existing residual pair-tie draws come from beyond `effect[:,0/1,3]` (READ `transition.py:3080`, `residual_order.py:9-10`): the `residual_ties` stream assumes the new pairs need their own bits. The wire batch that adds the first new pair confirms this.
