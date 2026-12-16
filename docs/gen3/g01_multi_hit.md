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
   - Each hit calls `moveHit` (`:465`). That runs `getDamage` per hit: a fresh crit roll (READ `sim/battle-actions.ts:1682-1701`) and a fresh damage roll (`randomizer`, READ `sim/battle.ts:2424-2427`). Secondaries also run per hit (INFERRED: `moveHit` is the per-hit entry point).
   - It breaks if `moveHit` returns false (`:466`).
6. `-hitcount` gives the actual count (`:476`). Recoil uses the total (`:482-484`). `gotAttacked` records only the **last** hit's damage (`:470`, `:486`).
7. AfterMoveSecondary runs once, after the loop (`:494-497`).

Consequences (INFERRED from the loop):
- A target that faints mid-loop stops the loop.
- A Substitute that breaks mid-loop does not stop it: `moveHit` against a sub returns the sub damage, not false. I did not trace the sub-break path, so see open question 2.
- Crit and damage are drawn per hit.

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
| Triple Kick | `data/moves.ts:20044-20063` (READ) | fixed 3 | BP = 10 × `move.hit` (`:20048-20050`); `multiaccuracy` (`:20057`): hits 2 and 3 re-roll accuracy and stop on a miss (`gen3/scripts.ts:436-463`) |
| Magnitude (M11c) | `data/moves.ts:10897-10940`; gen7 `:563-566` isNonstandard only (READ) | 1 | `random(100)`: <5 BP 10, <15 30, <35 50, <65 70, <85 90, <95 110, else 150 (`:10907-10930`). Hits Dig users ×2 (G3) |
| Present (M11c) | `data/moves.ts:13924-13949` (READ) | 1 | `random(10)`: <2 heals the target 1/4 (`heal: [1,4]`, `infiltrates`); <6 BP 40; <9 BP 80; else BP 120 (`:13933-13945`) |
| Tri Attack (M11c) | `data/moves.ts:19852-19871` (READ) | 1 | 20% secondary; `sample(['brn','par','frz'])` then `trySetStatus` (`:19861-19866`) |
| Psywave (M11a) | `data/moves.ts:14297-14313`; Gen 5 accuracy 80, `data/mods/gen5/moves.ts:651-654` (READ) | 1 | damage = `random(50,151) × level / 100` (`:14301-14303`); rounding: open question 3 |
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
5. Update the mirrors together: `transition.sample_chance_inputs`, `gpu_engine/fidelity.py` (sampler mirror, READ `:42-49,136-162`), `gpu_engine/v2e_regress.py` (salt list, READ `:227-228`). The CUDA kernel does not draw appended streams yet (READ `transition.py:460-461`). Each new stream widens that known gap. The wire batch must say so in its RESULT.
6. Exact-chance planners (`chance_consumers.py`, `phase_d_chance.py`, `conditional_law.py`) are sha256-pinned and list the modules they cover (READ GEN3-PLAN section 0 items 3-4). A new stream is a new chance coordinate for them. The wire batch extends them, or the planners must refuse states that reach the new coordinate.

### 3.3 Allocation

| Field (appended to `ChanceInputs`) | Shape | Bounds | Salt | Consumers | Saved leaf |
|---|---|---|---|---|---|
| `multihit` | [B,2,12] | col0: 8; cols1-8: 16; cols9-11: 100 | **2645751** | col0: index into `[2,2,2,3,3,3,4,5]` (M01); cols1-8: crit and damage for hits 3, 4, 5, 6, as (crit, dmg) pairs (M01; Beat Up up to 6); col9 and col10: Triple Kick accuracy for hits 2 and 3; col11: Twineedle hit-2 secondary | no (inside the move) |
| `random_power` | [B,2] | 30300 = lcm(100,10,101,3) | **2828427** | Magnitude `v%100`; Present `v%10`; Psywave `v%101` (+50); Tri Attack status `v%3` (index into brn, par, frz). One actor executes at most one of these per action (INFERRED) | no |
| `caller_pick` | [B,2] | 232792560 = lcm(1..20) | **3162277** | Assist (≤ 20 teammate slots, READ `data/mods/gen4/moves.ts:47-69`); Conversion (≤ 4); Conversion 2 (≤ 17 types); Starf is **not** here | no |
| `metronome` | [B,2] | `N_METRONOME`, a module constant | **3316624** | Metronome pick (READ `data/mods/gen4/moves.ts:859-878`). M12 computes N from the Gen 3 move list and **refuses at table build** if the vocabulary disagrees | no |
| `quick_claw` | [B] | 5 | **3464101** | Gen 3 `quickClawRoll = randomChance(1,5)`, one per turn for the whole battle (G13) | **yes**: `quick_claw_draw` [B] |
| `crit_third` | [B,2,6] | 3 | **3605551** | crit at ratio 4 only (1/3), per hit (G14) | no |
| `delayed_accuracy` | [B,2] | 100 | **3741657** | Future Sight / Doom Desire accuracy at the end-of-turn hit, per target side (G5) | **yes**: `delayed_accuracy_draws` [B,2] |
| `residual_ties` | [B,8] | 2 | **3872983** | tie bits for the new order-10 residual pairs (Ingrain 10/1, Nightmare 10/7, Curse 10/8, Uproar 10/11, Taunt 10/15, Disable, and spare) | **yes**: `residual_tie_draws` [B,8] |
| `item_pick` | [B,2] | 60 = lcm(1..5) | **4123105** | Starf stat pick among up to 5 (READ `data/items.ts:6029-6043`) (I3) | **yes**: `item_pick_draws` [B,2] (residual eat) |
| `held_extra` | TBD by I4 | TBD | **4242640** | reserved: Focus Band 1/10 per hit (READ `data/items.ts:2273`), King's Rock 10% per hit (READ `data/mods/gen3/items.ts:138-152`) | TBD |
| - | - | - | 4358898 | spare | - |

Draws that reuse existing columns, so no new stream (INFERRED: in each case the actor's move has no other consumer of that column):
- Disable duration `random(2,6)`: 2 + `draws[s][7]` (READ `data/mods/gen3/moves.ts:207-209`).
- Uproar duration `random(2,6)`: 2 + `draws[s][7]` (READ `data/mods/gen3/moves.ts:647-649`).
- Spite amount `random(2,6)`: 2 + `draws[s][7]` (READ `data/mods/gen3/moves.ts:583`).
- lockedmove `trueDuration random(2,4)`: `draws[s][7] & 1` (READ `data/conditions.ts:265`).
- Future Sight / Doom Desire damage roll at use: `draws[s][5]`, with crit forced off (`willCrit: false`, READ `data/mods/gen4/moves.ts:565`, `data/mods/gen3/moves.ts:227`).
- Hits 1 and 2 of every multi-hit move use the existing columns: hit 1 uses `draws[s][4]`/`[s][5]`, hit 2 uses `effect[s][0]`/`[s][1]`, exactly as Bonemerang does today (READ `transition.py:1428-1448`). Single-hit and Bonemerang trajectories stay unchanged.
- Twineedle hit 1's secondary uses `secondary[s]`.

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
4. **W15-M11c** wire: the `random_power` stream and the Present heal branch.
5. The other streams in 3.3 are added by their owning wire batches (G5, G10, G13, G14, I3, I4).

---

## 5. Open questions

1. Does each Gen 3 multi-hit hit run secondaries and the King's Rock flinch independently? I inferred it from `moveHit` being per hit, without reading `moveHit` / `spreadMoveHit`.
2. Substitute mid-loop: does the loop continue onto the real target after the Substitute breaks? I did not trace it. It matters for proof scenarios.
3. Psywave's damage `random(50,151) × level / 100` is not floored in the callback (READ `data/moves.ts:14302`). I did not read where Showdown truncates a fractional damage value (`spreadDamage` / `damage`). M11a must read it before choosing the integer rule.
4. Present's heal branch (`heal: [1,4]`, `infiltrates`): how a `heal` field on a damaging move with `basePower` 0 resolves in Gen 3 (`getDamage` returns `undefined` for BP 0, READ `sim/battle-actions.ts:1678`). M11c must trace it.
5. `draws` column 9 has no consumer that I could find. It may be free for reuse, but I recommend leaving it alone: changing the use of an existing column re-correlates old trajectories.
6. Where the existing residual pair-tie draws come from beyond `effect[:,0/1,3]` (READ `transition.py:3080`, `residual_order.py:9-10`): the `residual_ties` stream assumes the new pairs need their own bits. The wire batch that adds the first new pair confirms this.
