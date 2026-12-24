# G7: marker volatiles, the volatile-bit allocation, and G8 counters

Design note for batches M09a, M09b, M09c, M09d, M11b (`active_move_actions`, 1.3), M11d (Fury Cutter; `party_order`, 1.3), F-CRIT (Focus Energy), I3 (Lansat), M03 (Defense Curl), M08 (Torment, Imprison, Grudge) and M15 (Snatch, Magic Coat). **Section 1 is the one allocation table.** Every later batch uses it unchanged. A batch that needs a bit or a counter that is not in it must amend this note in its own review first. It must not take a spare bit silently.

**Section 5 ("PROPOSED, NOT APPROVED") is not part of the allocation.** It lists leaves, counters and chance coordinates that fix sessions proposed after the module reviews, with a collision check. Nothing in section 5 may be appended to `BattleState` or drawn until a reviewer moves it into section 1. The exception is section **5.0**, "ACCEPTED BY THE MODULE REVIEWER, to be allocated by its wire batch" (`disable_move`, `multihit_draws`): the module closure reviewer accepted those two, and the named wire batch appends each one (and moves it into section 1) when it lands. *(fifth pass)* Section 5.0 now also holds **P1-P9**, which the module reviewer has since ACCEPTED (M03's P1-P4, M13's P5/P6/P7a/P7b with corrections, I4's P8 and P9 at 15 columns). The same rule applies: only the named wire batch appends each one. *(sixth pass)* M12's new history leaves (**P14**) are now ACCEPTED too, in 5.0 (allocated by W25). The existing `bide_source` (1.2) gains the value 6.

Conventions:
- `file:line` paths starting `data/` or `sim/` are in the pinned Showdown export. Paths starting `gpu_engine/` are in this repository.
- **READ** means I opened the cited lines. **INFERRED** means I deduced it from the cited lines and did not check it any other way.
- Gen 3 resolves a mod entry through gen3, then gen4, gen5, gen6, gen7, gen8, then base `data/`. The nearest entry wins field by field when it says `inherit: true` (INFERRED from the `inherit: true` / `// no inherit` pattern in `data/mods/gen3/moves.ts` and `data/mods/gen4/moves.ts`; the census tool resolves it the same way, `input/ITEMS-SHARED-ID.md` section 2).

---

## 1. Allocation table (binding)

### 1.1 `BattleState.volatile` bits (uint32, `[B,2,6]`, `gpu_engine/state.py:63`)

Bits 0 to 8 are taken today (READ `gpu_engine/state.py:15-29`, `gpu_engine/absorption.py:13`). **Bit 31 is reserved and never allocated.** `engine_leech_seed_callbacks.py:178` requires `volatile < 2**31` (READ). `engine_outcome_diagnostics.py:217` stores the mask as int32 (READ).

| Bit | Value | Constant | Owner (batch) | Simulator volatile | Baton Pass copies it? | Cleared at switch-out / faint | Other clears |
|---|---|---|---|---|---|---|---|
| 0 | 1 | `FLINCH` | existing | flinch | no | yes | ordinary turn end (`transition.py:3213-3214`, READ) |
| 1 | 2 | `FLASH_FIRE` | existing (`absorption.py:13`) | flashfire | no (`baton.py:42`, READ) | yes | - |
| 2 | 4 | `LEECH_SEED` | existing | leechseed | yes (`baton.py:42`) | yes | Rapid Spin |
| 3 | 8 | `ROOTED` | existing; **M09b** wires Ingrain | ingrain | **yes in Showdown** (no `noCopy`, `data/moves.ts:9624-9640`, READ). Today `baton.py:42` does not copy it (READ). M09b's wire batch adds it to that mask. | yes | - |
| 4 | 16 | `FOCUS_PUNCH` | existing | focuspunch | no | yes | turn end |
| 5 | 32 | `FOCUS_LOST` | existing | (lostFocus) | no | yes | turn end |
| 6 | 64 | `DESTINY_BOND` | existing | destinybond | no | yes | next move attempt |
| 7 | 128 | `ATTRACT` | existing | attract | no | yes | - |
| 8 | 256 | `TRUANT` | existing | truant | yes (`baton.py:42`) | yes | - |
| 9 | 512 | `FOCUS_ENERGY` | **F-CRIT** (W18); I3 Lansat sets it | focusenergy | yes: no `noCopy` (`data/moves.ts:5987-6001`, READ) | yes | Gen 3 Haze does **not** clear it. The Gen 3 Haze override clears boosts only (READ `data/mods/gen3/moves.ts:339-347`). The Gen 4 removal (READ `data/mods/gen4/moves.ts:612-620`) is overridden. Transform does not copy it in Gen 3 (`gen >= 6` guard, READ `sim/pokemon.ts:1352-1363`). |
| 10 | 1024 | `MINIMIZE` | **M09a** | minimize | no: `noCopy` (READ `data/moves.ts:11938`) | yes | - |
| 11 | 2048 | `DEFENSE_CURL` | **M03** | defensecurl | no: `noCopy` (READ `data/moves.ts:3442`) | yes | - |
| 12 | 4096 | `FORESIGHT` | **M09a** (Foresight and Odor Sleuth share it) | foresight | no: `noCopy` (READ `data/moves.ts:6113`; Odor Sleuth sets `'foresight'`, READ `:13010`) | yes | - |
| 13 | 8192 | `LOCK_ON` | **M09a** (Lock-On, Mind Reader) | lockon | **yes**: Gen 4 sets `noCopy: false` (READ `data/mods/gen4/moves.ts:763-768`) | yes | duration 2 through `lock_on_counter` (1.2) |
| 14 | 16384 | `CHARGE` | **M09c** | charge | yes: no `noCopy` (INFERRED from `data/moves.ts:2277-2312`) | yes | after any move other than Charge (READ `data/mods/gen8/moves.ts:59-73`, inherited) |
| 15 | 32768 | `MUD_SPORT` | **M09c** | mudsport (a volatile in Gen 3) | yes: Gen 4 condition `noCopy: false` (READ `data/mods/gen4/moves.ts:966-979`) | yes | - |
| 16 | 65536 | `WATER_SPORT` | **M09c** | watersport (a volatile in Gen 3) | yes (READ `data/mods/gen4/moves.ts:1495-1508`) | yes | - |
| 17 | 131072 | `RAGE` | **M09c** | rage | yes: no `noCopy` (INFERRED from `data/moves.ts:14569-14583`) | yes | the holder's next BeforeMove (READ `:14578-14582`) |
| 18 | 262144 | `NIGHTMARE` | **M09b** | nightmare | no: `noCopy` (READ `data/moves.ts:12718`) | yes | sleep cure (READ grep `sim/pokemon.ts:1700,1780`); a new sleep start (READ `data/mods/gen3/conditions.ts:16-18`) |
| 19 | 524288 | `CURSED` | **M09b** | curse | yes: no `noCopy` (INFERRED from `data/moves.ts:3298-3306`) | yes | - |
| 20 | 1048576 | `TORMENT` | **M08** | torment | no: `noCopy` (READ `data/moves.ts:19719`) | yes | - |
| 21 | 2097152 | `IMPRISON` | **M08** | imprison | no: `noCopy` (READ `data/moves.ts:9505`) | yes | - |
| 22 | 4194304 | `GRUDGE` | **M08** | grudge | yes: no `noCopy` (INFERRED from `data/moves.ts:7900-7923`) | yes | the holder's next BeforeMove (READ `:7918-7922`) |
| 23 | 8388608 | `SNATCH` | **M15** | snatch (duration 1) | turn-local | yes | turn end; consumed on steal |
| 24 | 16777216 | `MAGIC_COAT` | **M15** | magiccoat (duration 1) | turn-local | yes | turn end; consumed on bounce |
| 25-30 | - | spare | unallocated | - | - | - | - |
| 31 | - | reserved | never | - | - | - | see above |

Rules every batch follows:
1. **Departure zeroes the whole mask** (READ the comment at `gpu_engine/entry.py:86-87`). A Baton-passable bit survives only if the wire batch adds it to the copy mask at `gpu_engine/baton.py:42`. That mask is `LEECH_SEED | TRUANT` today (READ). Every "yes" row in the Baton column must be added there by the owning wire batch, and only those rows.
2. **Faint clears.** `transition.py` clears selected bits on faint (READ `:3135-3136`, `:3147-3148`). Each owning wire batch adds its bits to a faint clear there, because `clearVolatile` empties every volatile (READ `sim/pokemon.ts:1549-1558`). The comparator compares no volatiles of fainted mons (READ `move_proof_contract.py:1027`), so the clear exists for later state and not for proof.
3. **Turn-local bits (23, 24)** are cleared at the end of each ordinary turn, next to `FLINCH` at `transition.py:3213-3214` (READ). In the comparator they go into `TURN_LOCAL` (READ `move_proof_contract.py:1038-1046`), not into `MAPPED_VOLATILES`.
4. **Helping Hand and Follow Me get no bit.** This is an owner decision: unique ids, no doubles-only engine state (TASK.md). M16 lists them in `TURN_LOCAL` only.
5. A bit constant is defined once, in the owning module or in `state.py` next to the existing ones. The wire batch decides which. If it goes in the module, `state.py` must not redefine it.
6. The comparator name for each bit (`MAPPED_VOLATILES`, READ `move_proof_contract.py:1035-1037`) is the simulator volatile name in column 5.

### 1.2 Per-mon counters and payload leaves (`[B,2,6]` int32 unless noted)

Append each leaf at the end of `BattleState` with a default in `empty_state`. That is the repository rule: new fields are appended with defaults (READ `gpu_engine/state.py:92-116` for recent appends; GEN3-PLAN section 3.1). All are zero, or -1 where noted, at `empty_state` and `state_from_pool`.

| Leaf | Shape / dtype | Default | Owner | Meaning (simulator field) | Switch-out | Faint | Baton |
|---|---|---|---|---|---|---|---|
| `lock_on_counter` | [B,2,6] int32 | 0 | M09a | lockon `duration` (2 at set, -1 per residual; at 0 the bit clears) (READ `data/moves.ts:10419`) | 0 | 0 | copied with bit 13 |
| `lock_on_target` | [B,2,6] int32 | -1 | M09a | lockon `effectState.source` as an opposing party index (READ `:10413-10426`) | -1 | -1 | copied, with no remap (same rule as `partial_trap_source`, READ `baton.py:49-51`) |
| `stockpile_layers` | [B,2,6] int32 | 0 | M09d | stockpile `layers` 0..3 (READ `data/mods/gen3/moves.ts:591-610`) | 0 | 0 | no (`noCopy`, `:595`) |
| `fury_cutter_mult` | [B,2,6] int32 | 0 | M11d | furycutter `multiplier`; 0 means no volatile; else 1, 2, 4, 8 or 16 (READ `data/moves.ts:6328-6338`, `data/mods/gen4/moves.ts:540-551`) | 0 | 0 | yes (no `noCopy`; W17 copies both leaves; no simulator run yet) |
| `fury_cutter_turns` | [B,2,6] int32 | 0 | M11d | furycutter `duration` (2 at each restart, -1 per residual) | 0 | 0 | as above |
| `taunt_counter` | [B,2,6] int32 | 0 | M08 (G6) | taunt `duration` (Gen 3: fixed 2) | 0 | 0 | INFERRED yes: the taunt condition has no `noCopy` (`data/moves.ts:18991-19018`, READ). M08 confirms against `copyVolatileFrom` (open question 1) |
| `disable_counter` | [B,2,6] int32 | 0 | M08 (G6) | disable `duration`; the slot mask stays in the existing `disabled` leaf | 0 | 0 | no (`noCopy`) |
| `locked_move` | [B,2,6] int32 | 0 | M03 (G2) | move id under one of lockedmove, rollout, iceball, uproar or bide. The kind is a static table on the move id. At most one is active (G2) | 0 | 0 | see G2 |
| `locked_counter` | [B,2,6] int32 | 0 | M03 (G2) | that volatile's `duration` | 0 | 0 | see G2 |
| `locked_aux` | [B,2,6] int32 | 0 | M03 (G2) | `trueDuration` (Thrash family) or `hitCount` (Rollout family); 0 for Uproar and Bide | 0 | 0 | see G2 |
| `bide_damage` | [B,2,6] int32 | 0 | M03 (G2) | bide `totalDamage` | 0 | 0 | see G2 |
| `bide_source` | [B,2,6] int32 | -1 | M03 (G2) | bide `lastDamageSource` as an opposing party index. *(fifth pass)* **Domain registered as `{-1, 0..5, 6}`**: −1 = no source (`BIDE_SOURCE_NONE`); 0..5 = an opposing party index; **6 = `BIDE_SOURCE_SELF`, the holder itself** (`gpu_engine/locked_moves.py:154,156`, READ by grep). No other value is ever written (`bide_accumulate` ignores values outside 0..6, M03 amend 2 report). Same leaf, shape and dtype; no new leaf. A kick crash during a nonfinal Bide turn stores the holder as its own source, and the release then hits the holder (`WIRE-RULINGS.md` X25; the reviewer cited this row's earlier text, then at `:73`, as allowing only −1 and 0..5). *Static inference: needs a forced comparison.* | -1 | -1 | see G2 |
| `mimic_slot` | [B,2,6] int32 | -1 | M13 (G10) | Mimic's overwritten slot index | -1 | -1 | no |
| `mimic_pp` | [B,2,6] int32 | 0 | M13 (G10) | Mimic's own PP, saved for the revert | 0 | 0 | no |
| `last_attacked_move` | [B,2,6] int32 | 0 | M12 (G10) | move id of `getLastAttackedBy()` (READ `sim/pokemon.ts:951-954`). Allocated by W25 | 0 | 0 | no |
| `last_attacker` | [B,2,6] int32 | -1 | M12 (G10) | that entry's `source` as an opposing party index. Allocated by W25 | -1 | -1 | no |

Side-level and slot-level leaves (G4, G5) are listed in their own notes. They are not volatiles. The exceptions are the two leaves in 1.3, which the module review requires to be registered here. G9's `last_item` (`[B,2]` by active position) is registered in `g09_item_state.md` section 2.

"Switch-out 0" means the wire batch writes the reset in `entry.depart` (`gpu_engine/entry.py:66`, READ) for the departing active. "Faint 0" means the faint block at `transition.py:3135-3148` (READ). For the Baton column, the wire batch extends `baton.copy_to_recipient`'s field loop (READ `gpu_engine/baton.py:37-48`) or its appended-leaf block (READ `:49-53`).

### 1.3 Active-position and side-level leaves registered by the module review (M11b, M11d)

Registered by amendment after the module review (verdict B, M11b item 2 and M11d item 2; see `WIRE-RULINGS.md` M11b.R2 and M11d.R2). Append each one at the end of `BattleState` with its default in `empty_state` and `state_from_pool`, like the leaves in 1.2.

| Leaf | Shape / dtype | Default | Owner (wire) | Meaning (simulator field) | Switch-in / switch-out | Faint | Baton |
|---|---|---|---|---|---|---|---|
| `active_move_actions` | [B,2] int32, by active position | 0 | M11b (W12-M11b-wire; id confirmed against the plan's batch list) | `pokemon.activeMoveActions` of the active Pokémon in that position. It is incremented once at the top of every `runMove` (READ `sim/battle-actions.ts:274`), including immobilized turns, and never by an inner `useMove`, a Snatch steal, a Magic Coat bounce, or **the switch-time Pursuit interception** (corrected after the module closure review: Gen 3's interception calls `useMove`, not `runMove`, READ `data/mods/gen3/moves.ts:513-519`; `WIRE-RULINGS.md` X21). Read by Fake Out (`gated_moves.py:139-158`) | set to 0 on **every** switch-in, including faint replacement, phazing and Baton Pass (READ `sim/battle-actions.ts:158`) | the replacement's switch-in sets 0 | **not copied**: the Baton recipient's switch-in sets 0 (same line) |
| `party_order` | [B,2,6] int32 | the completed identity permutation `[0,1,2,3,4,5]`, absent positions retained (`species == 0` marks absence); an all −1 row means the order is unknown or was poisoned | M11d (W17) | the current order of Showdown's `side.pokemon`, as engine physical party indices. `party_order[b,s,0]` is the active Pokémon. On every installed switch, the incoming member and position 0 swap places (READ `sim/battle-actions.ts:145-153`). Read by Beat Up's ally iteration | on every installed switch (ordinary, forced, Baton, drag): swap position 0 and the incoming index's position, exactly as `engine_request_order.install_switch` does (READ `gpu_engine/engine_request_order.py:147-156`) | no change on faint. The replacement's installation swaps | positions follow the installation; nothing is copied |

**`party_order`: CLOSED — option (a), completed permutation, W17 owner; W25 mandatory reuse** (`WIRE-RULINGS.md` Open §4). The design choice is closed; W17's wire proofs are still owed. Binding contract:
- **Order.** Each side's row is a permutation of `0..5`. Position 0 is the active member. A short party occupies a physical prefix, and its absent members keep their positions; a non-prefix party is refused.
- **Update.** `gpu_engine/party_order.py` holds the only swap. It runs once per actual installation: in the switch installation in `transition.py`, in `phazing.drag`, and in the expected-state mirror in `engine_whirlwind_callbacks.py`. Fainting, turn end, battle end and blocked drags change nothing. Baton Pass is an ordinary swap; the order is never copied as a volatile.
- **Invalid orders.** An installation of an absent, out-of-range or otherwise invalid member turns the whole row to −1. Nothing repairs it. A step that could reach Beat Up with an invalid order is refused through `invalid_actions` before any state changes.
- **Reading.** Consumers use `party_order.members`, which returns a safe index with separate presence and validity masks. −1 never reaches a gather.
- **Construction.** A constructor needs a trusted source of the current order: fresh construction, or a complete history of installations. Otherwise it refuses with `PARTY_ORDER_UNAVAILABLE`, `INVALID_PARTY_ORDER` or `PARTY_ORDER_HISTORY_UNAVAILABLE`. `active == 0` is not evidence of the identity order: after A→B→C→A the order is `[0,2,1,3,4,5]`.
- **Future identity.** Both sides' orders are always part of the completed future key. The native engine does not store the order, so its successor order is derived from native evidence or refused with `NATIVE_PARTY_ORDER_SUCCESSOR_UNAVAILABLE`. It is never copied from the JAX successor.

Background, as read before W17 (READ):
- `engine_request_order.Order.request_to_physical` is already an authoritative installed-switch permutation with exactly these semantics. Its docstring says it models Showdown's `switchIn` position swap (`gpu_engine/engine_request_order.py:1-8`). Its update is the swap at `:147-156`. Its initial value is the identity (`:88`).
- It is already given to some callbacks: `engine_execution_completeness.Context.party_orders` (`gpu_engine/engine_execution_completeness.py:199`), used by `engine_heal_bell_callbacks._prefix_order` (`gpu_engine/engine_heal_bell_callbacks.py:87-101`) and `engine_whirlwind_callbacks` (`:116-118`).
- But before W17 `gpu_engine/transition.py` did not reference it (grep for `party_order`, `engine_request_order` and `request_to_physical` in `transition.py`: no matches).
- It is per owner, carries stream identity and binding attestations, is optional (`party_orders` may be `None`), and its module calls itself "NOT ... rollout integration" (`engine_request_order.py:14-19`).

The two options were:
- (a) **chosen**: append `party_order` as above and add a cross-check test that it equals `request_to_physical` after the same installations; or
- (b) rejected: thread the two-owner `Order` into the step as Beat Up's authoritative source, and then not append `party_order`.

`Order` stays a separate ledger. The cross-check compares `where(position < team_size, party_order, -1)` with `request_to_physical` after the initial lead and every installation (M11d.R2); it is test-only (`tests/test_gpu_engine_gen3_w17.py`).

*(sixth pass)* **W25 rule on the absent-member sentinel** (reviewer, M12-accept verdict; `WIRE-RULINGS.md` M12.R9). M12's `party_order_moves` expects a full permutation (`callers.py:369-376`, reviewer citation, not re-opened here), while this row used −1 for absent slots. **Resolved by the closed choice above:** the row is now a completed permutation, and −1 appears only as a whole invalid row. A `-1` passed directly to `take_along_axis` can select the last physical member, so W25 still masks with the accessor's presence and validity before candidate formation, and proves it on a short party after switching. Full six-member inputs are unaffected.

**Collision check (READ of 1.1, 1.2 and this section).**
- No volatile bit is added, moved or renumbered. Bits 25-30 stay spare and bit 31 stays reserved.
- No existing counter or leaf is moved, renamed or renumbered.
- The new names `active_move_actions` and `party_order` are not used by any existing row in 1.1 or 1.2.
- Before W17, a grep of `gpu_engine/state.py` for both names found no match, so neither is an existing `BattleState` field. A grep of `gpu_engine/` for `active_move_actions` or whole-word `party_order` matched only `gated_moves.py` and `special_damage.py`, the module contract text that asks for these leaves. The plural `party_orders` is a different, existing name: the execution-context field and the benchmark-census attribute.
- `active_move_actions` is distinct from the existing `active_turns` and must not be merged with it (WIRE-RULINGS M11b.R2).

---

## 2. Simulator behaviour per member

### M09a: accuracy and identification
- **Lock-On** (`data/moves.ts:10401-10432`; Gen 3 accuracy 100, `data/mods/gen3/moves.ts:387-390`; Gen 4 `noCopy: false`, `data/mods/gen4/moves.ts:763-768`) (READ):
  - It fails if the user already has lockon (`:10410-10412`).
  - On hit, the user gets lockon with source = the target (`:10413-10416`). Duration is 2 (`:10419`).
  - While it lasts, the user's moves against that target ignore Invulnerability (`onSourceInvulnerability` returns 0, `:10420-10423`) and Accuracy (returns true, `:10424-10426`).
  - Gen 3 `tryMoveHit` applies both events (READ `data/mods/gen3/scripts.ts:322-327`, `:384`). For OHKO moves, `alwaysHit` is not set by Lock-On. The Accuracy event still runs after the OHKO level check (`:368-385`). So the OHKO level-fail branch still applies (INFERRED from `:371-376` running before `:384`). *(final read; superseded: `WIRE-RULINGS.md` X6. The OHKO block is skipped for a semi-invulnerable target, `:369`, so a lower-level user locked onto a Fly/Dig target is not level-failed.)*
- **Mind Reader** (`data/moves.ts:11905-11926`; Gen 3 accuracy 100, `data/mods/gen3/moves.ts:399-402`) (READ): identical to Lock-On (adds `'lockon'`).
- **Foresight** (`data/moves.ts:6098-6130`; Gen 3 accuracy 100, `data/mods/gen3/moves.ts:321-324`; Gen 4 flags, `data/mods/gen4/moves.ts:536-539`) (READ):
  - It sets volatile foresight on the target.
  - The target loses its Ghost immunity to Normal and Fighting (`onNegateImmunity`, `:6117-6119`).
  - A positive evasion stage counts as 0 (`onModifyBoost`, `:6120-6124`).
  - `onTryHit` fails against miracleeye (`:6109-6111`), which does not exist in Gen 3.
- **Odor Sleuth** (`data/moves.ts:13000-13018`; Gen 3 accuracy 100, `data/mods/gen3/moves.ts:462-465`) (READ): sets `'foresight'`, the same as Foresight.
- **Minimize** (`data/moves.ts:11927-11954`; Gen 4 evasion +1, `data/mods/gen4/moves.ts:906-911`) (READ):
  - Evasion +1 and volatile minimize.
  - The volatile doubles damage from `flags.minimize` moves (`onSourceModifyDamage` ×2, `:11940-11944`).
  - The volatile makes those moves always hit (`onAccuracy` returns true, `:11945-11950`).
  - Gen 3 `minimize` flag holders are Astonish, Extrasensory and Needle Arm (READ `data/mods/gen3/moves.ts:27-30,261-264,454-457`), and Stomp (per GEN3-PLAN R1 note; I did not open Stomp's flags).
  - In Gen 3 the ×2 is a `ModifyDamage` (final) modifier (READ `data/mods/gen3/scripts.ts:127`). `onSourceModifyDamage` runs in that event (INFERRED from the event name).

### M09b: residual volatiles
- **Ingrain** (`data/moves.ts:9614-9645`; Gen 4 residual 10/1, `data/mods/gen4/moves.ts:699-706`) (READ):
  - It heals `baseMaxhp/16` at residual order 10, subOrder 1.
  - It traps the holder (`tryTrap`), and drag-out returns null (`:9632-9639`).
  - The bit `ROOTED` already gates switching (READ `gpu_engine/state.py:244-252`).
- **Nightmare** (`data/moves.ts:12706-12734`; Gen 3 accuracy true, `data/mods/gen3/moves.ts:458-461`; Gen 4 residual 10/7, `data/mods/gen4/moves.ts:987-994`) (READ):
  - It fails unless the target is asleep (`onStart`, `:12719-12722`).
  - It deals `baseMaxhp/4` at residual 10/7.
- **Curse, Ghost form** (`data/moves.ts:3269-3311`; Gen 4, `data/mods/gen4/moves.ts:268-288`) (READ):
  - Gen 4 `onModifyMove`: a non-Ghost user gets `self` boosts atk+1, def+1, spe-1 and target self. A Ghost user against a Substitute loses the volatile and onHit.
  - Base `onTryHit` fails if the target already has curse (`:3291-3293`).
  - onHit: the user takes `directDamage(maxhp/2)` (`:3295-3297`).
  - Residual: `baseMaxhp/4` at 10/8 (Gen 4 `:283-286`).
  - Type is `???` (Gen 4 `:287`).
  - The engine placeholder is at `transition.py:1933` (GEN3-PLAN section 1 row 28; I did not open that line).
- **Memento** (`data/moves.ts:11630-11648`; Gen 3 accuracy true, `data/mods/gen3/moves.ts:395-398`) (READ):
  - Target atk −2 and spa −2. `selfdestruct: "ifHit"`.
  - No volatile. It needs no bit (it is in M09b only for scheduling).

### M09c: power markers
- **Charge** (`data/moves.ts:2267-2316`; Gen 3 removes the SpD boost, `data/mods/gen3/moves.ts:116-119`; removal rule, `data/mods/gen8/moves.ts:59-73`) (READ):
  - Electric `BasePower` ×2 (`onBasePowerPriority: 9`, `:2292-2298`).
  - It is removed after (AfterMove) or on abort (MoveAborted) of any move whose id is not `charge`.
- **Mud Sport** (base `pseudoWeather`, `data/moves.ts:12465-12498`, is replaced in Gen 5 by `volatileStatus: 'mudsport'`, READ `data/mods/gen5/moves.ts:579-596`. The Gen 4 condition then overrides with `noCopy: false`, `onAnyBasePowerPriority: 3` and `chainModify(0.5)` for Electric, READ `data/mods/gen4/moves.ts:966-979`):
  - It is a volatile on the user that halves every Electric move's base power, from either side, while the user is active (INFERRED from `onAnyBasePower`).
  - It has no duration.
- **Water Sport**: the same pattern, for Fire (READ `data/mods/gen5/moves.ts:967-984`, `data/mods/gen4/moves.ts:1495-1508`).
- **Rage** (`data/moves.ts:14556-14587`) (READ):
  - `self.volatileStatus: 'rage'`.
  - When the holder is hit by a non-Status move from another mon, Atk +1 (`onHit`, `:14573-14577`).
  - It is removed at the holder's next BeforeMove (priority 100).

### M09d (G8): Stockpile family
- **Stockpile** (`data/mods/gen3/moves.ts:591-610`) (READ): layers 1 to 3. `onRestart` fails at 3. No stat boosts in Gen 3: the boosts are added in Gen 6 (READ `data/mods/gen6/moves.ts:117-139`), and Gen 3 overrides the whole condition.
- **Spit Up** (`data/moves.ts:17669-17691`) (READ):
  - BP = layers × 100. It fails without stockpile (`onTry`).
  - It removes stockpile `onAfterMove`.
- **Swallow** (`data/mods/gen4/moves.ts:1353-1358` onTry; `data/mods/gen7/moves.ts:941-951` onHit) (READ):
  - It heals `modify(maxhp, [0.25, 0.5, 1][layers-1])`, then removes stockpile.
  - Gen 4 `onTry` fails without stockpile.

### M11d (G8): Fury Cutter
- Sources (READ): base `data/moves.ts:6311-6343`; Gen 4 BP 10 and multiplier cap 16, `data/mods/gen4/moves.ts:540-551`; Gen 3 `onHit: addVolatile`, `data/mods/gen3/moves.ts:325-330`.
- `basePowerCallback` adds the volatile if it is absent or `move.hit === 1`. For a single-hit move `move.hit` is 0 (READ `sim/dex.ts:320`), so the callback adds it only when it is absent.
- BP = clamp(10 × multiplier, 1, 160).
- Gen 3 onHit restarts it: multiplier doubles up to 16 (Gen 4 `onRestart`) and duration resets to 2.
- Trace (INFERRED from those lines): consecutive hits give 10, 20, 40, 80, 160. A miss skips onHit. The volatile then expires at the second residual after the last hit.

### F-CRIT / I3: Focus Energy
- Focus Energy (`data/moves.ts:5977-6006`) (READ): `onModifyCritRatio` +2. Crit representation: `g14_crit_ratio.md`.
- Lansat (`data/items.ts:3267-3286`; Gen 3 residual eat at 1/4, `data/mods/gen3/items.ts:153-163`) (READ): onEat adds focusenergy.

### M03: Defense Curl
- (READ `data/moves.ts:3428-3449`): Def +1 and volatile defensecurl (`noCopy`; restart returns null).
- Rollout's `basePowerCallback` doubles BP while the volatile is set (READ `data/moves.ts:15385-15387`). See G2.

### M08 / M15 bits
Torment, Imprison and Grudge: `g06_move_restriction.md`. Snatch and Magic Coat: `g10_callers_copy.md`.

---

## 3. Engine files each later batch touches, in order

1. **Module batch** (M09a-mod, M09b-mod, M09c-mod, M09d-mod, M11d-mod): a new file only (`markers.py`, `residual_volatiles.py`, `power_markers.py`, `stockpile.py`, `special_damage.py`). It defines its bit constants with the values in 1.1, its table builder from vocabulary names, and pure functions with unit tests.
2. **Wire batch**, in its wave:
   1. `gpu_engine/state.py`: append the leaves in 1.2 with defaults.
   2. `gpu_engine/transition.py`, in this order:
      - table assembly (`:89-123`);
      - move dispatch (the set site);
      - accuracy (`mechanics.accuracy_hit`, `gpu_engine/mechanics.py:132`) for Lock-On, Minimize and Foresight;
      - immunity for Foresight;
      - damage: power markers go into BasePower, Minimize into the final ModifyDamage stage. `mechanics.gen3_damage` has no final-stage multiplier parameter today (READ `gpu_engine/mechanics.py:39-90`, `:87`). The wire batch must add one, appended with default 1/1;
      - residual (Ingrain 10/1, Nightmare 10/7, Curse 10/8 through `gpu_engine/residual_order.py`, READ `:30-40`);
      - faint clears (`:3135-3148`);
      - turn-end clears (`:3213-3214`).
   3. `gpu_engine/entry.py` `depart`: the counter resets.
   4. `gpu_engine/baton.py:37-53`: the copy mask and copied leaves.
   5. `gpu_engine/move_proof_contract.py:1025-1048` and `move_proof._compare_full`: move the volatile from `NOT_COMPARED` to `MAPPED_VOLATILES` and map it.
   6. The three module lists (`chance_consumers.py:62`, `phase_d_chance.py:82`, `conditional_law.py:20`, READ).
   7. Ported fragment.
   8. The runner refreshes pins.

---

## 4. Open questions (G7/G8)

1. Do Charge, Rage, Curse, Grudge, Taunt and Fury Cutter really pass by Baton Pass? I inferred "yes" only from the missing `noCopy`. I did not read `copyVolatileFrom` in `sim/pokemon.ts`. Each owning batch must read it before adding the bit to `baton.py:42`.
2. Lock-On against a semi-invulnerable target: `onSourceInvulnerability` returns 0. I did not check whether 0 counts as falsy against `hitResult === false` at `data/mods/gen3/scripts.ts:322-323`. If it does, Lock-On lets a move hit Fly/Dig users (INFERRED). G3 and M09a must agree.
3. Mud Sport and Water Sport in Gen 3 are volatiles that end when the user leaves (INFERRED from the volatile form). I did not confirm that `onAnyBasePower` on a volatile fires for the opponent's moves while the holder is active.
4. Where Stomp's `minimize` flag comes from: I did not open its Gen 3 entry.
5. Whether Snatch and Magic Coat should be bits or turn-local leaves depends on M15's dispatch design (G10). Bits 23 and 24 are reserved for them either way.

---

## 5. PROPOSED, NOT APPROVED

> **Nothing in this section is allocated yet.** Section 5.0 is accepted by the module closure reviewer but is appended only by its named wire batch. *(fifth pass)* P1-P9 have moved to 5.0 (ACCEPTED). In 5.1 and 5.2 their rows are kept for the record and marked as moved. P14 (M12) is new in 5.1, PROPOSED. The rest of the section consists of proposals from the fix sessions that followed the module reviews (M03, M13, I4, M11a, M08, M01). A reviewer rules on them next, from the table in `WIRE-RULINGS.md` "Open design questions" (same P-numbers). Until a proposal is moved into section 1 by that ruling, no batch appends it to `BattleState`, draws it, or treats it as binding. Sections 1.1-1.3 above are unchanged: no existing bit, counter or leaf is moved, renamed or renumbered by this section.

Sources are the fix sessions' design tables. Each source names the design note that carries the details: `g02_locked_moves.md` section 2, `g10_callers_copy.md` sections 2.1-2.4, `g13_nature_quick_claw.md` section 2, `g06_move_restriction.md` section 2, `g01_multi_hit.md` section 3.3, and, for P10, the M11a fix session's proposal (`gpu_engine/formula_moves.py` `substitute_hit_exact`).

### 5.0 ACCEPTED BY THE MODULE REVIEWER, to be allocated by its wire batch

The module closure reviewer accepted these two (`WIRE-RULINGS.md` "Open design questions" items 2 and 3, X5, X22, M08.R3). They are **not yet in `BattleState`**. The named wire batch appends each one at the end of `BattleState` with its default in `empty_state` and `state_from_pool`, and moves its row into section 1 (1.2 for `disable_move`; `multihit_draws` is a saved draw leaf that `g01_multi_hit.md` 3.3 already names). No other batch appends them first.

| P | Leaf | Shape / dtype | Default | Allocated by (wire) | Meaning | Switch-out | Faint | Baton | Relation to an existing allocation |
|---|---|---|---|---|---|---|---|---|---|
| P11 | `disable_move` | [B,2,6] int32 | 0 (neutral) | W10-M08-wire | Disable's `effectState.move`, canonical id (Hidden Power ids fold to one) | 0 | 0 | no (`noCopy`) | Also reset to 0 at Disable's expiry. The existing `disabled` [B,2,6,4] (`state.py:50`) becomes derived from it and the existing `disable_counter` (1.2) |
| P12 | `multihit_draws` (saved copy of `multihit` cols 0-19) | [B,2,20] int32 | 0 (INFERRED: no default is stated by the reviewer or the proposal; W05 states it) | W05-M01-wire | the `multihit` stream `[B,2,20]` (salt 2645751) saved for a queued actor whose move runs in a resumed step; per-hit coordinate table in `WIRE-RULINGS.md` X22 | n/a (overwritten at suspension, read on resume) | n/a | n/a | G01 3.3 already shows this layout and names the leaf. Draw width: the whole `multihit` stream adds +40 coordinates per turn to the currently wired baseline (+16 over the prior 12-column proposal) |

*(fifth pass)* **ACCEPTED BY THE MODULE REVIEWER, allocated by its wire batch** (the reviewer's W03-split / amendment-closure verdict, section B; `WIRE-RULINGS.md` M03.R8, M13.R8, I4.R5). Same rule as above: not yet in `BattleState`; the named batch appends each one and moves its row into section 1 (or, for saved draw leaves, into G01 3.3, which already lists them).

| P | Leaf / coordinate | Shape / dtype | Default | Allocated by (wire) | Meaning | Switch-out | Faint | Baton | Reviewer's corrections / relation to existing allocations |
|---|---|---|---|---|---|---|---|---|---|
| P1 | `locked_move`, `locked_counter`, `locked_aux` (**reshape**) | [B,2,6,5] int32 | 0 | W06-M03-wire | per lock volatile slot (0 lockedmove, 1 rollout, 2 iceball, 3 uproar, 4 bide) | 0 (all slots) | 0 (all slots) | **copied**: live non-`noCopy` locks, with ordering and payload; the departing holder is cleared (`sim/pokemon.ts:1267-1288`, READ in this pass) | Slots ruled sound. Reshapes the 1.2 rows of the same names; their "at most one is active" and "see G2" Baton entries are superseded when W06 allocates |
| P2 | `locked_stamp`; `lock_clock` | [B,2,6,5] int32; [B,2,6] int32 | 0 | W06-M03-wire | insertion order of each lock volatile; the clock | 0 | 0 | copied (ordering) | Insertion stamps ruled sound; oldest-answerer order confirmed statically, simulator comparison still owed |
| P3 | `charge_stamp`, `recharge_stamp` | [B,2,6] int32 | 0 | W06-M03-wire (W07 reuses) | insertion stamps of the existing charge / recharge | zeroed with `charge_move` / `recharge_counter`; also cleared with their payload on abort / removal and expiry | same | *(eighth pass; G3 RULED by the module reviewer, `WIRE-RULINGS.md` M03.R10)* **copied with each live `twoturnmove` / `mustrecharge` payload** (charge identity, remaining duration, move-specific state; recharge duration), insertion order relative to the copied P1/P2 answerers preserved; the clock copied or consistently rebased so new locks sort later; no restamp or restart; an absent lock carries zero payload and stamp; the departing holder is cleared. `baton.py:37-48` copies the charge leaves but lacks recharge: add both stamps and the live recharge payload | Preserve the actual external recharge answer even though `LockedChoice.move = 0` is its transport representation. W06 owns the lifecycle; W07 reuses it |
| P4 | `lock_fatigue` coordinate; saved leaf **`lock_fatigue_draws`** | one per side; [B,2] int32 | n/a (overwritten at suspension) | W06-M03-wire; **registered before W06** | independent fatigue confusion length (2 + draw), bound 4, salt **4358898** | n/a | n/a | n/a | Completed by the ruling (salt and leaf named). Same suspension rules as the residual block. G01 3.3 row added |
| P5 | `mimic_restore` | [B,2,6,4] **int8** | -1 | W26-M13-wire | per slot: -1, or the PP the slot returns to Mimic with (0..16) | revert after `transform.revert`, then -1 | same | no | **int8 standardised**; writes explicitly cast; dtype tested. Replaces `mimic_slot` + `mimic_pp` (96 bytes per row) with 48: **net −48 bytes** |
| P6 | `pp_ups` | [B,2,6,4] int8, values {0,3} | from the set at team build | W26-M13-wire (W09 earlier if it needs it) | immutable constructor PP Ups | never | never | n/a | **Immutable through Sketch, Transform and switch.** `berries.py:155-168` is not a valid substitute; W09 consumes the contract or keeps those histories refused |
| P7a | `last_used_move`; `last_used_type` | [B,2,6] int32; [B,2,6] int8 | 0; 0 (= '???') | W26-M13-wire | Showdown `lastMoveUsed.id` and its type after ModifyMove | 0 | 0 | no | **Kept separate from W10's `lastMove` identity** (`last_move`, `state.py:52`) and from `last_attacked_move` |
| P7b | `conversion_type`; saved leaf `conversion_type_draws` | [B,2]; [B,2] int32 | n/a | W26-M13-wire | Conversion / Conversion 2 type pick, bound 12252240, salt 4472135 | n/a | n/a | n/a | **Conversion removed from G01's `caller_pick` before W26**; its own named suspended copy |
| P8 | `quick_claw_draw` | [B] int32 | **-1** | W21-I4-wire | saved `quick_claw` roll; -1 = no roll | n/a | n/a | n/a | Default changes 0 → -1 (G01 3.3 already names the leaf) |
| P14 *(sixth pass)* | `prev_attacked_move`; `prev_attacker` | [B,2,6] int32; [B,2,6] int32 | 0; -1 | W25-M12-wire | the move and source of the newest `attackedBy` entry whose source differs from `last_attacker`'s | 0 / -1 at the owner's switch-out (Baton Pass included), wherever `last_attacked_move` is cleared (`callers.clear_record`) | 0 / -1 | **no** | **ACCEPTED by the reviewer for W25 allocation** (M12-accept verdict; `WIRE-RULINGS.md` M12.R8): defaults 0 / -1, the existing proposed resets (also team build and every **actual** turn start, `callers.turn_start_trim`, not a request resume), no Baton copy. Retain the forced delayed-impact comparisons. Pairs the 1.2 rows `last_attacked_move` / `last_attacker`; 96 bytes per row (report's arithmetic, INFERRED) |
| P9 | `held_extra` coordinate; saved leaf **`held_extra_draws`** | [B,2,15]; [B,2,15] **int32** | 0 (INFERRED; not stated by the ruling. W21 states the construction default and reset sites, `WIRE-RULINGS.md` X28) | W21-I4-wire, or the first earlier batch that enables a held branch (W05, W08, W17; W03 refuses instead) | King's Rock hits 1-6, Focus Band hits 1-6, delayed, confusion, crash; salt 4242640 | n/a | n/a | n/a | **15 columns** (as `held_extra.py` implements); saved and restored through suspension; "not saved" rejected. 30 int32 per row; 70 combined per-turn M01/I4 coordinates |

### 5.1 Proposed per-mon and per-side leaves and counters

| P | Leaf | Shape / dtype | Default | Owner (wire) | Meaning | Switch-out | Faint | Baton | Relation to an existing allocation |
|---|---|---|---|---|---|---|---|---|---|
| P1 | `locked_move`, `locked_counter`, `locked_aux` (**reshape**) | [B,2,6,5] int32 | 0 | M03 (W06) | per lock volatile slot (0 lockedmove, 1 rollout, 2 iceball, 3 uproar, 4 bide): move id, `duration`, `trueDuration`/`hitCount` | 0 (all slots) | 0 (all slots) | **copied** (proposed; G2 1.1a) | **Reshapes** the 1.2 rows of the same names, which are [B,2,6] and say "at most one is active". Approval amends those rows |
| P2 | `locked_stamp` | [B,2,6,5] int32 | 0 (absent) | M03 (W06) | insertion order of each lock volatile, from `lock_clock` | 0 | 0 | copied | new name |
| P2 | `lock_clock` | [B,2,6] int32 (counter) | 0 | M03 (W06) | +1 per LockMove volatile added; **not** reset at per-slot removal | 0 | 0 | copied | new name |
| P3 | `charge_stamp`, `recharge_stamp` | [B,2,6] int32 | 0 | M03 (W06) | insertion stamp of the existing charge / recharge, for the oldest-answerer rule | zeroed with `charge_move` / `recharge_counter` | same | ~~not stated by the proposal (OPEN)~~ *(eighth pass)* copied with the live payload (G3 ruled; 5.0 governs) | pairs the existing `charge_move` (`state.py:57`) and `recharge_counter` (`state.py:95`) (READ grep) |
| P5 | `mimic_restore` | [B,2,6,4] int8 | -1 | M13 (W26) | per slot: -1, or the PP the slot returns to Mimic with (0..16) | revert after `transform.revert`, then -1 | same | no | **Replaces** the 1.2 rows `mimic_slot` and `mimic_pp`. The old and new must not coexist |
| P6 | `pp_ups` | [B,2,6,4] int8, values {0,3} | from the set at team build | M13 (W26); read by I1's `berries.py` | immutable constructor PP Ups per slot | never | never | n/a | new name. Overlaps in meaning with the Transform PP-Up inference that `engine_device_observation.py:117,412` describes (READ grep): one authority must be chosen |
| P7a | `last_used_move` | [B,2,6] int32 | 0 | M13 (W26) | Showdown `lastMoveUsed.id` | 0 | 0 | no | new name. **Distinct** from the existing `last_move` (`state.py:52`, "diagnostic caller identity") and from 1.2's `last_attacked_move` |
| P7a | `last_used_type` | [B,2,6] int8 | 0 (= '???') | M13 (W26) | `lastMoveUsed.type` after ModifyMove | 0 | 0 | no | new name |
| P8 | `quick_claw_draw` | [B] int32 | **-1** | I4 (W21) | saved `quick_claw` roll for the turn; -1 = no roll | n/a | n/a | n/a | already named in G01 3.3 as `quick_claw`'s saved leaf. Only the default changes (0 → -1) |
| P10 | `substitute_deficit` | [B,2,6] int32, 0..99 | 0 | M11a (W03) | 100·ceil(R) − 100·R for the exact remaining Substitute HP R | 0 (wherever `substitute_hp` is cleared) | 0 | copied with `substitute_hp` | *(seventh pass)* **REJECTED: zero added Substitute storage** (`WIRE-RULINGS.md` X23, decided by the owner, 17 December 2026, item 71). `substitute_hp` (`state.py:66`) stays the existing whole-number Substitute HP; Psywave truncates against it under the named difference G3-PSYWAVE-INTEGER-SUBSTITUTE. Nothing here is allocated, and no other Substitute leaf replaces it |
| P14 *(fifth pass)* | `prev_attacked_move` | [B,2,6] int32 | 0 | M12 (W25) | the move of the newest `attackedBy` entry whose source differs from `last_attacker`'s | 0, at the owner's switch-out (Baton Pass included), wherever `last_attacked_move` is cleared (`callers.clear_record`) | 0 | **not copied** | new name; pairs the 1.2 rows `last_attacked_move` / `last_attacker`. Also 0 at team build, and 0 for every mon at each **actual** turn start (`callers.turn_start_trim`), not at a request resume. Persistent state, no chance content, no saved stream. *(sixth pass)* **ACCEPTED; moved to 5.0**. Allocated by W25 (`state.py`, `caller_wire.py`) |
| P14 *(fifth pass)* | `prev_attacker` | [B,2,6] int32 | -1 (otherwise an opposing party index) | M12 (W25) | that entry's source | -1, same resets as `prev_attacked_move` | -1 | **not copied** | new name. Same resets and status as the row above. Together the two rows add 2 × 12 int32 = 96 bytes per battle row (the report's arithmetic, INFERRED) |

*(fifth pass)* Rows P1, P2, P3, P5, P6, P7a and P8 above (and P4, P7b, P9 in 5.2) are **ACCEPTED** and **moved to 5.0**. *(sixth pass)* So are the two P14 rows. Where 5.0 records a correction, 5.0 governs: P5 int8 with net −48 bytes; P6 immutable; P7b out of `caller_pick`; P4's salt and leaf; P9 at 15 columns, saved.

### 5.2 Proposed chance coordinates and saved draw leaves (allocation belongs in G01 3.3)

| P | Coordinate / saved leaf | Shape | Bound | Salt | Saved | Draw width per turn | Relation to an existing allocation |
|---|---|---|---|---|---|---|---|
| P4 | `lock_fatigue_draw` | one per side | 4 | **none proposed** | yes, "with the residual block" (leaf not named; INFERRED [B,2]) | +2 | overlaps in meaning `draws[s][7]` (confusion length 2 + d), which the proposal keeps for start draws only |
| P7b | `conversion_type` / `conversion_type_draws` | [B,2] / [B,2] int32 | 12252240 | 4472135 | yes | +2 | G01's `caller_pick` row still lists Conversion and Conversion 2. They must be removed if P7b is approved |
| P9 | `held_extra` | [B,2,15] int32 | cols 0-5: 100; 6-14: 10 | 4242640 (already reserved in G01) | *(final read: corrected from "no")* **yes**: whichever width is approved has a named saved `[B,2,N]` row restored on resume (`WIRE-RULINGS.md` X17, M01.R5, X22; `g01_multi_hit.md` 1.1b, 3.3). The proposal's "not saved" is rejected. At 15 wide the saved row adds **30 int32 per battle row** | +30 for the stream; +4 over the 13-wide draft | fills G01's reserved row. G01 distinguishes the ruled 13 columns from the 15 that `held_extra.py:175-181` implements (no longer TBD). The module reviewer's Design 2 ruling counts I4's **13-column** row (+26; 66 combined with `multihit`); at 15 wide the combined figure is **70**. The width stays PROPOSED |

P12 (`multihit` cols 12-19 and `multihit_draws`) moved to 5.0 after the module closure review.

*(fifth pass)* P4, P7b and P9 moved to 5.0 (ACCEPTED). P4 is completed with salt 4358898 and the saved leaf `lock_fatigue_draws [B,2]`. P9 is ruled at 15 columns, saved as `held_extra_draws [B,2,15] int32`.

P11 (`disable_move`) moved to 5.0 after the module closure review.

### 5.3 Collision check

(Written before the closure review. Its findings still hold for 5.0 and 5.1-5.2 together: moving P11 and P12 to 5.0 changes their status, not their names, shapes or salts. P10's row is now OWNER DECISION PENDING; whichever option the owner chooses must be re-checked here, because the reviewer's exact rule adds private storage different from `substitute_deficit`.)

How it was checked:
- READ section 1.1 (bits 0-24, spare 25-30, reserved 31), 1.2 and 1.3 above.
- READ `g01_multi_hit.md` 3.1 and 3.3 (streams and salts).
- Grep of `gpu_engine/state.py`, which found no field named `locked_stamp`, `lock_clock`, `charge_stamp`, `recharge_stamp`, `mimic_restore`, `pp_ups`, `last_used_move`, `last_used_type`, `conversion_type`, `quick_claw`, `disable_move`, `substitute_deficit`, `multihit_draws`, `lock_fatigue` or `held_extra`.
- READ of the `state.py` field list at `:33-116`.

*(fifth pass)* Re-check after the reviewer's rulings (READ: a grep of `gpu_engine/state.py` for `prev_attack`, `lock_fatigue`, `held_extra_draws`, `conversion_type`, `mimic_restore`, `pp_ups` and `last_used` found no match; a grep of `gpu_engine/` for `4358898` found only the M03 module docstring that records the ruling, `locked_moves.py:88`):
- **Salts:** 4358898 is now **claimed by P4** (`lock_fatigue`). It was G01's only listed spare, so G01 lists no spare now. P7b's 4472135 is registered in G01 3.3 with P7b's acceptance. No two streams share a salt.
- **Names:** `lock_fatigue_draws`, `held_extra_draws`, `prev_attacked_move` and `prev_attacker` collide with no existing field and no other proposal.
- **Domain change:** `bide_source` (1.2) gains the value 6. No other leaf uses that encoding.
- **Overlaps resolved by the rulings:** P1/P2 Baton (copied), P7b versus `caller_pick` (Conversion removed), P4 versus `draws[s][7]` (independent coordinate). ~~**Still open:** P3's Baton treatment;~~ *(eighth pass)* P3's Baton treatment is **resolved** (G3: both live stamps copied with their payloads, `WIRE-RULINGS.md` M03.R10; 5.0). **Still open:** P6 versus the Transform PP-Up inference in `engine_device_observation.py` (the ruling makes `pp_ups` the authority; the observation path is not re-checked here).
- **Storage of the accepted items** (the proposals' and ruling's counts, not measured): per mon +18 int32 (P1, P2) and +2 int32 (P3); per battle row +1 (P8), +12 (P11), +40 (P12), +2 (P7b saved), +2 (P4 saved), +30 (P9 saved) int32, +48 (P6) and +60 (P7a) bytes, and **−48 bytes** (P5). *(sixth pass)* ACCEPTED P14 adds 96 bytes per row (the report's arithmetic, INFERRED). P10 / X23 is pending.

Findings:
1. **Bits: no collision.** No proposal asks for a volatile bit. Bits 25-30 stay spare and bit 31 stays reserved. The third review confirmed M03 on bit 11, M13 touching only bits 1 and 8, and I4 on none.
2. **Names: no collision.** No two proposals want the same leaf name. No proposed name is an existing `BattleState` field (grep above).
3. **Salts: no collision.** The salt 4472135 (P7b) is not among the other salts G01 lists: 271828, 1618033, 1414213, 314159, 982451653+n, 1732050, 2236067, 2449489, 2645751, 2828427, 3162277, 3316624, 3464101, 3605551, 3741657, 3872983, 4123105, 4242640, and 4358898 (now P4's `lock_fatigue`). P9 uses the salt G01 reserved for it. P12 uses the existing `multihit` salt.
4. **Overlapping meaning, which the reviewer must rule on:**
   - P1 reshapes three 1.2 rows and drops their "at most one is active" rule.
   - P5 replaces two 1.2 rows (`mimic_slot`, `mimic_pp`).
   - P10 would have redefined `substitute_hp`; *(seventh pass)* it is **rejected** (`WIRE-RULINGS.md` X23): `substitute_hp` keeps its whole-number meaning.
   - P11 makes `disabled` derived (now accepted, 5.0).
   - P7b takes Conversion and Conversion 2 out of `caller_pick`.
   - P6 supersedes the Transform PP-Up inference.
   - P7a must stay distinct from `last_move` and `last_attacked_move`.
   - P4's purpose is to stop sharing `draws[s][7]`.
5. **Baton:** the locks (P1/P2) are copied, as ruled (`WIRE-RULINGS.md` M03.R6, R8); the "see G2" entries in 1.2 are superseded when W06 allocates P1, and W06 adds an M03 row to X8. ~~**P3's Baton treatment of the charge / recharge stamps stays OPEN** (not stated by the ruling).~~ *(eighth pass)* **P3's Baton treatment is RULED (G3):** each live `twoturnmove` / `mustrecharge` payload is copied with its `charge_stamp` / `recharge_stamp`, preserving insertion order relative to the copied P1/P2 answerers, without restamping; the departing holder is cleared (`WIRE-RULINGS.md` M03.R10). W06 adds the M03 row, with both stamps and the recharge payload, to X8.
6. **Storage, if all were approved** (counts from the proposals' tables, not measured; P11 and P12 are now accepted, 5.0; *(seventh pass)* P10 is rejected and adds **zero** Substitute storage, `WIRE-RULINGS.md` X23):
   - per mon: +18 int32 (P1, P2) and +2 int32 (P3);
   - per battle row: +1 (P8), +12 (P11), +40 (P12 saved), +2 (P7b saved), +2 (P4 saved, INFERRED) and *(final read)* +30 (P9's saved row at 15 wide) int32, and +48 (P6) and +60 (P7a) bytes;
   - *(final read: corrected from "net 0")* P5 is **−48 bytes** per battle row at int8 (`[B,2,6,4]` int8 = 48 bytes, replacing `mimic_slot` + `mimic_pp`, two `[B,2,6]` int32 = 96 bytes, 1.2); if int32, 192 bytes, **+96**.
   - Chance coordinates per turn: +2 (P4), +2 (P7b), +30 (P9; +4 over its draft) and +16 (P12).
