# Gen 3 wave 1 (pilot: W13, W15): integration manifest and reversibility

Scope: the wave-1 closure verdict's gate **"Integration manifest and reversibility"** on `gen3/int-wave1` at
`eddbfb4585d077f0ad41acfb0d1432f6cbaa54f4`. The gate asks for: the frozen allocation; the standalone verdicts and the
**actual** integration order; consecutive predecessor digests; latest-first reconstruction; reversed-order and
dropped-edit negatives; per-step planner partitions and conditioned identities; refusal-retirement reconciliation; and
complete intermediate layouts with round-trip and rejection evidence.

**Round-2 ruling.** The wave-1 round-2 review at `5eb6a88870` (verdict: AMEND; wave 1 is not yet closed) accepted the
frozen values of sections 2 and 5 by name, and accepted the actual three-step chain plus the complete reconstructed
logical layouts as a **pilot-wave exception, with no re-cut** (section 8, FINDING 1). This exception is not repeated:
from W05 onward, complete integration boundaries are required. The same review accepted all 48 source-pin sites; they
were applied as one reviewed refresh in the dedicated pin commit after `5eb6a88870`. The items that remain open are
listed in section 8.

Every entry below can be reproduced from the tree, by a named test in `tests/test_gpu_engine_gen3_int_wave1_manifest.py`
(written "test `Class.test_name`") or by a named command. A value that only a run can produce is marked
**TO BE FILLED BY RUN** with its command. No digest in this file was invented. The author ran nothing: no test, Python
or git. Line numbers are as read on 17 December 2026, while other sessions were editing other files in this worktree,
so some of them may have moved since.

The first execution of the tests (unmodified source) gave 11 errors, all with the same message: "expected one
saved-bank mapping in _complete_key, found 2". That was a defect in the test's reader, not in the tree. See "The two
saved-bank dicts in `_complete_key`" in section 0. The repaired reader has not been run.

## 0. What the terms mean on this branch

| Term in the gate | What it is here | Where (READ) |
|---|---|---|
| "the allocation" | Named, ordered **structures** that the wave appended to: `BattleState` fields; `ChanceInputs` fields; `MoveTable` fields; `finite_law.COORDINATES`; the Baton history's `SUSPENSION_FIELDS`; the storage generations (`STATE_SCHEMAS`); the conditioned key's saved banks and the `_complete_key` signature; `ordinary_law.JAX_ONLY_CHANCE`; the planners' `random_power` readers and `residual_ties` kinds and refused columns. The invariants that must **not** change are `conditioned_future.CAPSULE_FIELDS` (the Rust v1 wire), `ordinary_law.NATIVE_STEP_CHANCE` and the five positional `_complete_key` parameters | `gpu_engine/state.py:32-132`; `gpu_engine/transition.py:57-98`, `:483-497`; `gpu_engine/finite_law.py:39-60`; `gpu_engine/engine_baton_pass_callbacks.py:34`; `gpu_engine/finite_gameplay_comparison.py:31-75`; `gpu_engine/conditioned_future.py:18-22`, `:240-254`; `gpu_engine/ordinary_law.py:103-104`; `gpu_engine/chance_consumers.py:163-166`, `:199`, `:213` (the same in `gpu_engine/phase_d_chance.py:221-224`, `:258`, `:272`) |
| declared delta | For each integration step, the names appended to each structure. This follows the earlier batches' pattern: a declared edit is applied in order, each edit must match exactly, and any other change fails (`tests/gpu_engine_pin_move_deltas.py:1-7`, `:244-252`; W03b's `RANDOM_POWER_EDITS` applied after `SHED_SKIN_CHANCE` in `tests/test_v5_54pin_composition.py:19-52`). Here the edits are appends to structures, not byte replacements | the test's `DELTAS` |
| predecessor digest | Earlier batches used independent *stream* references produced at the predecessor commit: W13's `PREDECESSOR_STREAM_REFERENCE` from `34576d9e8c` (`tests/test_gpu_engine_gen3_w13.py:718-756`), reused by `tests/test_gpu_engine_gen3_int_wave1.py:47-72`. For layouts, this manifest defines each step's record as the step name, its commit, the **predecessor record's digest**, the step's layout, its planner partitions and its conditioned identity. The digest is the SHA-256 of canonical JSON | the test's `step_records` |
| planner partition | `finite_law.partition(bound, observations)`: the cells of one coordinate under the declared observations (`gpu_engine/finite_law.py:124-133`). `Axis` / `Plan` enforce that every coordinate is present once, in canonical order (`:136-179`) | the test's `partition_summary` |
| conditioned identity | The key of a suspended future: `conditioned_future._complete_key` joins the physical key, the capsule and the saved banks (`gpu_engine/conditioned_future.py:240-254`). The capsule is the native v1 wire (`:18-22`). The body of `_complete_key` holds **two** dicts keyed by `SAVED_*` constants, and only one of them is the key composition; see "The two saved-bank dicts in `_complete_key`" below | the test's `conditioned_identity`; the reader `complete_key_layout` |
| refusal retirement | A named refusal code that leaves the tree when its cause is bound, a code renamed with no alias, and a ported-fragment `retires` entry (`gpu_engine/ported/m09b.json:16`) | section 6 |
| complete intermediate layout | A storage generation in `STATE_SCHEMAS` that equals an intermediate `BattleState`. It must decode, a current root must round-trip, and partial or misplaced layouts must refuse (wave plan v3.1 section 5; `docs/gen3/WIRE-RULINGS.md:1511`) | section 7 |

### The two saved-bank dicts in `_complete_key`

The tree has two dict displays keyed by `SAVED_*` constants inside `_complete_key`. Both are there on purpose, and they
do different jobs:

| Dict | Where (READ) | What it is |
|---|---|---|
| `{SAVED_RESIDUAL_TIES: saved_residual_ties}` | `gpu_engine/conditioned_future.py:249` | A **validator input**. `_saved_residual_ties(data)` takes a data mapping and reads the bank from it (`:66-77`), as it does on every other call (`:115`, `:183`, `:231`, `:315`, `:361`). Here it re-validates the required keyword-only argument, "so no caller can key a malformed or partial bank" (`:247-248`). It names one bank and is not part of the key. It arrived with the W13 binding's keyword-only argument (INFERRED from that comment and from `DELTAS['W13-binding']`; the git test checks the step's layout, not this dict) |
| `{SAVED_BLOCK: …, SAVED_CURE: …, SAVED_RANDOM_POWER: …, SAVED_RESIDUAL_TIES: …}` | `gpu_engine/conditioned_future.py:251-253` | The **saved-bank key mapping**: the `"saved"` entry passed to `mapping._flat`. Its keys, in order, are the banks joined into the suspended key: `effect_draws`, `shed_skin_draws`, `random_power_draws`, `residual_tie_draws` (`:30-41`) |

This is not a duplicate from the merge. There is exactly one key mapping, and the validator input names a bank that
the mapping also keys. On its first run the reader counted every `SAVED_*`-keyed dict, so it found 2 and raised in
every test that reads the current layout (11 errors). The reader (`complete_key_layout`) now models both kinds:
- it reads the bank order from the single key mapping;
- it accepts a dict as a validator input only when it names one bank, is the only argument of a `_saved_*` call, and
  names a bank the mapping keys.

It still refuses a second key mapping, a one-bank dict passed anywhere else, a multi-bank validator input, a validated
bank that is not keyed, and a bank keyed twice (test `CompleteKeyReaderTests`). The structure it produces,
`key_banks`, is the same as before, and so is every declared delta.

## 1. Frozen allocation (wave plan v3.1, section 4, wave 1, copied verbatim)

| Batch | Name | Kind | Type / shape | Bound | Salt | Position | Reset / Baton / suspension | Source |
|---|---|---|---|---|---|---|---|---|
| W13 | `residual_ties` | ChanceInputs | int32 `[B,8]` | 2 | 3872983 | CI 9 | drawn per step. **(v3.1) Columns FROZEN: 0 Ingrain, 1 Nightmare, 2 Curse, 3 Uproar, 4 Taunt, 5 Disable, 6 delayed order-11 pair, 7 spare.** Earlier residual tie sources preserved | G01:166; V-PLAN3:23 |
| W13 | `residual_tie_draws` | saved leaf | int32 `[B,8]` | — | — | BS 82 | saved (amended policy); default 0; no Baton | G01:166 |
| W13 | bits 3, 18, 19 | existing bits | — | — | — | existing | Baton copies 3, 19; faint clears 3, 18, 19. **(v3.1)** Nightmare (18) cleared on every sleep cure and new sleep start | WR M09b.R1 |
| W15 | `random_power.{side}` | planner coordinate | — | raw 30300 | 2828427 | existing CI 8 | refined by 100, 10, 101, 3; budget overflow refuses the whole root | V-W03b:35,41 |

Against the tree, test `FrozenAllocationTests.test_wave1_rows` checks the following. `residual_ties` is CI 9 and
`random_power` is CI 8 (`transition.py:483-497`). `residual_tie_draws` is BS 82 (`state.py:132`). The values
`RESIDUAL_TIES_SALT = 3872983`, `RESIDUAL_TIES_COLUMNS = 8`, `RESIDUAL_TIES_BOUND = 2` and
`RESIDUAL_TIE_COLUMN = {ingrain 0, nightmare 1, curse 2}` are at `transition.py:514-517`. The values
`RANDOM_POWER_SALT = 2828427` and `RANDOM_POWER_BOUND = 30300` are at `random_power.py:59-60`. The bits are
`ROOTED = 8` (`state.py:17`), `NIGHTMARE = 1 << 18` and `CURSED = 1 << 19` (`residual_volatiles.py:58-59`).
`BATON_COPY = ROOTED | CURSED`, so Nightmare is never copied (`:84`). `FAINT_CLEAR` is all three (`:87`).

Test `test_both_planners_hold_the_same_structures` checks that the two planners agree. The rule that no consumer reads
a field by position is **not** checked here; see section 9.

## 2. Standalone verdicts (by name; the texts are not in this repository)

| Batch | Verdict, as recorded in the tree | READ |
|---|---|---|
| W13 (M09b wire) | Module verdict: ACCEPT. Wave-batches verdict of 17 December 2026: W13 **amend**. Pilot-amendments verdict: wave 1 cleared with named changes (where it corrects the wave-batches verdict, the later text binds). Binding W13 rulings: items 1-5 | `docs/gen3/WIRE-RULINGS.md:646-648`, `:1525`, `:1541-1546` |
| W15 (M11c wire) | Module verdict: ACCEPT. Wave-batches verdict: W15 **accepted with named changes**. Binding W15 rulings: items 1-5 | `docs/gen3/WIRE-RULINGS.md:93-95`, `:1525`, `:1534-1539` |
| Wave 1 integration | Wave-1 closure verdict on `eddbfb4585`: **AMEND, not closed** (this manifest answers its second gate) | (reviewer's verdict; not in the tree) |

The integration base and the two standalone batch heads that were merged are given by
`git rev-parse 2effffe5cd99ba4044d620488d910ceb45c6f0b4^1 2effffe5cd99ba4044d620488d910ceb45c6f0b4^2 4bda9fbbb7507555d3c64f54840c79109b1d0c87^2`.
The values in `FROZEN_COMMITS` were accepted by name in the wave-1 round-2 review (section 3):

| Key | Accepted value | Revision |
|---|---|---|
| `base` | `a9d9c3e766ba2421c2d8dbb122357cc9b3ab19ea` | `2effffe5c^1` |
| `W13 head` | `6bb2b6777c4807e61815b3af45d3da95e5e5f226` | `2effffe5c^2` |
| `W15 head` | `186e709476d4e9124964676e91696cd1dd42ef8b` | `4bda9fbbb^2` |

Test `GitHistoryTests.test_frozen_commits` compares `git rev-parse` of each revision with these values. W13's own test
names its predecessor as `34576d9e8c`, the parent of the W13 wire commit `e8aacd551`
(`tests/test_gpu_engine_gen3_w13.py:721`). Whether that commit is also the first parent of the W13 merge is answered
by the same command.

## 3. Actual integration order

First-parent order of `gen3/int-wave1` through the reviewed head, from the package's commit list. Test
`GitHistoryTests.test_actual_first_parent_order` checks it with
`git rev-list --first-parent --reverse 2effffe5c^1..eddbfb4585`.

| # | Commit | Subject | Changes a structure of section 0? |
|---|---|---|---|
| 1 | `2effffe5c` | Merge gen3/wave-W13 (M09b) | **yes: step "W13"**. INCOMPLETE historical step (not an executable closure point) |
| 2 | `4bda9fbbb` | Merge W15 | **yes: step "W15"**. INCOMPLETE historical step (not an executable closure point) |
| 3 | `5277e85e4` | Integrate wave-1 chance streams, mirrors, compatibility layer (subject abbreviated) | **yes: step "W13-binding"** |
| 4-13 | `05aeeff47` … `eddbfb458` | Pressure rules, table-gate leaves, test repairs, manifest v2 | no (INFERRED from the session reports' file lists; checked per commit by `test_each_step_commit_has_exactly_the_declared_layout`) |

The wave plan's order is W13, then W15 (wave plan v3.1 section 3; `docs/gen3/WIRE-RULINGS.md:1494`). The **actual**
order differs: W13 was merged, then W15, and only then was W13's chance coordinate bound into the planners, the
conditioned key, storage and the Baton history (step "W13-binding"). See FINDING 1 in section 8.

## 4. Declared deltas per step (appends only)

Base = the first parent of the W13 merge. The test's base literals are W13's frozen `PRE_W13_BATTLE_STATE` (82 names),
`PRE_W13_MOVE_TABLE` (37) and `PREDECESSOR_STREAM_FIELDS` (9) from `tests/test_gpu_engine_gen3_w13.py:118-143`,
`:754-755`. Everything else is restated independently in the test's `BASE`.

| Step | Structure | Appended names (in order) | Position after the append |
|---|---|---|---|
| W13 | `BattleState` | `residual_tie_draws` | 82 |
| W13 | `ChanceInputs` | `residual_ties` | 9 |
| W13 | `MoveTable` | `residual_volatiles` | 37 |
| W15 | `MoveTable` | `random_power` | 38 |
| W15 | planner `random_power` readers | Magnitude `v % 100`, Present `v % 10`, Tri Attack `v % 3` (after Psywave `v % 101`) | — |
| W13-binding | `finite_law.COORDINATES` | `residual_ties.0` … `residual_ties.7`, bound 2 | after `random_power.1` |
| W13-binding | `SUSPENSION_FIELDS` | `residual_tie_draws` | after `random_power_draws` |
| W13-binding | storage generations | `residual_tie_draws` (the complete W03b layout becomes `PRE_RESIDUAL_TIES_FIELDS`) | newest |
| W13-binding | conditioned key saved banks | `residual_tie_draws` | after `random_power_draws` |
| W13-binding | `_complete_key` keyword-only | `saved_residual_ties` | — |
| W13-binding | `JAX_ONLY_CHANCE` | `residual_ties` | after `random_power` |
| W13-binding | planner `residual_ties` kinds | `ingrain:0`, `nightmare:1`, `curse:2` | — |
| W13-binding | planner refused columns | `1`, `2` | — |

Which commit carries which append is READ for the current tree. The split between `2effffe5c` and `5277e85e4` is
INFERRED from the integration report for `5277e85e4`, which lists as **new** in that item the coordinate registration, the
conditioned bank and keyword, the storage generation, the Baton field, the JAX-only entry and the planner predicate
and constants. Test `GitHistoryTests.test_each_step_commit_has_exactly_the_declared_layout` checks it per commit for
every structure except the planners'.

## 5. Predecessor digests, reconstruction and negatives

| Step | Commit | Predecessor digest | Step digest |
|---|---|---|---|
| base | `2effffe5c^1` | none | `0d9dba4f119669d88db47b40aa2a352afbdf26efec1f00790b843a42b9c9892b` |
| W13 | `2effffe5c` | the base's digest | `bf3dd3d791a66363497adfcae5f4afa58f7952a9324f039ff8a0e6a6d84f0d4e` |
| W15 | `4bda9fbbb` | W13's digest | `0c9deada74dba8060b04a73683e1ec4ef9c3fda3350ef088656a50495ef63502` |
| W13-binding | `5277e85e4` | W15's digest | `c44060ee51e3e26a1da1c3f9af5e4d765dafa85161ab5a1bff945a0f56e4dee3` |

These are the `FROZEN_STEP_DIGESTS` accepted by name in the wave-1 round-2 review (section 3). The command that prints
them is `python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest --print-digests`; test
`PredecessorDigestTests.test_frozen_step_digests` compares its records with these values. The W13 and W15 rows are
INCOMPLETE historical steps (section 8, FINDING 1): their records stay frozen as history, not as bound laws.

Evidence (tests in `tests/test_gpu_engine_gen3_int_wave1_manifest.py`):
- `ChainTests.test_the_actual_chain_composes_and_reconstructs_latest_first`. The base plus the deltas in the actual
  order equals the tree. Removing the steps latest first from the tree yields every intermediate layout and ends
  exactly at the frozen base. The W13-only layout is checked name by name against W13's frozen literals.
- `ChainTests.test_reversed_orders_are_rejected`. The fully reversed order, and every order that puts W15 before W13,
  is rejected by the same checker. A step's names must be the **tail** of each structure when it is removed.
- `ChainTests.test_commuted_disjoint_steps_are_told_apart_only_by_the_step_digests`. "W13-binding" touches no
  structure that W13 or W15 touches. Moving it earlier reaches the same tree, which the layout checker cannot see.
  The step digests differ, so the frozen digests and the per-commit git test pin the actual order.
- `ChainTests.test_every_dropped_edit_is_rejected`. Each whole edit, each single name of each edit, and each whole
  step is dropped in turn. Every case is rejected.
- `ChainTests.test_an_undeclared_change_in_the_tree_is_rejected`. An extra append to any structure (invariants
  included), or a swap of the last two `BattleState` fields, is rejected.
- `ChainTests.test_invariants_are_never_in_a_delta`. The native wire and the six-field request cannot be appended to.
- `ChainTests.test_dropping_a_sibling_regenerates_positions`. Without W15, W13's positions are unchanged. Without W13,
  W15's `MoveTable` row moves to 37 (wave plan v3.1 section 5: dropping a sibling means mechanical regeneration).
- `PredecessorDigestTests.test_consecutive_predecessor_digests_link` and
  `test_a_broken_link_or_edited_record_is_rejected`. Each record names the previous record's digest. A relinked,
  edited or reordered chain is rejected.

## 6. Per-step planner partitions, conditioned identities and refusal reconciliation

Cell counts come from `finite_law.partition`. The number per reader is that reader's observation alone. "all" is
every reader of that step together.

| Step | `random_power.{s}` (bound 30300) | `residual_ties` columns | `_complete_key` keyword-only | saved banks in the key |
|---|---|---|---|---|
| base | all 101; Psywave 101 | no coordinate | none | effect, shed_skin, random_power |
| W13 | all 101; Psywave 101 | **no coordinate**: refused as `RESIDUAL_TIES_COORDINATE_UNREGISTERED` | none (**`residual_tie_draws` unbound**: refused as `SAVED_RESIDUAL_TIES_UNBOUND`) | effect, shed_skin, random_power |
| W15 | all 30300; Psywave 101, Magnitude 100, Present 10, Tri Attack 3 | as W13 | as W13 | as W13 |
| W13-binding (= tree) | as W15 | 0: 2 cells (identity); 1, 2: whole-root refusal `RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED`; 3-7: 1 cell (inactive, reserved) | `saved_residual_ties` | + residual_tie_draws |

Each modulus divides 30300, so every partition has equal-mass cells. The four moduli together separate all 30300 raw
values. Each step refines the one before it. The tests are `PerStepPlannerAndIdentityTests.test_planner_partitions_per_step`,
`test_each_step_refines_its_predecessor_with_equal_masses`, `test_conditioned_identities_per_step` and
`test_each_step_binds_or_refuses_every_new_saved_bank_and_stream`. The last one requires that, at every step, each new
saved leaf is either in the key or has its unbound refusal live, and each new stream either has coordinates or has
its unregistered refusal live.

The capsule (`CAPSULE_FIELDS`, the Rust v1 wire) and the six-field native request are the same at every step. This is
W13 ruling 5, "no native wire widening" (`docs/gen3/WIRE-RULINGS.md:1546`).

**Refusal reconciliation**

| Step | Added | Retired | Renamed (no alias) |
|---|---|---|---|
| W13 | `RESIDUAL_TIES_COORDINATE_UNREGISTERED`, `SAVED_RESIDUAL_TIES_UNBOUND` (INFERRED from the integration report for `5277e85e4`) | ported `B00:curse` (`gpu_engine/ported/m09b.json:16`; the rule is at `gpu_engine/ported/b00_baseline.json:362`) | — |
| W15 | ported conditionals `magnitude`, `present`, `triattack` (Focus Band / King's Rock, until W21; `gpu_engine/ported/m11c.json:15-25`) | — | `SAVED_RANDOM_POWER_QUEUED_PSYWAVE` → `SAVED_RANDOM_POWER_QUEUED_MOVE` (`gpu_engine/conditional_law.py:229-235`, `:337`) |
| W13-binding | `RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED` (`chance_consumers.py:214`, `phase_d_chance.py:273`), `SAVED_RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED` (`conditional_law.py:264`), `ORDINARY_NATIVE_RESIDUAL_TIES_CONSUMER` (`ordinary_law.py:112`), `MISSING_` / `INVALID_SAVED_RESIDUAL_TIES_BLOCK` (`conditioned_future.py:72`, `:76`), `RESIDUAL_TIES_STREAM_ABSENT` (`chance_hooks.cjs:627`) | `RESIDUAL_TIES_COORDINATE_UNREGISTERED`, `SAVED_RESIDUAL_TIES_UNBOUND` (comments only remain: `chance_consumers.py:193`, `phase_d_chance.py:249`, `conditional_law.py:258`, `:343`) | — |

Test `RefusalReconciliationTests.test_declared_codes_reconcile_with_the_tree` checks four things against the codes in
the tree, meaning every exact upper-case string constant in `gpu_engine/*.py` and every quoted one in
`gpu_engine/*.cjs`:
- every live code is present;
- every retired or renamed-away code is absent;
- nothing is retired before it is added;
- every code in the tree containing `RESIDUAL_TIES` or `RANDOM_POWER_QUEUED` is declared.

The negatives are in `test_reversed_order_and_dropped_retirements_are_rejected`: the reversed order, each dropped
retirement, each dropped addition, a missing rename, and a retired code put back. The fragments are covered by
`test_ported_fragment_retirements`.

## 7. Complete intermediate layouts

Under the frozen allocation (W13 complete, then W15), the distinct `BattleState` layouts of the wave are two. W15 adds
no leaf.

| Layout | Fields | Storage generation | READ |
|---|---|---|---|
| base (complete W03b) | 82 | `PRE_RESIDUAL_TIES_FIELDS` | `finite_gameplay_comparison.py:65-66` |
| W13 complete = W13 + W15 = tree | 83 | `STATE_FIELDS` | `:72-73` |

Each logical layout is complete: its storage generations add up to its `BattleState`, it is an accepted schema, its
saved banks are Baton suspension fields, and it round-trips as canonical JSON
(`IntermediateLayoutTests.test_each_logical_layout_is_complete_and_round_trips_as_json`). Dropping one leaf is accepted
only when the result is exactly the previous generation, and the W13 leaf on any older generation is never accepted
(`test_partial_or_misplaced_layouts_are_not_accepted_storage`). With JAX, `IntermediateLayoutDecodeTests` covers the
rest. Both layouts decode through `finite_gameplay_comparison.decode_state`, with stored leaves kept verbatim and the
newer leaf at its neutral value. The decoded root re-encodes as the current layout and decodes identically. A partial
current layout, a misplaced W13 leaf and a malformed `[1,7]` copy are all refused.

## 8. FINDINGS for the reviewer

1. **The actual intermediate commits did not carry a complete layout.** INFERRED from the integration report for `5277e85e4` and the
   commit order. The per-commit git test confirms or refutes it. At `2effffe5c` (W13 merge) and `4bda9fbbb` (W15 merge),
   `BattleState` and `ChanceInputs` already held W13's leaf and stream. But storage had no generation for them
   (`STATE_FIELDS` lacked `residual_tie_draws`), `finite_law` had no `residual_ties` coordinate, and the conditioned
   key did not bind the saved copy. The integration report for `5277e85e4` also lists consumers that failed on every input until that
   item: the fidelity panel, `v5_hypothetical_batch._chance`, `decode_chance`, `ChanceControl.begin` and
   `ordinary_panel._batched`. W13's binding landed only in `5277e85e4`, after W15. So "complete intermediate layouts",
   read as layouts at consecutive integrated commits, **cannot be satisfied by this history**. Read as the frozen
   allocation's layouts (section 7), they are satisfied and tested. **Ruling (round-2 review, section 3):** the actual
   three-step chain plus the complete reconstructed logical layouts are accepted as a **pilot-wave exception, with no
   re-cut**. W13's binding and W15's additions commute on the structures concerned, and the actual history stays
   distinguished by the intermediate digests and predecessor checks. W15 adds no state leaf, so the 82- and 83-field
   layouts of section 7 are the two complete state layouts. `2effffe5c` and `4bda9fbbb` are **INCOMPLETE historical
   steps**: they are never bound laws and never independently executable closure points. For W05 onward, complete
   integration boundaries are required. The residual evidence the ruling asks for (actual planner declarations at each
   boundary on both mirrors, the logical-complete W13 and W13 + W15 identities, later first-parent commits through the
   candidate, and the positional-consumer audit) is in `tests/test_gpu_engine_gen3_int_wave1_manifest_supplement.py`,
   outside the frozen digest body. Its two frozen values are still REFERENCE NEEDED (section 10).
2. **The standalone verdict texts are not in the repository.** Section 2 names them as `WIRE-RULINGS.md` records them.
   The merged standalone heads are now accepted by name (section 2).
3. **Commuting steps are invisible to a layout checker.** "W13-binding" and W15 touch disjoint structures. Only the
   step digests (frozen once accepted) and the per-commit git test distinguish the actual order from a commuted one
   (section 5).
4. **Inherited stale declared delta (outside this item's files).** `tests/test_v5_54pin_composition.py:240-245` asserts
   `len(ChanceInputs._fields) == 9`, and that `v5_hypothetical_batch._chance` equals the W03b declaration exactly. The
   tree now has 10 fields, and the integration report for `5277e85e4` says `_chance` gained the tenth shape. INFERRED: that test fails
   until a third declared delta (W13's `residual_ties`) is added after `RANDOM_POWER_EDITS`. The same report
   listed it as stale. It is part of the verdict's "declared V5 constructor deltas" (Inherited guards), not of this
   manifest. **Round-2 review, section 2:** the declared delta `RESIDUAL_TIES_EDITS` over W03b was accepted with all
   three edits (the `ChanceInputs` shape, the bound, and `residual_ties` in the optional-field predicate).
5. **Still HELD after round 2: the discrete table digest.** The candidate
   `PINNED_TABLES_DISCRETE_SHA256 = 3f3ce8853866279a47c6f92afd6ad44381b174fb428424b70d7999988c46572d` is held by name
   (round-2 review, section 4). The attribution was accepted, but the pin waits for the historical reconstruction: each
   predecessor's observation tree rebuilt in its original traversal order and hashed with that predecessor's
   `table_gate._digest`, giving the three full historical digests in order, with an omitted-replacement negative, the
   added rows' specification checks and both initial-state digests preserved. This hold is independent of the 48
   source-pin sites.
6. **Open production carry finding A: the move-proof driver tape** (round-2 review, section 5). The tape built in
   `gpu_engine/move_proof.py` lacks the `random_power` and `residual_ties` streams, so the driver can fail on a move
   that reads neither. Blocking for wave 1; it needs a driver-to-`Engine.chance` test and a real `_run_scenario`
   ordinary/resume smoke with an omitted-stream mutation.
7. **Open production carry finding B: mixed optional chance blocks** (round-2 review, section 5). Depth-1 admits
   optional appended streams independently per world, but stacking requires identical tree structures, so a current
   block and a lawful historical block in one chunk can both be admitted and then fail. Blocking for wave 1; it needs
   a two-world grid test (both orderings, one-row and two-row chunks) against individual execution or a named,
   chunk-independent refusal.

## 9. What this does not cover

- The planners' structures at the base and merge commits are not compared by the manifest's own git test. The
  supplement (`tests/test_gpu_engine_gen3_int_wave1_manifest_supplement.py`) compares them through history: the actual
  declarations at each boundary, on both mirrors, and the later first-parent commits through the candidate.
- "No consumer reads a field by position" (wave plan v3.1 section 4) is audited by the supplement's positional-consumer
  audit, against a declared inventory of four sites; it is not proven by the manifest itself.
- The table-gate added-leaf registry (`gpu_engine/table_gate.py`, the table-gate leaves of section 3, rows 4-13) is a separate allocation under the
  verdict's B3 gate. It is not a structure here.
- Stream identity is not repeated here: old streams unchanged, salts distinct, exact `residual_ties` samples. That is
  in `tests/test_gpu_engine_gen3_int_wave1.py` (`OldStreamTests`, `SaltTests`, `NewStreamReferenceTests`).

## 10. Commands (cluster CPU job; nothing here was run)

- `POKEZERO_REQUIRE_GIT_HISTORY=1 python -B -m pytest -q tests/test_gpu_engine_gen3_int_wave1_manifest.py`. Run it in
  a repository with the branch history. With `POKEZERO_REQUIRE_GIT_HISTORY=1`, `GitHistoryTests` **fail** when that
  history is missing. Without the variable they skip, and **a skip is not evidence**. Any run meant as evidence sets the
  variable. Test `GitHistoryGateTests` checks the gate itself.
- `python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest --print-digests` prints the four step digests for
  `FROZEN_STEP_DIGESTS`.
- `git rev-parse 2effffe5cd99ba4044d620488d910ceb45c6f0b4^1 2effffe5cd99ba4044d620488d910ceb45c6f0b4^2 4bda9fbbb7507555d3c64f54840c79109b1d0c87^2`
  prints the three values for `FROZEN_COMMITS`.
- `POKEZERO_REQUIRE_GIT_HISTORY=1 python -B -m pytest -q tests/test_gpu_engine_gen3_int_wave1_manifest_supplement.py`.
  The same history rule applies. `POKEZERO_WAVE1_CANDIDATE` names the candidate if it is not HEAD. Until the reviewer
  accepts its two frozen values, `LogicalIdentityTests.test_frozen_logical_identity_digests` and
  `SupplementGitHistoryTests.test_frozen_planner_boundary_digest` fail with "REFERENCE NEEDED".
- `python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest_supplement --print-logical-identities` prints
  `LOGICAL_IDENTITY_DIGESTS` (no git needed).
- `python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest_supplement --print-planner-boundaries` prints
  `PLANNER_BOUNDARY_DIGEST` and the planner declarations at each boundary (needs the branch history).
