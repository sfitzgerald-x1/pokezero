# G10: callers, copy and change moves, Snatch and Magic Coat (and the doubles-only ids)

Design note for M12 (callers), M13 (copy and change), M15 (Snatch, Magic Coat) and M16 (Helping Hand, Follow Me). These come last in the queue (W25-W27) because they call or copy every other mechanism (GEN3-PLAN section 3.2). Markings: see `README.md`.

---

## 1. Simulator behaviour

### 1.1 Callers (M12)
| Move | Gen 3 view (READ) | Behaviour |
|---|---|---|
| Metronome | `data/mods/gen4/moves.ts:859-878` | candidates: every move that is standard or `Unobtainable`, has `flags.metronome`, and passes the gravity and heal-block filters (neither exists in Gen 3). The "not a move the user knows" filter applies only in Gens 2 and 4 (`![2,4].includes(this.gen)`), so **Gen 3 can call a move the user knows** (`:866`). Sorted by `num`, then `sample` (`:872-873`). Then `useMove(randomMove, pokemon)` |
| Assist | `data/mods/gen3/moves.ts:23-26` (flags) + `data/mods/gen4/moves.ts:45-71` | candidates: every move slot of every **other** party member, duplicates included, without `flags.noassist` (`:48-63`), walked in the **current** `side.pokemon` order, which every switch-in permutes (READ `sim/battle-actions.ts:145-153`); `callers.assist_pick` takes the party in that order plus the user's position in it (`party_order_moves`, permutation supplied by the caller). `sample`, then `useMove` |
| Mirror Move | `data/mods/gen3/moves.ts:428-446` | `lastAttackedBy = pokemon.getLastAttackedBy()`. Fails if there is no entry, the source has no `lastMove`, the move is on the Gen 3 `noMirror` list (`:433-435`), or the source no longer `hasMove` it (`:440`). Otherwise `useMove(lastAttackedBy.move, pokemon)`. Target self |
| Nature Power | `data/mods/gen3/moves.ts:447-453` | accuracy 95; `useMove('swift', target)` |

`getLastAttackedBy` is the last entry of `attackedBy` (READ `sim/pokemon.ts:951-954`):
- `gotAttacked` pushes `{source, move, damage, ...}` (READ `:938-949`). Gen 3 `tryMoveHit` calls it after every move that got past accuracy and immunity against another mon (READ `data/mods/gen3/scripts.ts:486`).
- `clearVolatile` resets `attackedBy` (READ `sim/pokemon.ts:1572`).

The Gen 3 called move (`useMoveInner`, READ `data/mods/gen3/scripts.ts:138-286`):
- takes the caller's priority (`:147-149`);
- sets `sourceEffect` (`:155-158`);
- pays no PP except Pressure on the caller (`:198-210`);
- runs `TryMove` and the rest as a normal move. `pokemon.lastMoveUsed` is the called move (`:145`). `moveUsed` / `lastMove` is the caller, because `runMove` calls it for the selected move (READ `sim/battle-actions.ts:348`).

### 1.2 Copy and change (M13)
| Move | Gen 3 view (READ) | Behaviour |
|---|---|---|
| Mimic | `data/mods/gen3/moves.ts:403-406` (flags) + `data/mods/gen4/moves.ts:879-905` | fails if the user is transformed, the target has no `lastMove`, or the target has a Substitute. Also fails if the move has `failmimic` or the user already knows it. Replaces the Mimic slot in `moveSlots` only, with PP `min(5, move.pp)` (`:894-902`). `clearVolatile` restores `moveSlots = baseMoveSlots` (READ `sim/pokemon.ts:1541`), so the slot reverts at switch-out |
| Sketch | `data/mods/gen3/moves.ts:553-556` (flags) + `data/mods/gen4/moves.ts:1198-1226` | the same gates with `nosketch`. Writes **both** `moveSlots` and `baseMoveSlots` (permanent), PP = `move.pp` (`:1217`), `maxpp = calculatePP(move, ppUps[sketchIndex])` (`:1218`), and Sketch's own slot has ppUps **0** (`noPPBoosts`, READ `data/moves.ts:16564`; `sim/pokemon.ts:382`), so a sketched 5-PP move has maxpp 5, not 8 (READ `sim/battle.ts:2407-2412`). Mimic has no `nosketch`, so Sketch can copy Mimic (section 2.1) |
| Role Play | `data/moves.ts:15328-15349` | fails if the abilities are equal or the target's ability has `failroleplay` / the user's has `cantsuppress`. Then `setAbility(target.ability)` |
| Skill Swap | `data/moves.ts:16594-16610` → `sim/battle.ts:1335-1343` | fails on `failskillswap`, or equal abilities when `gen <= 5`. Swaps abilities |
| Conversion | `data/mods/gen3/moves.ts:120-138` | candidates: the types of the user's move slots, excluding Curse and the user's current types. `sample`, then `setType`. Gen 3 overrides Gen 4, which also excludes Conversion itself (Gen 4 `:193`) |
| Conversion 2 | `data/mods/gen3/moves.ts:139-162` | uses `target.lastMoveUsed` (Struggle counts as Normal). Candidates: every type whose `damageTaken` for that attack type is 2 (resist) or 3 (immune), **in Gen 3 `dex.types.names()` order** (section 1.2.1). `sample`, then `source.setType`. Gen 3 does **not** exclude the user's current types; Gen 4 does (`:217`) |
| Camouflage | `data/mods/gen4/moves.ts:168-174` | fails if the user is already Normal. Otherwise it becomes Normal |
| Psych Up | `data/mods/gen5/moves.ts:641-650` (nearest) over `data/mods/gen4/moves.ts:1059-1062` (flags) | copies all 7 stages. The base version (`data/moves.ts:14231-14241`) would also copy crit volatiles, but Gen 5's `onHit` replaces it, so Gen 3 copies **stages only** |

`clearVolatile` also restores `ability = baseAbility` and the species types (READ `sim/pokemon.ts:1545`, `:1582`). The engine already restores `ability` and `types` from `base_ability` / `base_types` on every departure (READ `gpu_engine/entry.py:90-97`).

#### 1.2.1 Gen 3 `dex.types.names()` order (amended after the M13 review)

`names()` is `all()` without `isNonstandard` types (READ `sim/dex-data.ts:319-325`); `all()` walks `dex.data.TypeChart` in key order (READ `:334-342`). A mod loads its own typechart file first, then appends every parent key it lacks in the parent's order (READ `sim/dex.ts:717-731`); a mod with no typechart file and no `init` reuses the parent's table object (READ `:720-722`). Gen 3's `init` (READ `data/mods/gen3/scripts.ts:4`) only re-copies the parent's table in order.

Chain: gen3 → gen4 → gen5 → gen6 → gen7 → gen8 → base (READ `data/mods/gen{3,4,5,6,7}/scripts.ts:2`; `gen8/scripts.ts:1-3` names no parent). Typechart files on the chain: base `data/typechart.ts`, gen8, gen6, gen5 (gen7, gen4, gen3 have none).

| Position | Type | Fixed by (READ) |
|---|---|---|
| 1 | Electric | `data/mods/gen5/typechart.ts:2` |
| 2 | Grass | `gen5/typechart.ts:24` |
| 3 | Steel | `gen5/typechart.ts:46` |
| - | (Fairy, `gen5/typechart.ts:71`, `isNonstandard: 'Future'` `:73`, dropped) | |
| 4 | Dark | `data/mods/gen6/typechart.ts:2` |
| - | (Stellar, `data/mods/gen8/typechart.ts:2`, `'Future'` `:4`, dropped) | |
| 5-17 | Bug, Dragon, Fighting, Fire, Flying, Ghost, Ground, Ice, Normal, Poison, Psychic, Rock, Water | base key order, `data/typechart.ts:2, 52, 126, 151, 177, 202, 253, 279, 306, 329, 356, 381, 458` |

Pinned as `copy_moves.GEN3_TYPE_NAMES`. Anchors: against Electric the candidates are **Electric, Grass, Dragon, Ground**; against Normal **Steel, Ghost, Rock**; against Ghost Steel, Dark, Normal. The earlier alphabetical order was wrong, and sorting the simulator's chart in a test reproduces the same error.

### 1.3 Snatch and Magic Coat (M15)
| Move | Gen 3 view (READ) | Behaviour |
|---|---|---|
| Snatch | `data/mods/gen4/moves.ts:1233-1258` over `data/moves.ts:17108-17141` | priority 4, volatile `snatch`, `duration: 1`. Gen 4 `onAnyPrepareHit`: when any mon's move has `flags.snatch`, the Snatch user removes its volatile and runs Pressure PP on its own Snatch. It then calls `useMove(move.id, snatchUser)`, and the original move is cancelled (returns null). Gen 4 drops the base `move.sourceEffect === 'snatch'` guard (`:1241`) |
| Magic Coat | `data/mods/gen4/moves.ts:810-826` over `data/moves.ts:10698-10744` | priority 4, volatile `magiccoat`, `duration: 1`. Gen 4 `onTryHit`: when a `reflectable` move that has not bounced targets the holder, the holder removes the volatile and uses a copy with `hasBounced` against the source. The original returns null. Gen 4 also removes the semi-invulnerable exception and the side-target handler (`:814-824`) |

Gen 3 `reflectable` holders include Tickle (READ `data/mods/gen3/moves.ts:639-642`). Taunt and Disable have it in base data (READ `data/moves.ts:18989`, `:3659`) but lose it in Gen 3 (READ `data/mods/gen3/moves.ts:622-625`, `:201-204`). M15's table must come from metadata `flags.snatch` / `flags.reflectable` (emitted per move, READ `gpu_engine/generate_teams.cjs:81`), not from a hand list.

### 1.4 Doubles-only ids (M16)
- Helping Hand (`data/moves.ts:8579`, per GEN3-PLAN; not opened).
- Follow Me: a slot condition in Gen 3 (READ `data/mods/gen3/moves.ts:303-320`); Gen 5 priority 3 (READ `data/mods/gen5/moves.ts:258-261`).
- **Owner decision**: unique ids, no doubles-only engine state (TASK.md). In singles both only print and change nothing in the state (INFERRED: Follow Me's redirect needs an ally slot; Helping Hand needs an ally). M16 lists their volatiles in `TURN_LOCAL` (READ `move_proof_contract.py:1038-1046`) and adds no leaf and no bit.

---

## 2. New engine state

Fixed in `g07_volatile_bits.md` 1.1 and 1.2. Restated:

| Leaf / bit | Shape | Meaning | Switch-out | Faint |
|---|---|---|---|---|
| `last_attacked_move` | [B,2,6] int32, 0 | `getLastAttackedBy().move` | 0 | 0 |
| `last_attacker` | [B,2,6] int32, -1 | its `source` as an opposing party index (Mirror Move checks that source's `lastMove` and `hasMove`) | -1 | -1 |
| `prev_attacked_move` | [B,2,6] int32, 0 | the newest `attackedBy` entry whose source differs from `last_attacker` (M12 amendment, below). Registered as P14 in g07; allocated by W25 | 0 | 0 |
| `prev_attacker` | [B,2,6] int32, -1 | that entry's source, as an opposing party index. Registered as P14 in g07; allocated by W25 | -1 | -1 |
| `mimic_slot` | [B,2,6] int32, -1 | the overwritten slot. **Superseded by `mimic_restore` (2.1), NEEDS ALLOCATION IN g07** | revert: write `mimic` back into `moves[slot]` with `pp = mimic_pp`, then -1 | -1 |
| `mimic_pp` | [B,2,6] int32, 0 | Mimic's own PP at the time of the overwrite (the base slot object keeps it: `baseMoveSlots` holds the original object, READ `sim/pokemon.ts:1541`, `data/mods/gen4/moves.ts:894`). **Superseded by `mimic_restore` (2.1)** | 0 | 0 |
| `SNATCH` bit 23, `MAGIC_COAT` bit 24 | volatile | turn-local | cleared | cleared |

**Mirror Move history (M12 amendment).** A single record is not enough. The turn-start pruning (READ `sim/battle.ts:1737-1744`) can remove a newer entry and leave an older one last. Example: A sets Future Sight or Doom Desire and switches to B. On the impact turn, B hits the Mirror Move user. At residual the delayed attack lands with A as its source (READ `data/conditions.ts:395-419`, `sim/battle-actions.ts:616-643`, `:1053-1056`). At the next turn start, A's entry is removed and B's hit is last again.

The module keeps two entries per mon in `callers.AttackRecord`: the newest, and the newest from another source. This is exact in singles (INFERRED; the argument is in `callers.py` above `AttackRecord`):
- after each pruning only one source survives;
- between prunings, entries come only from the turn-start foe's one action and at most one delayed impact.

Rules for the two new leaves:
- not Baton-copied;
- cleared, both pairs, wherever the first pair is cleared;
- trimmed at the actual turn start, not on a request resume;
- no chance state, so suspension needs nothing.

Proposed by the M13 amendment, **NEEDS ALLOCATION IN g07** (g07 is not edited here):

| Leaf | Shape, dtype, default | Meaning | Switch-out (Baton Pass too) | Faint | Baton-copied | Width added |
|---|---|---|---|---|---|---|
| `mimic_restore` | [B,2,6,4] int8, -1 | per slot: -1, or the PP the slot returns to Mimic with (0..16; Mimic maxpp 10·8/5 = 16) | revert every slot ≥ 0 to Mimic with that PP, **after** `transform.revert`; then -1 | same | no | 48 per battle (replaces `mimic_slot` + `mimic_pp`, 12 int32 = 48 bytes) |
| `pp_ups` | [B,2,6,4] int8, constructor | per slot: the set's PP Ups (3, or 0 for Sketch; 0 for an empty slot). **Immutable**: written once at team build, never by a move | unchanged | unchanged | no | 48 per battle |
| `last_used_move` | [B,2,6] int32, 0 | Showdown `lastMoveUsed.id` (2.3) | 0 | 0 | no | 48 |
| `last_used_type` | [B,2,6] int8, 0 | `lastMoveUsed.type` after ModifyMove; 0 = '???' | 0 | 0 | no | 12 |
| `conversion_type_draws` | [B,2] int32 | saved `conversion_type` chance draws (2.4) | n/a | n/a | n/a | 8 |

No leaf for:
- **Sketch's result.** It overwrites `moves` / `pp` permanently. Sketch fails while transformed, so the Transform saves are never the base (READ `data/mods/gen4/moves.ts:1205`). Its maximum PP is read from `pp_ups` (2.2), not inferred from the new move.
- **Role Play / Skill Swap.** They write `ability`. `base_ability` restores it on departure (READ `gpu_engine/state.py:61`, `entry.py:92-93`).
- **Conversion / Conversion 2 / Camouflage.** They write `types`. `base_types` restores them (READ `state.py:40`, `entry.py:96-97`).
- **Psych Up.** It writes `boosts`.
- **Callers.** The dispatch is inside one action.

**The `last_move` question** (shared with `g06_move_restriction.md` open question 1): Mimic, Sketch and Mirror Move's source check read `lastMove`. Conversion 2 reads `lastMoveUsed`, which is the **called** move (READ `data/mods/gen3/scripts.ts:145`). The engine's `last_move` is "diagnostic caller identity; not action-slot history" (READ `state.py:52`), so M13 adds `last_used_move` / `last_used_type` (2.3).

Chance (`g01_multi_hit.md` 3.3):
- `caller_pick` (bound 232792560 = lcm 1..20) for Assist (≤ 20 slots) **only**. Conversion and Conversion 2 no longer read it (2.4); g01 3.3's `caller_pick` row must drop them (NEEDS AMENDMENT IN g01; g01 is not edited here).
- `conversion_type` (2.4) for Conversion (≤ 4) and Conversion 2 (≤ 17).
- `metronome` (bound `N_METRONOME`, verified at table build).
- The called move uses the caller's own per-actor columns (`draws[s][*]`, `secondary[s]`, ...). Only one move executes per action, so no column is consumed twice (INFERRED). That is also the Sleep Talk precedent, which shares the actor's columns. **Exception, from the M13 review:** a caller's selection sample and the callee's own sample are two samples in Showdown, so they cannot share one stream column. That is why Conversion has its own stream.

### 2.1 Several temporary Mimic copies (M13 review item 4)

Reachable sequence (READ citations):
1. The user knows Mimic and Sketch (no `nosketch` on Mimic: `data/mods/gen3/moves.ts:403-405`; `data/mods/gen4/moves.ts:881-883`). Mimic copies move X into the Mimic slot, in `moveSlots` only (`gen4/moves.ts:891-902`).
2. The foe uses Mimic, so its `lastMove` is Mimic. Sketch's "already knows" gate reads the **current** `source.moves` (`gen4/moves.ts:1208`), where the first Mimic is now X, so Sketch writes Mimic into the Sketch slot of both `moveSlots` and `baseMoveSlots` (`:1222-1223`).
3. The sketched Mimic copies Y into **its own** slot, because `indexOf('mimic')` (`:891`) finds it first among the current slots. That makes two base slots that each hold Mimic while `moveSlots` holds X and Y.
4. `clearVolatile` restores both (`sim/pokemon.ts:1541`), each with its own base object's PP.

After that departure both base slots are Mimic. The next Mimic use from either slot overwrites the **first** one (`:891`), and the PP saved is that slot's PP, not the PP of the slot that was used.

The admitted move pools were not checked. Supporting the sequence is cheaper than proving it unreachable, so `mimic_restore` keeps one record per slot. No record is ever overwritten: a slot that currently holds Mimic has no record, because the copy can never be Mimic (`failmimic`). A third concurrent copy is impossible (INFERRED: a set has one Sketch slot; Mimic and Sketch both carry `failmimic`, so neither can copy into a second source of Mimic), but the per-slot layout does not depend on that. Module: `copy_moves.mimic` / `mimic_revert`. Tests: `test_second_temporary_mimic_through_sketch` and `test_two_base_mimics_overwrite_the_first_current_one`.

### 2.2 Constructor PP-Up provenance (M13 review item 3)

Showdown's `ppUps[i]` is fixed at construction: 3 unless the set move is `noPPBoosts` (READ `sim/pokemon.ts:382`, `:394`). In Gen 3 the only `noPPBoosts` set move is Sketch (Struggle, `data/moves.ts:18225`, is never a set move). No move writes `ppUps`. A new slot's `maxpp` is computed from the **old** slot's ppUps:
- Sketch: `gen4/moves.ts:1218`;
- Mimic: `gen4/moves.ts:898`;
- Transform: the transformer's own `this.ppUps[i] || 0` (`sim/pokemon.ts:1341`).

So the immutable leaf `pp_ups` [B,2,6,4] int8 is the provenance needed. `copy_moves` exposes:
- `constructor_pp_ups(table, set_moves)`: the leaf from the team's original set moves, written once at team build;
- `slot_max_pp(table, moves, pp_ups)`: `calculatePP(current move, pp_ups[slot])` (READ `sim/battle.ts:2407-2412`) for every slot kind (ordinary, sketched, Mimic copy, transformed).

**Change `gpu_engine/berries.py` needs** (not edited here): `slot_max_pp(table, moves, transformed=None, own_moves=None)` (READ `berries.py:155-168`) infers ppUps from the current move (`table.max_pp[moves]`, always 3 PP Ups) or, while transformed, from `own_moves`. Both are wrong for a sketched slot: a sketched Hydro Pump gets 8 instead of 5, and a transformed ex-Sketch slot gets 3 PP Ups instead of 0. Replace both branches with `pp_ups` (one formula, no `transformed` branch):

```
ups = pp_ups (state leaf, [..,4])
max = where(no_pp_boosts[moves], base_pp[moves], base_pp[moves] * (5 + ups) // 5)
```

This is `copy_moves.slot_max_pp`, and the Leppa cap reads it. Wire contracts:
- a newly written slot (Sketch, Mimic, revert) clears `disabled`/`used` (`gen4/moves.ts:899-900`, `:1219-1220`);
- invalidate any stale Encore or slot-history interpretation of an overwritten slot (`CopyResult.written` marks the slot);
- M08 must read the original move identity, not the overwritten slot.

### 2.3 History leaves `last_used_move` / `last_used_type` (M13 review item 5)

`pokemon.lastMoveUsed = move` is written at the top of every `useMoveInner` (READ `data/mods/gen3/scripts.ts:144-145`). It is the ActiveMove object, so later ModifyMove edits to `move.type` (`:163`) show through. It is distinct from `lastMove` (`moveUsed`, READ `sim/battle-actions.ts:348`).

Values to record. Module: `copy_moves.record_last_used`, which the wire calls once per `useMove`.
- **Caller then callee.** Metronome, Assist, Sleep Talk, Mirror Move and Nature Power each run `useMove` for themselves and then for the called move, so the callee's id overwrites the caller's.
- **Failed calls.** A caller that fails to pick (Assist with no candidate, Mirror Move with nothing to mirror) leaves the caller's own id and type, because its `useMove` already ran. The same holds for a **failed Sleep Talk selection**: `sleeptalk`, Normal.
- **No write.** If BeforeMove (sleep, paralysis, flinch, confusion self-hit, Truant, …) or the 0-PP check stops `runMove`, `useMove` never runs, so nothing is written (READ `sim/battle-actions.ts:312-344`).
- **Beat Up**: type '???' (0) (READ `data/mods/gen3/moves.ts:35`). Conversion 2 then fails, because no type has a `damageTaken['???']` of 2 or 3.
- **Hidden Power**: the resolved `hpType` (READ `gen3/moves.ts:352`).
- **Weather Ball**: Fire, Water, Rock or Ice by weather, else Normal (READ `gen3/moves.ts:664-684`).
- **Struggle**: its id is recorded. Conversion 2 reads it as Normal by id (READ `gen3/moves.ts:147`), so the stored type does not matter. `copy_moves.conversion2` keys on the id.
- **Overwritten slots.** A Mimic-copied or sketched move records the copied move.

Reset and Baton rules:
- both leaves are 0 at switch-out (Baton Pass included) and at faint, because `clearVolatile` sets `lastMoveUsed = null` (READ `sim/pokemon.ts:1566`);
- they are not volatiles, so Baton Pass does not copy them (`copy_moves.clear_last_used`);
- on departure and faint, run the Transform revert **before** the Mimic revert (READ `entry.py:88-97`; `sim/pokemon.ts:1541-1547`, `:1564-1566`).

### 2.4 The `conversion_type` chance coordinate (M13 review item 2)

Assist samples the called move (READ `data/mods/gen4/moves.ts:65`). Conversion or Conversion 2, reached that way (neither has `noassist`: `gen4/moves.ts:189`, `data/moves.ts:2825`), then samples the type independently (READ `gen3/moves.ts:133`, `:157`). Sharing Assist's `caller_pick` draw correlates the two samples. With two candidates at each stage, a shared draw gives (0,0) and (1,1) and forbids (0,1) and (1,0).

New stream, proposed for `g01_multi_hit.md` 3.3 (**NEEDS ALLOCATION IN g01**):

| Field (appended to `ChanceInputs`) | Shape | Bound | Salt | Consumers | Saved leaf |
|---|---|---|---|---|---|
| `conversion_type` | [B,2] int32 | 12252240 = lcm(1..17) | **4472135** (⌊√20·10⁶⌋; not in g01's used list, and not the g01 spare 4358898) | Conversion type pick `draw % n`, n ≤ 4; Conversion 2 type pick, n ≤ 17. One per actor per action (one Conversion executes per action) | **yes**: `conversion_type_draws` [B,2] |

- Sampler: `copy_moves.conversion_type_chance(keys)`, with `keys = split(state.keys, 2)[:, 1]` and its own `fold_in`, as in `callers.caller_pick_chance`.
- **Suspended actor**: a queued actor whose Conversion runs in a resumed step must replay the same draw, the pattern of `shed_skin_draws`. Write it when the step suspends; on resume use `jnp.where(resuming[:,None], state.conversion_type_draws, chance_inputs.conversion_type)` (READ `transition.py:725-727`).
- Update the mirrors (`fidelity.py`, `v2e_regress.py`) and the exact-chance planners, per g01 3.2 rules 5-6.

**`gpu_engine/callers.py` needs no code change.** Its `caller_pick` is consumed only by `assist_pick` (READ `callers.py:252-264`, `:315`), and nothing in it samples a type. The wire must pass `conversion_type[s]`, never `caller_pick[s]`, to `copy_moves.conversion` / `conversion2`. One INFERRED, separate point for M12/W25: g01 3.3 says `caller_pick` is not saved, but an Assist in a resumed step has the same suspension exposure as the new stream. W25 closes it with `caller_pick_draws` and `metronome_draws`.

---

## 3. Dispatch design (W25, W26, W27)

1. **Up to three caller levels, statically unrolled** (amended after the M12 review; the earlier "one level" claim was wrong). The step today dispatches one move id per actor. A caller resolves to a callee id **before** the main move block:
   - Metronome, Assist and Mirror Move pick an id;
   - Nature Power always picks Swift;
   - the callee then runs through the same block with `called=True` (no PP, the caller's priority, `sourceEffect` set).

   Callers can call callers. With the Gen 3 flags (READ `gpu_engine/callers.py` module docstring, "Caller chains"):
   - Metronome can call Assist, Mirror Move and Nature Power (all three have `flags.metronome`);
   - Assist can call Nature Power (no `noassist`), but not Metronome, Assist or Mirror Move;
   - Mirror Move can call none of the four (all are on `noMirror`);
   - Nature Power always calls Swift;
   - Sleep Talk can call Nature Power.

   So `callers.resolve` permits **Metronome → Assist → Nature Power → Swift** (three caller levels) and **Metronome → Mirror Move → the mirrored move**, and a Sleep Talk that picked Nature Power enters it as Nature Power. `resolve` unrolls `MAX_CALL_DEPTH = 3` levels. Each caller appears at most once per chain, because the caller graph is acyclic. `from_metadata` checks the depth and acyclicity again at every table build (`max_call_depth`; it refuses `CALLER_CYCLE` and a depth above 3). `Resolution.ok` False means a caller failed to hand off. It is not an outer-action success flag: a reached caller has still executed.
2. **Charge and lock moves as callees.** A called Fly or Thrash sets `charge_move` / `locked_move` to a move the user may not know. `state.usable_moves` already maps an unknown charge move to slot 0 (READ `state.py:197-198`). G2 and G3 must give `locked_move` the same treatment.
3. **Snatch and Magic Coat** hook the target's move:
   - Snatch at PrepareHit of any `snatch`-flag move;
   - Magic Coat at TryHit of a `reflectable` move against the holder.
   
   The engine then runs the same move id with the holder as user, with the bounced move unable to bounce again. That is again one unrolled level.
4. **Request order.** None of these change the request. They act inside the action.

---

## 4. Engine files, in order

1. **M12-mod** (wave 7): `gpu_engine/callers.py` (Metronome list builder from metadata `flags.metronome` with `N_METRONOME`; Assist pool; `noMirror` table; Nature Power → Swift). Unit tests: eligibility flags.
2. **M13-mod** (wave 8): `gpu_engine/copy_moves.py`.
3. **M15-mod** (wave 8): `gpu_engine/reflect_steal.py`.
4. **W25-M12-wire** (the battle-state side is `gpu_engine/caller_wire.py`; it admits Nature Power only, see `ported/m12.json`):
   1. `state.py`: `last_attacked_move`, `last_attacker`, `prev_attacked_move`, `prev_attacker` (section 2, M12 amendment) and the saved `caller_pick_draws`, `metronome_draws`;
   2. `transition.py`: the `gotAttacked` write site, called-move dispatch, `ChanceInputs.caller_pick` and `metronome`. Hooks for later batches: `caller_wire.party_order` (W17's leaf) and `caller_wire.record_hit`'s docstring (W08's delayed impact);
   3. `request_law.py` / `state.usable_moves` for called charge or lock moves (**not done in W25**; one reason Metronome and Mirror Move stay refused);
   4. `fidelity.py` / `v2e_regress.py` mirrors;
   5. comparator, module lists.
5. **W26-M13-wire**:
   1. `state.py`: `mimic_restore`, `pp_ups`, `last_used_move`, `last_used_type`, `conversion_type_draws` (section 2, once g07/g01 allocate them);
   2. `transition.py`: the `conversion_type` stream (2.4), `record_last_used` at every `useMove` (2.3);
   3. `entry.depart` and faint: `transform.revert`, **then** the Mimic revert, then `clear_last_used` (2.3);
   4. `berries.py`: `slot_max_pp` reads `pp_ups` (2.2);
   5. A3's Trace writer for ability changes (`engine_trace_callbacks.py`); Flash Fire removal and WeatherChange run **before** the new abilities are installed;
   6. comparator.
6. **W27-M15**: `transition.py` hooks, turn-local bits, `TURN_LOCAL` entries, module lists.

---

## 5. Open questions

1. `N_METRONOME`: the Gen 3 eligible count must come from the simulator (`isNonstandard` in the Gen 3 dex plus `flags.metronome`). I did not count it. M12 computes it with a small script on the cluster and pins it with a table-build check.
2. ~~The order of the Mimic revert and the Transform revert at departure.~~ Ruled by the M13 review: Transform reverts **before** Mimic on departure and faint (2.3). Mimic fails while transformed (READ `data/mods/gen4/moves.ts:885`). Transform saves the per-side originals, including the mimicked slots (READ `gpu_engine/state.py:107`), and `mimic_restore` then restores each recorded slot.
3. Mirror Move's `noMirror` list in Gen 3 is the Gen 3 override's list (READ `data/mods/gen3/moves.ts:433-435`). Moves that `gotAttacked` never records (self-target moves) cannot be mirrored anyway (INFERRED).
4. Role Play and Skill Swap flags (`failroleplay`, `failskillswap`, `cantsuppress`) for Gen 3 abilities such as Wonder Guard: not read in `data/abilities.ts`.
5. Snatch against a move called by Metronome: Gen 4 removes the `sourceEffect === 'snatch'` guard (READ `data/mods/gen4/moves.ts:1241`). Whether a snatched move can be snatched again in singles: no second Snatch user exists (INFERRED).
6. Helping Hand's base entry (`data/moves.ts:8579`) was not opened.
