# G10: callers, copy and change moves, Snatch and Magic Coat (and the doubles-only ids)

Design note for M12 (callers), M13 (copy and change), M15 (Snatch, Magic Coat) and M16 (Helping Hand, Follow Me). These come last in the queue (W25-W27) because they call or copy every other mechanism (GEN3-PLAN section 3.2). Markings: see `README.md`.

---

## 1. Simulator behaviour

### 1.1 Callers (M12)
| Move | Gen 3 view (READ) | Behaviour |
|---|---|---|
| Metronome | `data/mods/gen4/moves.ts:859-878` | candidates: every move that is standard or `Unobtainable`, has `flags.metronome`, and passes the gravity and heal-block filters (neither exists in Gen 3). The "not a move the user knows" filter applies only in Gens 2 and 4 (`![2,4].includes(this.gen)`), so **Gen 3 can call a move the user knows** (`:866`). Sorted by `num`, then `sample` (`:872-873`). Then `useMove(randomMove, pokemon)` |
| Assist | `data/mods/gen3/moves.ts:23-26` (flags) + `data/mods/gen4/moves.ts:45-71` | candidates: every move slot of every **other** party member, duplicates included, without `flags.noassist` (`:48-63`). `sample`, then `useMove` |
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
| Sketch | `data/mods/gen3/moves.ts:553-556` (flags) + `data/mods/gen4/moves.ts:1198-1226` | the same gates with `nosketch`. Writes **both** `moveSlots` and `baseMoveSlots` (permanent), PP = `move.pp` (no PP Ups), `maxpp` with PP Ups (`:1213-1223`) |
| Role Play | `data/moves.ts:15328-15349` | fails if the abilities are equal or the target's ability has `failroleplay` / the user's has `cantsuppress`. Then `setAbility(target.ability)` |
| Skill Swap | `data/moves.ts:16594-16610` → `sim/battle.ts:1335-1343` | fails on `failskillswap`, or equal abilities when `gen <= 5`. Swaps abilities |
| Conversion | `data/mods/gen3/moves.ts:120-138` | candidates: the types of the user's move slots, excluding Curse and the user's current types. `sample`, then `setType`. Gen 3 overrides Gen 4, which also excludes Conversion itself (Gen 4 `:193`) |
| Conversion 2 | `data/mods/gen3/moves.ts:139-162` | uses `target.lastMoveUsed` (Struggle counts as Normal). Candidates: every type whose `damageTaken` for that attack type is 2 (resist) or 3 (immune). `sample`, then `source.setType`. Gen 3 does **not** exclude the user's current types; Gen 4 does (`:217`) |
| Camouflage | `data/mods/gen4/moves.ts:168-174` | fails if the user is already Normal. Otherwise it becomes Normal |
| Psych Up | `data/mods/gen5/moves.ts:641-650` (nearest) over `data/mods/gen4/moves.ts:1059-1062` (flags) | copies all 7 stages. The base version (`data/moves.ts:14231-14241`) would also copy crit volatiles, but Gen 5's `onHit` replaces it, so Gen 3 copies **stages only** |

`clearVolatile` also restores `ability = baseAbility` and the species types (READ `sim/pokemon.ts:1545`, `:1582`). The engine already restores `ability` and `types` from `base_ability` / `base_types` on every departure (READ `gpu_engine/entry.py:90-97`).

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
| `mimic_slot` | [B,2,6] int32, -1 | the overwritten slot | revert: write `mimic` back into `moves[slot]` with `pp = mimic_pp`, then -1 | -1 |
| `mimic_pp` | [B,2,6] int32, 0 | Mimic's own PP at the time of the overwrite (the base slot object keeps it: `baseMoveSlots` holds the original object, READ `sim/pokemon.ts:1541`, `data/mods/gen4/moves.ts:894`) | 0 | 0 |
| `SNATCH` bit 23, `MAGIC_COAT` bit 24 | volatile | turn-local | cleared | cleared |

No leaf for:
- **Sketch.** It overwrites `moves` / `pp` permanently. Sketch fails while transformed, so the Transform saves are never the base (READ `data/mods/gen4/moves.ts:1205`).
- **Role Play / Skill Swap.** They write `ability`. `base_ability` restores it on departure (READ `gpu_engine/state.py:61`, `entry.py:92-93`).
- **Conversion / Conversion 2 / Camouflage.** They write `types`. `base_types` restores them (READ `state.py:40`, `entry.py:96-97`).
- **Psych Up.** It writes `boosts`.
- **Callers.** The dispatch is inside one action.

**The `last_move` question** (shared with `g06_move_restriction.md` open question 1): Mimic, Sketch and Mirror Move's source check read `lastMove`. Conversion 2 reads `lastMoveUsed`, which is the **called** move (READ `data/mods/gen3/scripts.ts:145`). If the engine's `last_move` (READ `state.py:52`) is neither, M13 adds `last_used_move` per G6.

Chance (`g01_multi_hit.md` 3.3):
- `caller_pick` (bound 232792560 = lcm 1..20) for Assist (≤ 20 slots), Conversion (≤ 4) and Conversion 2 (≤ 17).
- `metronome` (bound `N_METRONOME`, verified at table build).
- The called move uses the caller's own per-actor columns (`draws[s][*]`, `secondary[s]`, ...). Only one move executes per action, so no column is consumed twice (INFERRED). That is also the Sleep Talk precedent, which shares the actor's columns.

---

## 3. Dispatch design (W25, W26, W27)

1. **One level of recursion, statically unrolled.** The step today dispatches one move id per actor. A caller resolves to a callee id **before** the main move block:
   - Metronome, Assist and Mirror Move pick an id;
   - Nature Power always picks Swift;
   - the callee then runs through the same block with `called=True` (no PP, the caller's priority, `sourceEffect` set).
   
   A callee that is itself a caller fails or is excluded: Metronome's list excludes callers through `flags.metronome`, Assist through `noassist`, Mirror Move through `noMirror`. So one unrolled level is exact (INFERRED from those flag lists; M12 must verify every Gen 3 caller lacks the flag that would let it be called).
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
4. **W25-M12-wire**:
   1. `state.py`: `last_attacked_move`, `last_attacker`;
   2. `transition.py`: the `gotAttacked` write site, called-move dispatch, `ChanceInputs.caller_pick` and `metronome`;
   3. `request_law.py` / `state.usable_moves` for called charge or lock moves;
   4. `fidelity.py` / `v2e_regress.py` mirrors;
   5. comparator, module lists.
5. **W26-M13-wire**:
   1. `state.py`: `mimic_slot`, `mimic_pp`;
   2. `transition.py`;
   3. `entry.depart`: the Mimic revert, before `transform.revert` or after it (open question 2);
   4. A3's Trace writer for ability changes (`engine_trace_callbacks.py`);
   5. comparator.
6. **W27-M15**: `transition.py` hooks, turn-local bits, `TURN_LOCAL` entries, module lists.

---

## 5. Open questions

1. `N_METRONOME`: the Gen 3 eligible count must come from the simulator (`isNonstandard` in the Gen 3 dex plus `flags.metronome`). I did not count it. M12 computes it with a small script on the cluster and pins it with a table-build check.
2. The order of the Mimic revert and the Transform revert at departure: Mimic fails while transformed (READ `data/mods/gen4/moves.ts:885`), but a Mimic-ed mon can later be transformed? Transform overwrites `moves` and saves the per-side originals, including the mimicked slot (READ `gpu_engine/state.py:101-109`). Trace `transformInto` / `clearVolatile` with Mimic before W26.
3. Mirror Move's `noMirror` list in Gen 3 is the Gen 3 override's list (READ `data/mods/gen3/moves.ts:433-435`). Moves that `gotAttacked` never records (self-target moves) cannot be mirrored anyway (INFERRED).
4. Role Play and Skill Swap flags (`failroleplay`, `failskillswap`, `cantsuppress`) for Gen 3 abilities such as Wonder Guard: not read in `data/abilities.ts`.
5. Snatch against a move called by Metronome: Gen 4 removes the `sourceEffect === 'snatch'` guard (READ `data/mods/gen4/moves.ts:1241`). Whether a snatched move can be snatched again in singles: no second Snatch user exists (INFERRED).
6. Helping Hand's base entry (`data/moves.ts:8579`) was not opened.
