# G11: Low Kick and the species weight data source

Design note for M11d-mod (wave 6) and W17-M11d-wire, Low Kick only. The other G11 formula moves (M11a, M11b) need no new state and no note (GEN3-PLAN section 5, G11). Markings: see `README.md`.

---

## 1. Simulator behaviour

- **Low Kick** (READ `data/moves.ts:10449-10488`; Gen 7 removes the Dynamax `onTryHit`, READ `data/mods/gen7/moves.ts:534-537`). `basePowerCallback(pokemon, target)` reads `target.getWeight()`:
  - ≥ 2000: BP 120;
  - ≥ 1000: 100;
  - ≥ 500: 80;
  - ≥ 250: 60;
  - ≥ 100: 40;
  - else 20.
  
  Accuracy 100, Fighting, Physical.
- **Weight** (READ):
  - `getWeight()` = `max(1, runEvent('ModifyWeight', weighthg))` (`sim/pokemon.ts:706-709`);
  - `weighthg = weightkg × 10` (`sim/dex-species.ts:321-322`);
  - set from the species at `setSpecies` (`sim/pokemon.ts:1418`);
  - copied from the donor by Transform (`sim/pokemon.ts:1313`; INFERRED that this line is inside `transformInto`).
- **No Gen 3 `ModifyWeight` handler.** Heavy Metal, Light Metal, Float Stone and Autotomize are later-generation (INFERRED; not grepped).
- **No weight overrides in the Gen 3 inheritance chain.** A grep for `weightkg` in `data/mods/gen[4-9]*/pokedex.ts` finds only `gen9halloween`, `gen9ssb` and `gen9touhoumons` (READ grep count). None of them is in the Gen 3 chain, so the values are those of `data/pokedex.ts` (INFERRED).

---

## 2. Data-source decision

The emitted pool header carries no weight. Species rows hold only an id in `vocabulary.species` (READ `gpu_engine/generate_teams.cjs:62-68`, `:111`).

**Recommendation: a generated constant table inside the new mechanics module, not a metadata change.**
- `gpu_engine/special_damage.py` holds `WEIGHT_HG: dict[str, int]`, one entry per Gen 3 vocabulary species (the `gen3Species(dex)` list, READ `generate_teams.cjs:63`). Values are `weightkg × 10` from `data/pokedex.ts`. A header comment names the source file and the pinned commit.
- `from_metadata` builds `weight_hg[S]` in vocabulary order. It **raises if any vocabulary species is missing** (fail closed). It does not substitute a default.
- Because the table lives in `special_damage.py`, it is covered by that module's source pin once M11d adds the module to the three module lists (GEN3-PLAN section 0 item 4). A separate data module would need its own module-list entry.
- The values must be generated mechanically. A worker without a shell cannot do that, so the runner generates them with a short read-only script over `data/pokedex.ts` and commits the table. The unit test checks a few species against literals with their `data/pokedex.ts` line in a comment, plus "every vocabulary species is present".

Rejected:
- **Adding `weighthg` to the stream header in `generate_teams.cjs`.** It changes every pool's metadata and digest for one move.
- **Reading `data/pokedex.ts` at runtime.** The engine must not depend on the simulator checkout at run time.

---

## 3. New engine state

**None.**
- The target's weight is `weight_hg[species]` for an untransformed target.
- For a **transformed** target it is `weight_hg[transform_species]`. `BattleState.species` keeps the original (READ `gpu_engine/state.py:102-105`), and Showdown copies the donor's `weighthg` (`sim/pokemon.ts:1313`). `transform_species` is per side and applies only to the active (READ `state.py:104-105`), which is the only mon Low Kick can hit.

---

## 4. Engine files, in order

1. **M11d-mod**: `gpu_engine/special_damage.py` (`WEIGHT_HG`, `low_kick_power(weight_hg)`) with unit tests on the six thresholds, including exact boundary values 100, 250, 500, 1000 and 2000.
2. **W17-M11d-wire**: `transition.py` (base-power resolution for Low Kick using `species` / `transform_species`), module lists, ported fragment.
3. `src/pokezero/damage_calc.py`: say whether it models Low Kick (GEN3-PLAN section 1 note f).

---

## 5. Open questions

1. `sim/pokemon.ts:1313`: confirm it is in `transformInto`. I read only the grep hit.
2. Confirm that no Gen 3 ability or item has `onModifyWeight` (grep `ModifyWeight` in `data/mods/gen3`, `gen4` and base for Gen 3 abilities).
