# G13: nature (flavour berries) and Quick Claw ordering

Design note for W19-I2 (nature for Figy, Wiki, Mago, Aguav, Iapapa) and I4 (Quick Claw). *(eighth pass)* W19's binding rules are `WIRE-RULINGS.md` section "W19" (the module reviewer's ruling on proposal H). Where this note disagrees with that section, the section governs; the changes are applied below and tagged *(eighth pass)*. W19 now also **owns the `item_pick` stream and its saved copy** (section 2), which W20 reuses for Starf. The other I4 items (Bright Powder, Lax Incense, Macho Brace, Focus Band, King's Rock, Shell Bell) need no new volatile bit, counter or constructor field. Their chance needs are the `held_extra` stream reserved in `g01_multi_hit.md` 3.3, whose per-step row is the saved leaf `held_extra_draws` [B,2,15] int32, restored through suspension (section 2). Markings: see `README.md`.

---

## 1. Simulator behaviour

### 1.1 Flavour berries (I2)
| Berry | Gen 3 trigger (READ) | onEat (nearest definition, READ) |
|---|---|---|
| Figy | residual 10/4 when `hp <= maxhp/2`; `onUpdate` removed (`data/mods/gen3/items.ts:91-101`) | `data/mods/gen6/items.ts:32` (only `:32-37`, its `onUpdate`, was opened). INFERRED: heals `baseMaxhp/8`, then confusion if `getNature().minus === 'atk'`. This assumes it has the same shape as Gen 6 Aguav (READ `data/mods/gen6/items.ts:2-15`) and base Figy's `minus === 'atk'` (READ `data/items.ts:2076`) |
| Wiki | `data/mods/gen3/items.ts:417-427` | Gen 6, minus `spa` (INFERRED by the pattern; not opened) |
| Mago | `data/mods/gen3/items.ts:214-224` | Gen 6, minus `spe` (INFERRED by the pattern; not opened) |
| Aguav | `data/mods/gen3/items.ts:2-12` | `data/mods/gen6/items.ts:2-15`: heals `baseMaxhp/8`, confusion if minus `spd` (READ) |
| Iapapa | `data/mods/gen3/items.ts:127-137` | Gen 6, minus `def` (INFERRED by the pattern; not opened) |

Base `data/items.ts` heals 1/3 (READ Aguav `:176-181`, Figy `:2074-2079`). Gen 6 is nearer in the Gen 3 chain, so its 1/8 wins (INFERRED from the chain order; the Gen 6 Figy block was opened at `:32-37` only).

*(eighth pass)* **Confirmed by the module reviewer** (`WIRE-RULINGS.md` W19): all seven I2 berries eat at **residual 10/4, not Update**; the five minus-stat mappings above are correct (Figy atk, Wiki spa, Mago spe, Aguav spd, Iapapa def; proposal H READ the Gen 6 blocks `data/mods/gen6/items.ts:32-45,190-203,98-111,2-15,50-63`, so the INFERRED rows above are settled, [NV] in this pass); the flavour heal is `floor(maxhp/8)` with a minimum of one; Oran heals 10 and Sitrus 30.

**Nature** (READ `data/natures.ts:2-13`, `:109-111`): each nature has `plus` and `minus`, or neither (for example Serious). The berries read only `minus`.

### 1.2 Quick Claw (I4)
- Item (READ `data/mods/gen3/items.ts:301-306`): Gen 4's `onBeforeTurn` and `onCustap` are removed. The comment says it is "implemented in `Pokemon#getActionSpeed()`".
- Roll (READ `sim/battle.ts:1831-1832`): at the end of `nextTurn`, just before the move request, `if (this.gen === 3) this.quickClawRoll = this.randomChance(1, 5)`. **One battle-wide boolean per turn**, shared by every holder. It is initialised false (READ `sim/battle.ts:273`).
- Effect (READ `data/mods/gen3/scripts.ts:36-47`): `getActionSpeed()` returns 65535 when `quickClawRoll && hasItem('quickclaw')`.
- `getActionSpeed()` feeds:
  - `action.speed` for every queued action, **switches included** (READ `sim/battle.ts:2722-2731`, `sim/battle-queue.ts:275`);
  - `pokemon.speed` through `updateSpeed` (READ `sim/pokemon.ts:577-579`). The speed sorts of residual and switch-in handlers use that (INFERRED; the engine's residual sort uses an `end_speed`, READ `gpu_engine/residual_order.py:7`).
- Consequences (INFERRED):
  - Priority still comes first. Quick Claw changes only the speed key.
  - Two holders in the same lucky turn both get 65535 and tie, which goes to the existing tie coin.
  - The roll happens every turn, held or not.
- Lead entry has no roll (READ): battle start queues `start` (`sim/battle.ts:2000-2002`), and `turnLoop` runs it, switching the leads in, before the first `endTurn` (`:3013-3030`). `quickClawRoll` is still its initial false then (`:273`). Turn 1 has a roll, made at the end of that first `endTurn` (`:1831-1832`).
- One draw per turn, kept until the next `endTurn` (READ `sim/battle.ts:1831-1834`). Mid-turn resumptions (replacement choices, suspended actions), the residual and the replacement switch-ins all run before that next `endTurn`, so they reuse the same draw (INFERRED from the single assignment site).
- No activation message: Gen 3 `getActionSpeed` writes nothing (READ `data/mods/gen3/scripts.ts:36-47`). Do not publish a Quick Claw line.

---

## 2. New engine state

| Leaf | Shape / dtype | Default | Meaning | Reset |
|---|---|---|---|---|
| `nature` | [B,2,6] int32 | 0 **for legacy inactive fixtures only** *(eighth pass)* | the pool's nature vocabulary id, loaded by `state_from_pool`. *(eighth pass, ruled)* **Immutable constructor metadata.** A real holder capable of receiving an I2 berry (held at build, or receivable by Trick) **must have verified nature provenance**; missing or unknown nature metadata is **rejected**, never silently given a neutral nature or 0. Transform, Baton Pass, switching and ability changes do not replace the individual's nature (`sim/pokemon.ts:1988-1990`, reviewer citation) | never; a constructor field. The pool already carries `nature` with shape (6,) uint8 per team (READ `gpu_engine/team_pool.py:21`), but `state_from_pool` does not load it (READ `gpu_engine/transition.py:134-136`). Owner: **W19** (wave 6) |
| *(eighth pass)* `item_pick_draws` | [B,2] int32 | 0 (saved-leaf pattern) | the saved copy of ChanceInputs **`item_pick`** [B,2], bound 60, salt **4123105**, indexed by the residual holder's side: a successful flavour-berry confusion **Start** consumes `2 + v % 4`; Starf (W20) reuses it, `eligible[v % n]` when `n > 0`. Oran and Sitrus consume nothing | overwritten at suspension, replayed on resume; repeated suspensions keep the original draw. Owner: **W19** (moved from W20 by the module reviewer); registered in G01 3.3 `:167` |
| `quick_claw_draw` | [B] int32 | **-1** (`held_extra.NO_QUICK_CLAW_ROLL`) | the saved `quick_claw` roll for this turn: 0 is a lucky turn, 1-4 not, -1 is "no roll yet". Resumed actions, the residual and replacement sorts reuse it | set to the fresh draw on each step that answers a move request (`held_extra.turn_quick_claw_draw`); kept on resumed steps and on replacement-only steps; -1 at battle construction. *(W21)* **Wired** (`gpu_engine/state.py`, last-but-one leaf) |
| *(W21, X28)* `held_extra_draws` | [B,2,15] int32 | **0** (saved-leaf pattern) | the saved copy of ChanceInputs `held_extra` for a suspended turn; columns below | exact sites, both in `gpu_engine/transition.py` `step_with_chance`: overwritten with the step's rows when the step defers its residual (suspension), set to **zero** at the end of every other step; replayed on the resumed step instead of a fresh draw, so repeated suspensions keep the original rows. No faint, switch or Baton Pass reset: it is per battle side, not per Pokemon |

The default was 0 in the first draft. 0 is the *lucky* value (`draw == 0` activates), so a 0 default would give every holder 65535 on lead entry, which Showdown never does (`quickClawRoll` starts false, `sim/battle.ts:273`). The I4 review adopted -1.

**Chance layout `held_extra_draws` [B,2,15] int32** (ChanceInputs `held_extra`, salt **4242640**; *(W21)* wired). It is a named saved BattleState leaf, restored through suspension (the I4 review's P9 ruling; `gpu_engine/held_extra.py:5-6`, `gpu_engine/multihit.py:104-107`): a resumed step reuses the saved row rather than a fresh draw. 15 columns, so 30 retained int32 per battle row; with the multi-hit row `multihit_draws` [B,2,20] (40 int32) that is 70 combined per-turn M01/I4 coordinates. Row s belongs to side s. N = 15:

| Column | Bound | Meaning |
|---|---|---|
| 0-5 | 100 | King's Rock secondary roll for hits 1-6 of side s's move |
| 6-11 | 10 | Focus Band of side s's **target**, hits 1-6 of side s's move (also Pursuit interception and Bide's release, as hit 1) |
| 12 | 10 | Focus Band of side s's active, a Future Sight / Doom Desire impact landing on side s |
| 13 | 10 | Focus Band of side s's active, its own confusion self-hit (Move damage, `data/mods/gen4/conditions.ts:77-84`) |
| 14 | 10 | Focus Band of side s's active, its own Jump Kick / High Jump Kick crash (`data/mods/gen3/moves.ts:360-365, :375-380`) |

Columns 13 and 14 have at most one consumer per side per turn. A self-hit stops the move, so it cannot crash the same turn. Width added over the first draft: 2 columns (13 to 15). Activation is `draw == 0` for every Focus Band column and `draw < chance` (10, or 20 with Serene Grace) for King's Rock.

**Why `nature` and not a precomputed "dislikes" field.** A nature id costs one leaf. The minus-stat table (25 natures, `data/natures.ts`) lives in `berries.py` and is checked against the `natures` vocabulary at table build, which raises if a name is unknown. Storing the id keeps the leaf useful for any later nature reader. A precomputed minus-stat leaf would need the same table at pool load anyway.

Information state: own nature is private, the opponent's nature is hidden (a belief target) (GEN3-PLAN section 5, G13). ~~Nature becomes public only when a berry confuses.~~ *(eighth pass; ruled, `WIRE-RULINGS.md` W19)* **A successful confusion start reveals the corresponding minus-stat predicate, not the full nature. Absence is negative evidence only when other blockers are ruled out; it is not evidence of a non-disliked nature if already confused or potentially protected by Own Tempo.** Do not narrow from inaccessible private ability / nature state.

**Chance:** `quick_claw` [B], bound 5, salt **3464101**; activation is `draw == 0` (`g01_multi_hit.md` 3.3). It is drawn with the ordinary turn's chance block and saved in `quick_claw_draw`. A resumed step does not replace it.

---

## 3. Rules the step must apply

1. **I2 (W19):** at the berry's residual eat (10/4, `hp*2 <= max_hp`), heal ~~`max_hp // 8`~~ *(eighth pass)* `max(1, max_hp // 8)` (Oran 10, Sitrus 30). If `minus(nature) == stat`, start confusion through the existing confusion start; ~~with its duration column per G2~~ *(eighth pass)* **the duration is read iff the confusion Start actually runs**, as `2 + item_pick[side] % 4` (no draw when already confused or Own Tempo; Safeguard does not block self-inflicted confusion). No reuse of the actor's `draws[s][7]`.
2. **I4 Quick Claw:** in every speed comparison derived from `getActionSpeed`, replace the holder's speed with 65535 when `quick_claw_draw == 0`; -1 never activates. The holder's speed is also 65535 when it has fainted: `getActionSpeed` has no HP check, and Gen 3 `hasItem` ignores no item (`sim/pokemon.ts:900-907, :1918-1925`). The residual guards that accept only speeds up to 10000 (`transition.py:2677`, `:2691`) must admit 65535 and tied lucky holders. The sites (READ):
   - the move order (`transition.py:1050-1051`);
   - the switch order (`:888-889`);
   - instaswitch (`:892`);
   - Focus Punch first (`:779-780`);
   - the residual `end_speed` (`:2620`, `:3080`).
   
   The residual site needs open question 3 resolved first. Holding is checked at the comparison time (`hasItem`), so an item removed mid-turn stops it.

---

## 4. Engine files, in order

1. **W19-I2**:
   1. `gpu_engine/state.py`: append `nature` and *(eighth pass)* the saved `item_pick_draws [B,2] int32`;
   2. `gpu_engine/transition.py` `state_from_pool`: load `nature` (~~with a fallback to 0 when the pool lacks it, as `happiness` does at `:139-140`, READ~~ *(eighth pass)* the 0 fallback only for legacy inactive fixtures; reject missing / unknown nature for any real holder able to receive an I2 berry); *(eighth pass)* `ChanceInputs.item_pick` (bound 60, salt 4123105), the sampler, and its save / restore on suspension;
   3. `gpu_engine/berries.py`: the minus table and flavour berries;
   4. `items.py`;
   5. *(eighth pass)* `fidelity.py` / `v2e_regress.py` mirrors (salt 4123105) and both planners (`item_pick.{s}` live iff the confusion Start runs).
   
   ~~Every consumer of `state_from_pool` fixtures keeps working with the default.~~ *(eighth pass)* Only legacy inactive fixtures keep the 0 default; fixtures with a real I2 holder supply verified nature metadata.
2. **I4 wire**:
   1. `state.py`: `quick_claw_draw`, `held_extra_draws`;
   2. `transition.py`: `ChanceInputs.quick_claw` and `ChanceInputs.held_extra`, the `held_extra_draws` save and restore on suspension, the speed sites;
   3. `fidelity.py` / `v2e_regress.py` mirrors;
   4. module lists.

---

## 5. Open questions

1. Wiki, Mago and Iapapa's Gen 6 blocks were not opened. W19 reads them (`data/mods/gen6/items.ts`). *(eighth pass)* **Resolved** (1.1 note; the module reviewer confirmed the mappings).
2. The heal rounding for `baseMaxhp/8`: `this.heal` truncation was not read. *(eighth pass)* **Resolved:** floor one eighth, minimum one (module reviewer; `sim/battle.ts:2294-2309` as proposal H cites it).
3. **Resolved by I4 (citations from the I4 author's module docstring in `gpu_engine/held_extra.py`; the I4 amendment did not re-read these simulator lines):** yes. `pokemon.speed` is refreshed at commitChoices (`sim/battle.ts:3074`), insertChoice (`sim/battle-queue.ts:384-386`) and the residual action (`sim/battle.ts:2871`), and it is the speed of every event handler (`sim/battle.ts:1018-1020`). So the residual order uses Quick Claw too.
4. **Resolved:** yes for turn 1, no for lead entry. See 1.2: battle start runs `endTurn` before turn 1's request (`sim/battle.ts:2000-2002`, `:3013-3030`), after the leads have switched in with the roll still false.
