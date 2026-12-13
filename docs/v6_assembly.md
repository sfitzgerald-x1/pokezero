# v6 state assembly and fact sources

Two modules sit between the engine's trackers and the v6 STATE blocks. Nothing reads them, and every block stays DECLARED_ONLY.

## Assembly (`gpu_engine.v6_observation`)

`V6Assembler(declaration)` binds **one declaration for the run**:
- the contract revalidates the declaration when the assembler is built and at every call;
- a call that names another declaration is refused, and the message names both digests.

`assemble(facts, active, batch=..., rows=...)`:

0. **Binds the rows by identity.** `rows` is the decision address of every row, an int64 array `[B, 3]` (stream, frame, owner).
   - It is given exactly, with no conversion, and no address may repeat.
   - It is copied and returned with the blocks, so a later join to v5 rows goes by address, never by position.

1. **Prepares the facts on the host, before the first jit boundary.** Each fact of the declaration's projectable blocks becomes an exact int32 array.
   - Integer and boolean inputs are converted only if every value fits in int32.
   - Refused: a value outside int32, any float, complex, string or object input, and any traced value. With x64 off, `jax.jit` would silently wrap 4294967297 to the count 1; a test shows that hazard and the refusal.
   - Keys that are not facts of the projectable blocks are dropped. A fact of an open block is refused.
   - The active mask must be a concrete bool array.
   - Every prepared array is a fresh copy.
2. **Projects on the device** through `gpu_engine.v6_state_projector` under `jax.jit`. The compiled function is built once per call signature (batch size, fact keys, mask given) and reused.

The output is `Assembled(blocks, bad, rows)`. The blocks and the bad mask are bitwise equal to the reference projector's on the same prepared facts. Only STATE blocks are assembled here.

## Fact sources (`gpu_engine.v6_fact_sources`)

`SOURCES` lists each engine group's producer array, its layout, the fact names it emits and the conversion between them. Conversion means taking an absolute-side array to observer-relative `self_`/`opp_` facts.

`facts_from(arrays, observer_sides, rows)` takes `{source name: (producer array, its rows)}`. Rows are bound by identity: every producer array must come with exactly the same int64 decision addresses, same bytes and same order, as `rows`. So two carries can never be merged row by row unless they describe the same decisions.

Rules for every source:
- the producer array and the observer sides are already int32, and a source never converts them (with x64 off, an int64 side of 4294967296 would otherwise wrap to the valid side 0);
- a row whose observer side is not 0 or 1 gets -1 in every fact, so the projector marks it bad;
- facts are distinct across sources, and each one is a fact name the projector knows.

**Today, screens (#2094).** `Trackers.side_screens` (device) and `ScreenFieldState.screen_turns` (play-time fold) are int32 `[B, 2, 2]`: absolute side, then (Reflect, Light Screen), as turns remaining. They give the four screen facts. Safeguard and Mist come from a later group.

The equality test against #2094's own block (`observation_ext_screens.ScreenBlock`) is added when #2094 merges.

**Later groups.** Hidden lengths (Disable, locked moves, Uproar) are counted as turns *elapsed* from public information. Each of those sources must show that two engine states with the same public history and different hidden remaining lengths give byte-identical facts, on the device and on the legacy producer.
