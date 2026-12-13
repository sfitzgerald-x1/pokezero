# v6 state assembly and fact sources

Two modules sit between the engine's trackers and the v6 STATE blocks. Nothing reads them, and every block stays DECLARED_ONLY.

## Assembly (`gpu_engine.v6_observation`)

`V6Assembler(declaration)` binds **one declaration for the run**:
- the contract revalidates the declaration when the assembler is built and at every call;
- a call that names another declaration is refused, and the message names both digests.

A call that names a declaration has it revalidated by the contract before its digest is compared.

**One public operation.** `assemble(producers, observers, addresses, active=None, *, batch)` takes the producers' outputs (`{source name: int32 array}`), the observer side of every row and the decision address of every row, and returns an `Assembled`. There is no public way to hand the assembler facts whose rows it did not itself check. The fact-level path, `_assemble_unbound`, is private and named as unbound; it exists for synthetic projector tests.

0. **Admits the inputs, on the host only.**
   - `addresses` goes through `checked_addresses`, the one address validator. It must be an exact int64 array `[batch, 3]` of (stream, frame, owner) that obeys the `DecisionAddress` contract: stream and frame non-negative, owner exactly 0 or 1, no repeated address. `batch` must be an exact int.
   - Producers and observers must already be exact int32 arrays with `batch` rows; nothing is converted. With x64 off, an int64 count of 4294967297 or side of 4294967296 would otherwise wrap to a valid 1 or 0.
   - The observer side of every row must equal its address's owner, as the device rollout pairs them.
   - A traced producer, observer, address or mask is refused before any device operation, so a jitted wrapper around the operation cannot wrap a wide input.
   - Every array is copied.
   - **Provenance limit.** An array already converted on the device (for example an int64 tracker cast to int32 inside a jit) cannot reveal a wider original. So producers must emit int32 tracker fields; the producer-wiring change (W5, collection switch-on) tests that at the tracker.
1. **Prepares the facts on the host, before the first jit boundary.** Each fact of the declaration's projectable blocks becomes an exact int32 array.
   - On the private unbound path, integer and boolean inputs are converted only if every value fits in int32.
   - Refused: a value outside int32, any float, complex, string or object input, and any traced value.
   - Keys that are not facts of the projectable blocks are dropped. A fact of an open block is refused.
   - A given active mask must be a concrete bool array `[batch, 12]`, checked whether or not a Pokémon fact reads it.
   - Every prepared array is a fresh copy.
2. **Projects on the device** through `gpu_engine.v6_state_projector` under `jax.jit`. The compiled function is built once per call signature (batch size, fact keys, mask given) and reused.

**The result is frozen.**
- `blocks` is a read-only mapping of the projector's immutable JAX arrays.
- `bad` is the immutable bool mask `[batch]`.
- `addresses` is a fresh read-only int64 `[batch, 3]` header over immutable bytes on every access, so changing one returned header's flags, shape or strides changes nothing held.
- The blocks and the bad mask are bitwise equal to the reference projector's on the same prepared facts.

Only STATE blocks are assembled here.

## Fact sources (`gpu_engine.v6_fact_sources`)

`SOURCES` lists each engine group's producer array, its layout, the fact names it emits and the conversion between them. Conversion means taking an absolute-side array to observer-relative `self_`/`opp_` facts.

Sources are read only through `V6Assembler.assemble`. The reader in this module, `_unbound_source_facts`, is private and unbound: it knows no decision addresses. Everything here runs in NumPy on the host.

Rules for every source:
- the producer array and the observer sides are already int32, and a source never converts them;
- a row whose observer side is not 0 or 1 gets -1 in every fact, so the projector would mark it bad (the public operation refuses such a row before reading any source);
- facts are distinct across sources, and each one is a fact name the projector knows.

**Today, screens (#2094).** `Trackers.side_screens` (device) and `ScreenFieldState.screen_turns` (play-time fold) are int32 `[B, 2, 2]`: absolute side, then (Reflect, Light Screen), as turns remaining. They give the four screen facts. Safeguard and Mist come from a later group.

The equality test against #2094's own block (`observation_ext_screens.ScreenBlock`) is added when #2094 merges.

**Later groups.** Hidden lengths (Disable, locked moves, Uproar) are counted as turns *elapsed* from public information. Each of those sources must show that two engine states with the same public history and different hidden remaining lengths give byte-identical facts, on the device and on the legacy producer.
