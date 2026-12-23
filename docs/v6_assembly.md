# v6 state assembly and fact sources

Two modules sit between the engine's trackers and the v6 STATE blocks. Only the v6 collector reads them, and every block stays DECLARED_ONLY.

## Assembly (`gpu_engine.v6_observation`)

`V6Assembler(declaration)` binds **one declaration for the run**:
- the contract revalidates the declaration when the assembler is built and at every call;
- a call that names another declaration is refused, and the message names both digests.

A call that names a declaration has it revalidated by the contract before its digest is compared.

**One public operation: a positional assembler of already-aligned arrays.** `assemble(producers, observers, addresses, active=None, *, batch)` takes the producers' outputs (`{source name: int32 array}`), the observer side of every row and the decision address of every row, and returns an `Assembled`.

What it **guarantees**:
- it attaches what it is given **in the order given**: row i of the result carries row i of every producer, observer i and address i;
- producer rows, observer count and address count all equal `batch`;
- the addresses obey the `DecisionAddress` domain and are unique;
- each observer side equals its address's owner.

What it does **not** establish: that producer row i belongs to address i. The producers are unlabelled arrays, so two decisions of the same owner whose addresses are exchanged are not detected here. That binding belongs where rows are selected from the rollout (the W5 gate below).

The assembler's fact-level paths, `_assemble_unbound` and `_prepare_unbound_facts`, are private and named as unbound; they exist for synthetic projector tests.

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
   - A given active mask is admitted by exact type before any conversion: an exact `numpy.ndarray` or a concrete device array, dtype bool, shape `[batch, 12]`, every byte 0 or 1. A nested list, a masked array, an object with `__array__` and a bool array backed by other byte values are refused. It is checked whether or not a Pokémon fact reads it.
   - Every prepared array is a fresh copy.
2. **Projects on the device** through `gpu_engine.v6_state_projector` under `jax.jit`. The compiled function is built once per call signature (batch size, fact keys, mask given) and reused.

**The result is frozen** and is built only by `assemble`: a public construction of `Assembled` refuses.
- `blocks` is a read-only mapping of the projector's immutable JAX arrays.
- `bad` is the immutable bool mask `[batch]`.
- `addresses` is a fresh read-only int64 `[batch, 3]` header over immutable bytes on every access, so changing one returned header's flags, shape or strides changes nothing held.
- The blocks and the bad mask are bitwise equal to the reference projector's on the same prepared facts.

Only STATE blocks are assembled here.

## Mandatory admission gate for W5 (collection switch-on)

W5 does not pass review without all three of these. Each is now in code, tested by `tests/test_v6_live_switch_on.py`:

- one selection: `gpu_engine.v6_collection.V6Collector.decide` takes the whole step and selects rows once, inside, the upstream admission and error of each row included. It is the boundary of one step; no rollout loop calls it yet;
- int32 at the tracker: `gpu_engine.v6_collection.side_condition_producers` checks each engine leaf it reads;
- nothing silently unwritten: `pokezero.v6_admission` (see `docs/v6_contract.md`), and the assembler refuses a fact that another component writes.

The requirements themselves:

1. **One selection.** In collection, producer rows, observers and addresses are taken by **one** selection of the rollout: one index applied to all of them in one place, as `gpu_engine/v5_device_rollout.py:423–433` does for the v5 fields. A test on a batch holding several decisions of the **same owner** shows that a selection applied to only some of them cannot occur, or is refused.
2. **int32 at the tracker.** Every tracker field a source reads is shown to be int32 before its first conversion or compile boundary.
3. **Nothing declared is silently unwritten.** No v6 declaration is admitted for training or serving while `v6_state_projector.not_projectable_yet(declaration)` is non-empty (`v6_state_projector.ADMISSION_CONDITION`; activation condition 4 in `docs/v6_contract.md`). The assembler carries the projector's named refusal forward: a fact of a declared block that the projectors do not write (for example `opponent_disabled_move`) is refused, not dropped with the unknown keys.

## Fact sources (`gpu_engine.v6_fact_sources`)

`SOURCES` lists each engine group's producer array, its layout, the fact names it emits and the conversion between them. Conversion means taking an absolute-side array to observer-relative `self_`/`opp_` facts.

Sources are read through `V6Assembler.assemble`. Nothing in this module knows decision addresses: the reader `_unbound_source_facts` and the conversions `_observer_relative` and `_screen_facts` are private and unbound. `SOURCES` itself is a public, read-only table naming each group's producer array, layout and facts; its `read` field references that private arithmetic. Everything here runs in NumPy on the host.

Rules for every source:
- the producer array and the observer sides are already int32, and a source never converts them;
- a row whose observer side is not 0 or 1 gets -1 in every fact, so the projector would mark it bad (the public operation refuses such a row before reading any source);
- facts are distinct across sources, and each one is a fact name the projector knows.

**Today, two sources.** Both are int32 `[B, 2, 2]`, absolute side then two conditions, as turns remaining. `screens` holds (Reflect, Light Screen) and `team_guards` holds (Safeguard, Mist). `side_condition_producers` stacks each pair from the engine's own counters (`BattleState.reflect_counter`, `light_screen_counter`, `safeguard_counter`, `mist_counter`). Together they give all eight side-timer facts. The tracker field #2094 planned, `Trackers.side_screens`, does not exist in the engine, and nothing reads it.

**Later groups.** Hidden lengths (Disable, locked moves, Uproar) are counted from public information as a 1-based count of turns active at the request: the turn the condition starts reads 1, a mid-turn request included, and 0 means absent (see `docs/v6_contract.md`, the duration fills). Each of those sources must show that two engine states with the same public history and different hidden remaining lengths give byte-identical facts, on the device and on the legacy producer, and that a condition created this turn reads 1 at a mid-turn request. The delayed attack is a countdown of turns until it lands, because its length is fixed and public.
