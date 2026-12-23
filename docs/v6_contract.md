# The v6 input contract (skeleton)

`src/pokezero/v6_contract.py` defines the v6 input contract: its schema strings, the descriptors of the blocks a run may declare, the declaration and its digest, and the v6 observation type. It declares; it admits nothing. Only the v6 modules import it. The live catalogue, the block writers, the admission gate and the v6 entry points are in "The live switch-on" below. Search and play under v6 belong to later pull requests.

## What v6 is

v6 is the v5 observation, unchanged, plus an ordered list of declared blocks.

- **Base.** 29 tokens, 41 name columns and 132 numbers per token, exactly as v5 writes them. Token positions: field 0, own Pokémon 1–6, opponent Pokémon 7–12, moves 13–16, switches 17–21, opponent tendency 22, belief 23–28.
- **Blocks.** Each block has a name and a version (its key is `<name>.v<version>`, for example `state.hail.v1`). Each starts at zero weight. In an observation a block is either absent (no key, no tensor) or present.
- **Schema strings.** `pokezero.observation.v6` and `pokezero.training_contract.v6`. The v5 loaders, trainers and evaluators compare the v5 strings by equality, so they refuse data stamped with these.

## Types

| Type | What it holds |
|---|---|
| `V6BlockDescriptor` | One declarable block: name, version, kind, carrier, entry point, tokens, per-state shape, column meanings, divisors, rank, encoder rules, the engine facts it needs, status, initial weight, and the list of open fields. |
| `V6Declaration` | An ordered tuple of descriptors, held by value. One version per block name. May be empty. |
| `V6Observation` | Exactly one public `V5Observation`, the declaration it was written under, and the data of each present block. |

None of them is a subclass of anything a v5 consumer accepts (each type's only base is `object`; the two records are not tuples, not iterable and not sequences), and every public name they expose starts with `v6_`. Every typed v5 slot the consumer tests exercise (observation, configuration, schema, label, batch, checkpoint and loader slots, 49 tests over the v5 contract, data, model, loss, trainer, checkpoint, JAX and Torch paths) refuses a v6 observation, and refuses each record offered in the same place; `RecordsAtV5PathsTests` runs every one of those tests again with each record, and lists the eight cases whose setup must first build the object the slot takes. The untyped v5 helpers behave exactly as they did with the records before they became opaque, each pinned by a regression: the tensor-shape planner `v5_contract.warm_start_shape_plan` raises `TypeError` for a record given as an extra shape on both sides and schedules a target-only one for initialisation; the walkers `v5_data._jsonable`, `v5_data._immutable`, `gpu_engine/v5_collection._as_tuple`, `gpu_engine/v5_collection_data._tuple`, `gpu_engine/v5_evaluation_capture._host`, `gpu_engine/v5_owning_history._freeze` and `v5_run._journal_diagnostics` return the record unchanged (so serialising the result raises `TypeError`), and `v5_data._sha` raises `TypeError`; `v5_cuda_training_component.tensor_tree_sha` digests the record's text, which is the same as before; and `v5_data.validate_batch` checks only the row count of `search_refusal`, so a record there is accepted, while at every other metadata column it is refused. The one stricter change is the run journal's JSON encoder (`v5_run._json` and `v5_run._sha`), whose dataclass fallback turned the earlier records into dicts and now refuses the opaque records with `TypeError`; a test pins that too. No production code builds a v6 record today (no existing module imports this one).

**Exact values.** Every string in a descriptor or declaration is an exact `str` of printable ASCII (0x20 to 0x7e), which also rules out surrogate pairs and look-alike Unicode forms; every number is an exact `int` or `float` (a `bool` is not an `int`; no NumPy scalars, arrays or fractions); every sequence is a `tuple`. Types are tested by identity only (`type(x) is T`), never by `==` or `isinstance`, so a list whose type compares equal to `tuple` is refused. The v5 base a declaration holds names its contract-descriptor digest as exactly 64 lowercase hex characters. Descriptors and declarations are opaque, immutable records: a record holds no state of its own (`__slots__` is only `__weakref__`), so there is no attribute to assign and nothing for `vars()`, `object.__setattr__` or a re-run initialiser to change. Its fields are an immutable tuple, validated and stored once by the constructor in a private store keyed by the record's identity (an entry is used only while its weak reference resolves to that very record, and a late cleanup never removes another record's entry; both guards have a deterministic test). An entry is removed when its record is collected, never at interpreter exit, so a live record stays readable while exit handlers run. Equality and hashing are by validated content, both operands checked first; `_replace`, pickling and copying go through the validating constructor. Anything not exact or not serialisable is refused at construction.

**Where revalidation happens.** Every reader fetches a record's stored fields and re-checks them in one fixed order before using them: the record's exact type and that its constructor built it (a subclass instance, an instance made with `object.__new__` or a plain tuple is refused); the fields' exact length, before any field is read; the exact primitive type of every field, by identity; then the values, including the content of every tuple-valued field. For a declaration that is every block in turn, unique names, a v5 base held as the canonical JSON of exactly the three base fields with a well-formed digest, and, at use, that base being the current one. These operations run the full check: constructing a `V6Observation`, `v6_contract_descriptor`, `v6_extend`, `v6_is_extension_of` and `v0_catalogue_block` (which also checks the registry container). Constructing a declaration, and every other public reader of a record, its own fields, methods and properties included (`v6_key`, `v6_keys`, `v6_block`, `v6_payload`, `v6_digest`, `v6_carrier_layout`, `v6_same_blocks`, `_replace`, equality, hashing, pickling and copying), run every check except the current-base one first, so a declaration restored from another v5 base exists, compares unequal and is refused at use; a record that is not intact is refused with a `ValueError`, never answered. One test classifies every public callable of the module by hand, with the record-typed arguments it takes, enumerates every public method and property of both record types, and feeds each one, through the class with the record as `self` and as an argument, every generated form of an open descriptor with non-empty nested open-field pairs, a closed one and a declaration: over-long (also with its extra element changed afterwards), shortened, not built by its constructor, a str-like value in each string field, a bool in each integer field, a subclass, a plain tuple, and each tuple-valued field as a list, as a list whose type compares equal to `tuple`, empty, with a wrong element, an entry removed, or a str-like, bool or list element. The forms that are well formed are listed by hand and their expected values computed in the test from plain fields. To make records that are not intact the test writes to the private store directly; doing that deliberately, like rebinding a module global or function, is out of scope. Outside the contract, the carrier (`store_layout` and the store reader and writer), the reference and device state projectors and the assembler pass every declaration they are given through `v6_contract_descriptor` before reading or comparing its identity.

**Equality.** Two declarations are equal exactly when their digests are equal, so the v5 base counts as well as the blocks; a declaration built over another v5 base (for example one restored from a pickle made under a different v5 contract) is not equal to the same blocks over the current base, and cannot be extended or compared as an extension. `v6_same_blocks` compares the block lists alone.

A block's kind fixes where it is carried and where it enters the model:

| Kind | Carrier | Enters |
|---|---|---|
| ROWS | today's name ids | the embedding sum |
| LABELS | a label column | the opponent-move head (a training label, never a play-time input) |
| TABLE | a fixed table in the archive | a term added to each token |
| SLOT | `v6_slot_weights` | a term added to the opponent Pokémon tokens |
| STATE | `v6_state` | a term added to the block's tokens |
| BAG | `v6_bag` | the embedding sum (padding id 0 adds nothing) |

Every term is added where the model already sums the name embeddings, the projected numbers, the token type and the position, before the mask.

**Observation data.** Each value is converted to the block's element type and then checked: it must be an exact Python `float` or `int` that the type holds exactly (float32 for slot and state blocks, a non-negative int64 row for bag blocks), finite and in range. A value that would change in conversion is refused, so no non-zero input can become zero (`1e-100` is refused; `2**-149`, the smallest positive float32, is kept exactly). NumPy arrays are accepted and read with `tolist`.

A producer therefore builds its final float32 values itself before handing them to the contract. For example, a turn counter is divided by its divisor in float32 (`np.asarray(turns, np.float32) / np.float32(5)`) and the resulting array is passed in; the Python float `1 / 5` is refused, because 0.2 is not a float32 value.

## Status: declared only

The only status the contract accepts is `DECLARED_ONLY`. A descriptor with any other status, of any type, is refused. A later pull request that admits a block (an encode path, a model layer, collection) adds the check that admission needs.

## Where the refusal holds

The v5 side refuses v6 objects and v6-stamped data at its typed and boundary admission points. The typed points are every function that checks a `V5Observation` or `V5ModelConfig` by exact type or compares a v5 schema string. The boundary points are the ones the tests name: three with a type guard of their own (the v5 encoder, the device adapter's append, and its actor inputs) and eleven boundary refusals whose check is delegated, either to a typed guard they call or to an attribute the v6 type does not have (labels, the batch adapter, the Torch forward, both checkpoint writers, the V2 loader, the actor archive loader, the actor input preparation, the live actor's factory, and the evaluation and search factories). The test suite holds, for each of these, a call with a v5 object that passes and a call with a v6 object that is refused, and a generated mutation that makes that point accept v6 must fail the suite.

Outside the guarantee: helpers that take already-prepared tensors and check nothing about where they came from, for example `v2_trainer.static_v5_loss` and the Torch model's own forward called directly with tensors; and `gpu_engine.v5_model.calc_features`, which returns `None` without reading its inputs when the configuration has no calculator layer.

A known limit: the v5 checkpoint writers trust the runtime they are given. A hand-forged runtime whose `source_contract` is a v6 contract descriptor would be written as a v5-format checkpoint; every v5 loader and the shared checkpoint gate refuse that file. V0 changes no v5 code to close this.

## The declaration digest

`V6Declaration.v6_digest` is the SHA-256 of a canonical JSON payload, computed from the held record after checking it: sorted keys, no whitespace, ASCII only, no non-finite numbers. The payload holds the declaration schema, the two v6 schema strings, the v5 base it extends (the two v5 schema strings and the digest of the v5 contract descriptor, computed when the declaration is built), and every field of every descriptor, in declaration order. Because every string is printable ASCII and every value an exact type, two different declarations cannot share bytes. The digest does not depend on dictionary insertion order or the Python version.

**Append only.** `v6_extend` appends blocks after every declared block; nothing is renumbered or replaced. `v6_is_extension_of(parent)` is true only when the parent's blocks are this declaration's first blocks, unchanged. Any reorder, removal or in-place edit of a declared block gives a different digest. For each observation carrier, `v6_carrier_layout` gives the column range of each block in declaration order, so appending a block appends columns and never moves an earlier one.

## Open fields

Some descriptor fields are fixed by later pull requests. Such a field is OPEN: its value is `None`, and `v6_open` names it with who records the decision. A field is `None` exactly when it is listed. The digest covers open fields as `null` and covers the `v6_open` list, so filling an open field is an edit of the descriptor and gives a new digest; two different filled values give two different digests. A declaration made before the fill keeps its own digest, because it holds its descriptors by value.

Filling an open field records a decision; it implements nothing. The layer, table, writer or label head that uses the decision is built by its own pull request.

A block with any open field can be named in a declaration, but it cannot carry observation data: `V6Observation` refuses it. A carrier's layout is refused while one of its blocks has an open shape.

Open in `V0_CATALOGUE`, and filled in the live catalogue (`pokezero.v6_catalogue`):

| Block | Open field | Live value |
|---|---|---|
| `labels.appended.v1` | columns: the class list | every canonical `move:` id of extension group 1, in committed order (its three typed Hidden Power ids included) |
| `property.v1` | columns: the property columns | `v6_property.COLUMNS`: three name-kind flags, 16 move numbers, 17 type flags |
| `slot.v1` | rank of the slot layer; rules: the bucket fill order | rank 64; v5's 24 belief name columns in their own order |
| `rows.charge.v1` | columns: the move list | Bounce, Dig, Dive, Fly, Razor Wind, Skull Bash, Sky Attack (extension group 3) |

**The opponent's disabled move is not part of `state.restrict.v1`.** That block is three float state columns: Taunt turns and Disable turns on the active Pokémon tokens, and "this move is disabled" on the own move tokens. The opponent's disabled move is its own appended block, `bag.disabled_move.v1`: a BAG name column `opponent_disabled_move` on the opponent Pokémon tokens 7–12, shape (29, 1), holding the move's row id in the move family (so name dropout's unknown row for that family applies, and no vocabulary rows are added), 0 for none. Its rule, read against the Disable handlers and the switch-out and faint paths at Showdown 24c80eef: record the move named by a successful public Disable start on the opposing Pokémon; clear it to 0 on Disable end, when that Pokémon leaves the field (including forced switching and Baton Pass), or when it faints, whether or not a Disable end line is emitted (a switch-out or a faint discards the volatile without its end line, and Baton Pass does not pass Disable on); it is not inherited by a replacement and does not revive on re-entry; an unannounced name is never inferred. Appending it moved the catalogue digest from `b23596ff…` to `1b10a5f0…`; no earlier block changed, and `v6_bag` gains one column, at index 6 (the range [6, 7)). Its writer is `pokezero.v6_bags` (`fold` over public protocol lines, then `disabled_rows`). The device engine emits no Disable events, so the admission gate still refuses the block. Its no-leak tests (`tests/test_v6_live_switch_on.py`) cover a Disable announced, a Disable ending by its end line, the Pokémon switching out (forced or by Baton Pass) and fainting with no end line, a replacement entering, the Pokémon re-entering, a failed repeat application, and a move disabled that was never otherwise revealed.

**Filled since V0.** `rows.universe.v1` and `rows.unknown.v1` record their rules: the extension is ordered, frozen groups (group 1, the latched extension at the pinned simulator, committed as strings; group 2, one unknown row per name family), with the row counts and extension offsets on the v4 configuration. See `pokezero.vocab_extension_groups`. Filling them changed the catalogue digest, as filling an open field does; no observation carrier's layout moved, because rows blocks have no observation carrier.

**What the rows rules freeze, and the migration rule.** An extension offset is an embedding row only over one base vocabulary (row = 1 + base tokens + spare rows + offset), so a frozen configuration is the base identity together with its groups, all committed (`pokezero.vocab_extension_groups`): selecting frozen groups over any other base is refused. When the pinned simulator or the base changes:

1. an extension-only name that disappears keeps its row;
2. a genuinely new extension name goes into a newly declared group, appended after every existing row;
3. a changed base (a name crossing between the base and the extension, a base name gained or lost, a different spare-row count) is a new, explicitly versioned vocabulary lineage with its own declaration and its own rows descriptors; the committed lists and pins of the current lineage are never regenerated;
4. a changed family set keeps group 2 as declared and needs an explicit decision.

Moving the simulator pin therefore starts a new lineage for any name that crosses between the base and the extension. A checkpoint trained on the old lineage cannot be loaded into the new one as it stands: its embedding rows must first be remapped to the new lineage's indices by an explicit, tested growth step.

The catalogue (`V0_CATALOGUE`) lists the declarable blocks. It is not a declaration: a run declares the blocks it wants, in its order. The empty declaration is valid.

## The STATE projector

`pokezero.v6_state_projector` (reference, NumPy) and `gpu_engine.v6_state_projector` (device, JAX) project named engine facts into the STATE blocks. Only v6 modules read them, and every block stays DECLARED_ONLY.

- **Entry points.** There are two:
  - `project(facts, active, batch=...)` projects into the canonical catalogue's blocks;
  - `project_declaration(declaration, facts, active, batch=...)` takes a `V6Declaration`, for example a copy with filled divisors.

  Each derives everything else inside the call from the declaration, after the contract revalidates it: each column's fact name (`FACTS`, the only thing this module adds), scope, tokens, divisor, and whether the block is open. The derivation is cached privately by the declaration's identity digest and never returned. No specification object is exposed.
- **Scopes.** Each scope (`SCOPES`) has three separate parts: its token placement, its input shape per row, and its mask rule.
  - field facts: token 0, one value per row, no mask;
  - the hail flag: token 22, one value per row, no mask;
  - per-Pokémon facts: tokens 1–12 in token order (own Pokémon, then opponent Pokémon), one value per token, masked by the whole active mask [B, 12];
  - `move_disabled`: tokens 13–16, one value per token, no mask;
  - opponent-Pokémon-only facts: tokens 7–12, one value per token, masked by the opponent half of the active mask (columns 6–11). No STATE block uses this scope yet; it is the scope of `bag.disabled_move.v1`'s column.

  Before any derivation the registry is checked whole, whether or not a declared block uses a scope: it holds exactly these five scopes (none missing, none extra); every part is an exact `int`, checked by identity (a bool or an int subclass that compares equal is refused); a scalar input is read only for a single token; a mask is exactly as wide as the input; and each scope writes exactly its own token set with its own mask, so one scope cannot stand in for another. `Scope` is a private tuple record of the projector (it never reaches older generic code); its equality and hashing check both operands first, so `(False,)` never stands for `(0,)`. The union of a block's scope tokens must equal the descriptor's declared tokens: partial, missing or extra tokens are refused. Writes go to each column's tokens. Derived indices and divisors are exact `int`.
- **Facts are int32 counts**: turns remaining, a layer or chain count, a 0/1 flag.
  - Any other dtype the projector sees is refused as a type error.
  - A count below 0 or above its divisor marks its row bad and is written clipped into [0, divisor].
  - A fact that is not given leaves its column at zero. With no facts every block is zero, and a v6 observation built from those blocks projects to its v5 observation unchanged.
  - Keys outside the fact table, for example every key the v4 device tracker readout emits, are ignored.
- **Under `jax.jit`, JAX converts the arguments before the projector sees them.** With x64 off, an int64 array becomes int32, wrapping its values: 4294967297 becomes a count of 1. Python ints also become int32. **Requirement on the producer-wiring PR:** the producers must hand the projector int32 carriers before the first `jit` boundary, and that PR must test it.
- **Quotient table.** Divisors are whole numbers from 1 to 64. The value written for count v with divisor d is the float32 nearest v/d, ties to even (no tie occurs for these quotients).
  - The canonical table is an immutable bytes constant built once from integers. Each projector builds its own array from those bytes, with an explicit dtype and shape, at the point of use.
  - `quotient_table()` returns a fresh read-only copy. Altering an array a caller holds cannot change a projection.
  - Both projectors read the same bytes, so they are bitwise equal, eager or under `jax.jit`, with no division at run time.
- **Boundary.** Revalidation happens when a projector is called from Python, or traced under `jax.jit`. It does not happen on each call of a compiled executable. As in the contract itself, surgery on private module state is outside the guarantee: `object.__setattr__`, or rebinding module attributes such as `FACTS`, `SCOPES`, `WRITTEN_ELSEWHERE`, `PENDING_FACTS`, the byte constant or the private cache.
- **Bounds.** Each divisor is the most the pinned simulator allows: side timers 5, Stockpile 3, the hail flag 1, the delayed-attack countdown 3, Taunt 2, Disable 6, locked-move turns 5, chain count 5, own move disabled 1. A legitimate state therefore never exceeds it.
- **All six catalogue STATE blocks are projectable**, and so is the live catalogue's `state.substitute_evidence.v1`. A declaration whose STATE block is still open refuses that block's facts; the tests keep that mechanism by reopening a block in a test-local declaration.
- **Declared but not projectable yet.** `not_projectable_yet(declaration)` is every block of a declaration that no component writes: its blocks, minus `projectable(declaration)`, minus the blocks named in `WRITTEN_ELSEWHERE` (an explicit table of which component writes which block, never inferred). The table names the writer of each of the eight blocks that are not STATE blocks, and an entry counts only for a closed block. So `not_projectable_yet()` is empty for the live catalogue, and for `V0_CATALOGUE` it is the four blocks with an open field: `labels.appended.v1`, `property.v1`, `slot.v1` and `rows.charge.v1`. A test checks that projectable, written elsewhere and not projectable yet partition each catalogue exactly. A fact another writer reads (`PENDING_FACTS`, today `opponent_disabled_move`) is refused by both projectors and by the assembler whenever its block is declared, so it is never dropped silently.
- **Extending.** A new STATE block is a new contract descriptor plus one `FACTS` entry naming the fact each of its columns reads. A new scope is a new `SCOPES` entry with all three parts. A component that writes a non-STATE block adds itself to `WRITTEN_ELSEWHERE`, with its fact source and its no-leak test.

### Filling a duration divisor

The three duration blocks were filled at Showdown 24c80eef (see below). A later fill, or a re-read at another pin (a new block version), follows the same procedure. A divisor is a maximum duration or count at the simulator pin. `python -m pokezero.v6_state_projector --durations SHOWDOWN_ROOT` is an **inspection aid**, not a source of values. For each listed Gen 3 move or condition it prints the static `duration` and the source of every function handler on the move, on `move.self`, on the move's condition and on the condition itself (`onTry`, `onStart`, `onRestart`, `basePowerCallback`, `durationCallback`, `onResidual`, ...). It also says what it does not print: handlers of other effects, and the battle engine itself.

A person reads those handlers at the chosen pin, considering:
- restart behaviour;
- random ranges;
- residual ordering;
- the phase at which the observation is taken.

Known cases where a static duration alone would mislead:
1. Doom Desire and Future Sight each assign `duration: 3` in their own `onTry`. Future Sight's is inherited from the Gen 4 mod, and the `futuremove` condition itself reports no static duration.
2. Rollout resets its duration to 2 in `basePowerCallback`.
3. Locked moves have a separate random `trueDuration`.
4. Disable's duration is `random(2, 6)`.
5. Disable's `onStart` can add one turn (`duration++`).

Filling a divisor is a descriptor change. It moves the catalogue digest, as filling any open field does.

### Before any v6 block is switched on

These must be done first, each in its own pull request:
1. **Immutable records.** Done: `V6BlockDescriptor` and `V6Declaration` are opaque, immutable records (see "Exact values" and "Where revalidation happens"), with the worker rules' mutation regressions as tests. No descriptor's canonical bytes and no digest moved.
2. **Executable no-leak tests** on both duration producers (device and reference), once they exist. Identical public histories with different hidden rolls must give identical block values, including called moves (Sleep Talk and the like) and mid-turn requests. Silent expiry of an ordinary lock must not leak: Own Tempo can suppress the confusion that marks the end, so the absence of a public end event does not reveal that the lock ended. The producer either fails closed or defines an observable surrogate; it never reads concealed state.
3. **Distinguishable locks.** A test that Uproar, Bide and an ordinary lock are told apart at the same token position (volatile name rows for Uproar and Bide, the last-move column for the ordinary lock).
4. **Nothing declared is silently unwritten.** No v6 declaration may be admitted for training or serving while `v6_state_projector.not_projectable_yet(declaration)` is non-empty (`v6_state_projector.ADMISSION_CONDITION`, pinned by a test). Done: `pokezero.v6_admission` enforces it (see "The live switch-on").

Items 2 and 3 are still open for the duration blocks. The gate refuses those blocks today, because nothing produces their facts.

### The live switch-on

**The live catalogue.** `V0_CATALOGUE` and its digest `1b10a5f0…` are unchanged. `pokezero.v6_catalogue.LIVE_CATALOGUE` is V0 with every open field filled and one block appended last, `state.substitute_evidence.v1`: public upper and lower bounds on the HP left in a Substitute, in 64ths of its starting HP. The live digest is computed (`catalogue_sha256()`), never stored; a caller states the one it expects.

**The admission gate.** `pokezero.v6_admission.admit` is the only way to get an `Admission`, and every v6 entry point requires one: the model configuration and builder, the training step, evaluation, the checkpoint writer and loader, the JAX actor's loader and forward, and the collector. Each runs the whole gate again. It refuses:

1. a wrong type or purpose;
2. a declaration or a live catalogue whose digest is not the one the caller states;
3. a block that is not the live catalogue's own, or that lacks a block it depends on;
4. a declaration for which `not_projectable_yet` is non-empty;
5. a block that needs an engine fact nothing produces (`PRODUCERS` names the producer of each fact, or why there is none).

| Admitted today | Refused today, for want of an engine fact |
|---|---|
| `rows.universe`, `rows.unknown`, `labels.appended`, `property`, `slot`, `state.side_timers` | `state.hail`, `state.delayed`, `state.restrict`, `state.locked`, `state.stockpile`, `rows.charge`, `bag.overflow`, `bag.disabled_move`, `state.substitute_evidence` |

So the full live catalogue has a writer for every block and is still refused. `bag.overflow` has its writer and its public flags, and stays projectable. It is not admitted because the device feature encoder reports more than six volatiles as an error it does not tell apart from other feature errors, so no admitted observation can hold what the block is for. It needs a v6-aware encoder first.

**The vocabulary boundary.** `pokezero.v6_rows.bind_vocabulary` returns an immutable `V6Vocabulary` holding its own copy of a vocabulary. It accepts the registered v4 base (ordered tokens, aliases and spare rows, by declared identity), either plain or with exactly extension groups 1 to 3 in order. `V6ModelConfig` holds it and refuses one whose category identity is not the v5 configuration's. The property table, the belief rows of the slot lanes and the volatile rows are derived from it; no entry point takes such a table from a caller.

**Entry points.** `pokezero.v6_model` (Torch) wraps the unchanged v5 model and adds one zero-start term per block; it runs the gate at every forward and refuses a second forward that starts before the first has ended. `gpu_engine.v6_model` (JAX) is the same actor for evaluation, serving and collection, without v5's damage-calculator layers. `pokezero.v6_training` holds one training step, one evaluation pass and the checkpoint. `gpu_engine.v6_collection` holds the boundary of one collection step. There is no v6 rollout loop, trainer loop or actor archive. Both weight loaders check the whole state (names, shapes, float32, finite values) before they load or drop any tensor.

**Appended labels.** With `labels.appended.v1`, a batch is trained or evaluated only with a `v6_training.OpponentLabels` record: every decision of the batch once, by address, with its class or "not known", bound to the declaration and the complete ordered class list. It must agree with the batch's plain v5 labels; an appended action has no plain label.

**What a collection step states.** `V6Collector.decide` refuses a step whose schemas, category or label vocabulary, view or set source are not the actor's, and a selected row the public encoder did not admit. `v6_collection.observed_step` reads these from a real public observation.

**Open: no encoder writes extension rows.** An extended vocabulary refuses every device encoder, so every real observation today is stated under the plain vocabulary, and the collector refuses it for a model that declares `rows.universe`. A real observation can be collected only under a declaration without the rows blocks (`property`, `slot` and `state.side_timers` need none).

### The duration fills at Showdown 24c80eef

`state.delayed.v1`, `state.restrict.v1` and `state.locked.v1` were filled at Showdown `24c80eefdadc02bbcac1d3a3e69c9f89dad244f7`, the accepted mechanics target. Each block's rules record the convention, the bounds and the pin.

| Column | Divisor | What it counts |
|---|---|---|
| `own_side_turns_until_delayed_attack`, `opponent_side_turns_until_delayed_attack` | 3 | A **countdown**: turns until the attack lands on that side, counting the current turn. It reads 3 on the turn Future Sight or Doom Desire is used (a mid-turn request included), then 2, then 1 on the turn it lands, and 0 when none is pending. |
| `taunt_turns` | 2 | Turns active, 1-based |
| `disable_turns` | 6 | Turns active, 1-based: a 2 to 5 roll, plus one when the target has no move still queued that turn (ordinarily because it has already moved; `!this.queue.willMove(pokemon)` in Disable's `onStart`) |
| `own_move_disabled` | 1 | A 0 or 1 flag |
| `locked_move_turns` | 5 | Turns active, 1-based. It folds the ordinary lock (Outrage, Thrash, Petal Dance: at most 3), Bide (at most 3) and Uproar (at most 5). Bide and Uproar have their own volatile name rows; the ordinary lock has none and is told apart by the last-move name column. |
| `chain_count` | 5 | Rollout and Ice Ball: the uses so far in the current chain, as the simulator counts them (1 to 5). Fury Cutter: the consecutive successful hits so far, capped at 5, because its power stops rising after the fourth; a hit on a substitute does not advance it. |

**Convention.** Every turn column other than the delayed attack is a 1-based count of turns active as seen at the request. The turn on which the condition starts reads 1, including at a mid-turn request before any residual. 0 means absent, and only absent. The delayed attack is a countdown instead, because its length is fixed and public.

**Producer notes.**
- The delayed-attack countdown starts on the successful use (the public `-start` line, which names the user), not on every attempted use. A second use into a slot that already has a pending attack fails without refreshing it. The pending attack belongs to the target side's slot, not to a Pokemon: it stays when the target switches.
- A hit on a substitute does not advance a Fury Cutter chain.

**Requirements on the producers.** These are recorded in the rules and tested by the PRs that build the Disable, lock and Uproar fact producers. Today the contract records them as rule text only; no test in this repository executes them yet.
- **No leak.** The columns are counted from public information only. Two states with the same public history and different hidden remaining lengths give byte-identical columns, on both the device and the reference producer.
- **Mid-turn creation.** A condition created this turn and seen at a mid-turn request (Baton Pass, Explosion, a KO) reads 1. This is a named test on both producers.

**Evidence.** The scenario pack was run at the pin, and its traces were checked by a separate script. Two claims are read from source rather than executed:
- a Disable that gains its extra turn (the target has already moved that turn, as when the Disable user is slower) is never observed at remaining duration 6 at a request (this does not affect the bound under the turns-active convention);
- no other Gen 3 effect extends these counters.

## The v5-over-v6 identity

A v6 observation whose blocks are all absent or all zero projects to exactly its v5 observation: `v6_project_v5` returns the held `V5Observation` object. A non-zero block has no v5 projection and is refused, never dropped.

The tests show this on the five recorded v4 states of `tests/data/golden_corpus_sample` (one game), lifted to v5 through `append_belief_tokens` with no-source posteriors. Those states carry no real belief content; `recorded_v5_states` in the test is the place to add stored recorded v5 states when they exist.

## What this contract does not do

These are limits of `v6_contract.py` itself, not of the modules built on it.

- It does not encode, train, collect, search or play, and admits no block.
- It does not define model, checkpoint or archive schemas for v6, or a set-of-versions identity.
- It leaves the v5 model, contract and registered capture identities unchanged: the v5 sources are not edited, and the v5 contract descriptor and the capture source binding are the same with or without this module. The tests show this relatively, in fresh interpreters of the same tree (without a v6 import, around one, and after one), with no literal value of the capture binding, which moves with every engine change; and structurally, by showing that the capture's registered source files neither list nor statically import any v6 module (dynamic imports are covered by the literal source scans of the v6 tests). What the relative test does not catch, and the literal pin it replaces did, is any cross-revision change to the capture binding: that is not a property of the v6 code, and the capture code's own test (`tests/test_v5_evaluation_capture.py`) checks only the binding's current-tree consistency (its registered inventory against the files present). A provenance fingerprint taken over the whole package changes, as it does whenever any file is added.
