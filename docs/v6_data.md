# The v6 training carrier

`pokezero.v6_data` holds v6 training data next to an unchanged v5 training batch. Nothing produces or consumes it yet; the later wiring fills it, and every block stays DECLARED_ONLY.

## Store layout

`store_layout(declaration)` lists the blocks a declaration carries, in declaration order: every block with an observation carrier (`v6_state`, `v6_bag`, `v6_slot_weights`) and no open field. Each entry gives the block key, its array file (`v6__<key>.bin`), its element type (float32, or int64 for name columns), its per-row shape and its declared tokens. All of these are read from the descriptor.

- A block with an open field is absent; `absent_blocks` lists it by key.
- `layout_sha256` is the digest of the layout together with the declaration's own digest, so one layout identifies one exact declaration.
- Entries are keyed by block, not by position:
  - appending a block to a declaration appends one entry;
  - filling an open field adds that block's entry at its declaration position;
  - in both cases no existing entry changes.

For the V0 catalogue the layout is hail, side timers, Stockpile (float32, 29 × columns) and the volatile overflow bag (int64, 29 × 6). The slot block and the three state blocks with open divisors are absent.

## V6Batch

`V6Batch(base, declaration, blocks)` validates, then **owns**, everything it holds.

**The base.** One explicit v5 `TrainingBatch`, checked by `v5_data.validate_batch`, is stored as a canonical snapshot under a fixed schema derived from the v5 contract:
- every non-`None` field except `step_metadata`, and every v5 target array (`ARRAY_SHAPES`), becomes (dtype, shape, immutable bytes). A tuple-backed field becomes an array here, as the v5 writer stores it;
- `step_metadata` and the v5 `STATIC` and `META_ROWS` columns become canonical JSON bytes of plain values: str-keyed mappings, sequences, str, int, bool, finite float and `None`. Anything else is refused rather than held by reference;
- only fields whose default is `None` may be `None`.

The complete snapshot is then validated once through the full `TrainingBatch` constructor. So nothing is accepted at construction that access would refuse: a caller's rewards array whose header is reshaped after the v5 batch was built is refused here.

`v6_base` rebuilds a fresh `TrainingBatch` from the snapshot on every access: arrays are fresh read-only headers over the owned bytes, and JSON values are freshly decoded. Nothing a caller still holds, and no file on disk, can change a constructed batch.

**The declaration** is revalidated by the contract.

**The blocks** are exactly the layout's, held as immutable bytes. Each block is checked as follows:
- it has the descriptor's element type and shape `(rows, *row shape)`;
- nothing is converted, so another dtype is refused;
- float values must be finite and name ids non-negative;
- state and name data must be zero outside the declared tokens.

`v6_block(key)` returns a fresh read-only array.

**Not a v5 batch.** A `V6Batch` is not a `TrainingBatch`, not a subclass of one and not a mapping. Every public name it has starts with `v6_`.

**Vocabulary binding.** `v6_category_vocabulary_sha256` is the base's category vocabulary identity. It binds every name id the batch carries: the base's categorical ids and the volatile overflow bag. A store is read only under the vocabulary it was written under, even when shapes and integers coincide.

**From observations.** `v6_batch_from_observations(base, observations)` joins one `V6Observation` per row to the base's rows by **decision address**, never by position. A permuted input produces the correctly re-associated batch. Each row must match its observation's:
- address;
- legal-action mask. The base's mask must be a bool array `[rows, actions]`, compared without truth-value conversion: a mask holding 2 in place of `True` is refused;
- category vocabulary identity;
- label vocabulary identity;
- the four model-input arrays.

A duplicate or missing address refuses, and so does a carried block missing from an observation.

**Projection.** `v6_batch_project_v5` returns a fresh v5 batch only when every block, the bag included, is zero. Otherwise it refuses, and never drops a block.

## Batch consumers

`tests/test_v6_data.py` finds every function on main that reads a v5 batch by an AST scan. It recognises:
- any `x.v5_columns`;
- `getattr`, `hasattr` or `setattr` with the constant `'v5_columns'`, in any layout, also as `builtins.getattr` and so on;
- `isinstance(x, TrainingBatch)`, also inside a tuple or union, and under an imported alias (`from ... import TrainingBatch as TB`);
- `type(x) is` / `is not` / `==` / `!=` `TrainingBatch`, either way round, also under an alias.

Each form is tested by a planted fixture that must be found and that makes the completeness test fail. For each function found, the tests hold a direct control and a direct refusal, plus a generated "accept v6 here" mutation that the function's tests must catch.

**What the scan cannot see:**
- attribute names built at run time (`getattr(x, name)` with a variable name, `operator.attrgetter`, `vars(x)`, `x.__dict__`);
- the builtins reached another way (`g = getattr; g(x, 'v5_columns')`, `import builtins as b`), and `TrainingBatch` rebound by assignment rather than imported under an alias;
- code that uses only other batch fields;
- consumers outside `src`, `gpu_engine` and `scripts`.

**`attach_batch`'s narrower guarantee.** This function takes a behaviour batch (one with no v5 columns yet). Its mutation hands it the converted v5 batch, which it refuses at its later original-prefix comparison instead of at its first check. That shows the initial refusal boundary is exercised. It is not evidence that a v6 batch could otherwise be accepted end to end.

## Store

The store is the canonical serialisation of the batch's own snapshot: **one manifest** (`v6_metadata.json`) and one raw little-endian file per array, all in **one namespace**. No v5 reader or writer is called.

**The manifest** lists, each in its own partition under a fixed schema:
- `base_none`: the base fields that are `None`, in field order (only fields whose default is `None`);
- `base_arrays`, `v5_arrays` and `blocks`: every array with its exact dtype, shape and sha256;
- `base_json`, `v5_static` and `v5_rows`: the `step_metadata`, `STATIC` and `META_ROWS` values;
- the declaration, vocabulary and layout identities, the row count and the manifest's own digest.

File names are derived from (partition, field name) as `base__<field>.bin`, `v5__<field>.bin` and `v6__<block>.bin`, never read from the manifest, so no file can be owned by two fields.

`write_v6_cache(path, batch)` writes every file into a temporary sibling, `.<name>.writing-<id>`, with the manifest last, then renames the directory into place.
- A refused or failed write leaves nothing at `path`.
- No `metadata.json` is ever written, not even in the sibling, so the sibling is never a readable v5 cache. This removes the interruption window of the previous design.
- If the process dies mid-write, the sibling stays. The next write to `path` refuses and names it; it is never deleted silently. Siblings are found by the literal filename prefix `.<name>.writing-`, never by a pattern built from the destination (a destination named `store[3]` is handled literally).

Every v5 and v2 cache reader opens `<dir>/metadata.json`, so none of them can open a v6 store.

`read_v6_cache(path, declaration, category_vocabulary_sha256=...)` derives the complete expected inventory and field sets itself, from the v5 contract and the declaration, and refuses anything not exactly equal:
- another declaration or vocabulary, naming both digests;
- a changed manifest digest, schema or batch schema;
- a repeated JSON key in the manifest;
- an extra or missing field in any partition, or a field in the wrong partition (a category vocabulary field in the row metadata is refused, so a store cannot shadow the vocabulary it names);
- a static vocabulary that differs from the manifest's;
- an extra or missing file;
- a bool where an int belongs (the row count, any dimension);
- a dtype or shape other than the canonical one; v5 target and block shapes are derived, not read;
- a layout that differs as canonical serialised bytes.

It reads each file once, checks those bytes (sha256 and exact length) and builds the snapshot from the same bytes, converting nothing.

**It checks the result, not only the inputs.** Before returning, it compares the reconstructed batch's category and label vocabulary, declaration digest, batch schema and row count with what was asked for and what the manifest states. It also requires the batch's own snapshot to equal the one read: the store must be the canonical serialisation of its batch.

## Boundary

Revalidation happens at construction, at writing and at projection. Surgery on a constructed object (`object.__setattr__` on its private slots) is outside the guarantee. A declaration swapped in that way is still caught at the next write or projection.
