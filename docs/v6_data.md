# The v6 training carrier

`pokezero.v6_data` holds v6 training data next to an unchanged v5 training batch. Nothing produces or consumes it yet; the later wiring fills it, and every block stays DECLARED_ONLY.

## Store layout

`store_layout(declaration)` lists the blocks a declaration carries, in declaration order: every block with an observation carrier (`v6_state`, `v6_bag`, `v6_slot_weights`) and no open field. Each entry gives the block key, its array file (`v6__<key>.npy`), its element type (float32, or int64 for name columns), its per-row shape and its declared tokens. All of these are read from the descriptor.

- A block with an open field is absent; `absent_blocks` lists it by key.
- `layout_sha256` is the digest of the layout together with the declaration's own digest, so one layout identifies one exact declaration.
- Entries are keyed by block, not by position:
  - appending a block to a declaration appends one entry;
  - filling an open field adds that block's entry at its declaration position;
  - in both cases no existing entry changes.

For the V0 catalogue the layout is hail, side timers, Stockpile (float32, 29 × columns) and the volatile overflow bag (int64, 29 × 6). The slot block and the three state blocks with open divisors are absent.

## V6Batch

`V6Batch(base, declaration, blocks)` validates, then **owns**, everything it holds.

**The base.** One explicit v5 `TrainingBatch`, checked by `v5_data.validate_batch`, is stored as a deep-frozen snapshot:
- every array becomes immutable bytes with its dtype and shape;
- every nested mapping and sequence (address records, step metadata, the label vocabulary) becomes tuples;
- any other kind of object is refused rather than held by reference.

`v6_base` rebuilds a fresh, validated `TrainingBatch` from the owned bytes on every access, with read-only arrays. Nothing a caller still holds, and no file on disk, can change a constructed batch.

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
- legal-action mask;
- category vocabulary identity;
- label vocabulary identity;
- the four model-input arrays.

A duplicate or missing address refuses, and so does a carried block missing from an observation.

**Projection.** `v6_batch_project_v5` returns a fresh v5 batch only when every block, the bag included, is zero. Otherwise it refuses, and never drops a block.

## Batch consumers

`tests/test_v6_data.py` finds every function on main that reads a v5 batch by an AST scan. It recognises:
- any `x.v5_columns`;
- `getattr`, `hasattr` or `setattr` with the constant `'v5_columns'`, in any layout;
- `isinstance(x, TrainingBatch)`, also inside a tuple or union;
- `type(x) is` / `is not` / `==` / `!=` `TrainingBatch`, either way round.

Each form is tested by a planted fixture that must be found and that makes the completeness test fail. For each function found, the tests hold a direct control and a direct refusal, plus a generated "accept v6 here" mutation that the function's tests must catch.

**What the scan cannot see:**
- attribute names built at run time (`getattr(x, name)` with a variable name, `operator.attrgetter`, `vars(x)`, `x.__dict__`);
- code that uses only other batch fields;
- consumers outside `src`, `gpu_engine` and `scripts`.

**`attach_batch`'s narrower guarantee.** This function takes a behaviour batch (one with no v5 columns yet). Its mutation hands it the converted v5 batch, which it refuses at its later original-prefix comparison instead of at its first check. That shows the initial refusal boundary is exercised. It is not evidence that a v6 batch could otherwise be accepted end to end.

## Store

`write_v6_cache(path, batch)` writes a v6 store in four steps:
1. it writes the v5 part with `v5_data.write_cache` into a temporary sibling, `.<name>.writing-<id>`;
2. it moves that metadata into `v6_metadata.json`, so no `metadata.json` remains;
3. it adds one `.npy` file per block;
4. it renames the directory into place.

A refused or failed write leaves nothing at `path`.

**The interruption window.** Between the v5 writer finishing and the metadata move, the sibling is an ordinary readable v5 cache. If the process dies in that window, the sibling stays.
- The next write to `path` refuses and names the sibling; it is never deleted silently.
- No cheap way exists to keep `metadata.json` out of the sibling until the rename, because `v5_data.write_cache` writes it as its last step. Doing so would mean changing the v5 writer, which is out of scope here.

Every v5 and v2 cache reader opens `<dir>/metadata.json`, so none of them can open a published v6 store.

`read_v6_cache(path, declaration, category_vocabulary_sha256=...)`:
- refuses another declaration or vocabulary, naming both digests;
- checks the metadata digest and the batch schema;
- compares the layout as canonical serialised bytes, never by Python equality, so a bool never passes for an int;
- requires the file inventory to equal the layout exactly: an undeclared file refuses;
- requires every array's dtype and shape to equal the canonical ones before use, and converts nothing;
- reads each file once, hashes those bytes, and builds each array from the same bytes;
- has the v5 part checked by `v5_data.VerifiedCache` over a private copy of the checked bytes, then owned by the returned batch.

## Boundary

Revalidation happens at construction, at writing and at projection. Surgery on a constructed object (`object.__setattr__` on its private slots) is outside the guarantee. A declaration swapped in that way is still caught at the next write or projection.
