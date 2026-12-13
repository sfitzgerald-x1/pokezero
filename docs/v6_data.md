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

`V6Batch(base, declaration, blocks)` holds three things:
- one explicit v5 `TrainingBatch`, revalidated by `v5_data.validate_batch`;
- a `V6Declaration`, revalidated by the contract;
- the data of exactly the layout's blocks.

**Block data.** Each block is a numpy array of the descriptor's element type and of shape `(rows, *row shape)`. The checks are:
- nothing is converted, so another dtype is refused;
- float values must be finite;
- name ids must be non-negative;
- state and name data must be zero outside the declared tokens.

The data is held as immutable bytes. `v6_block(key)` returns a fresh read-only array on every call.

**Not a v5 batch.** A `V6Batch` is not a `TrainingBatch`, not a subclass of one, and not a mapping; every public name it has starts with `v6_`. Every function on main that reads a v5 batch's columns, or checks for a `TrainingBatch` by type, fails when given one. `tests/test_v6_data.py` finds those functions by a scan, holds a direct control and a direct refusal for each, and generates an "accept v6 here" mutation for each that its tests must catch.

**Projection.** `v6_batch_from_observations(base, observations)` builds a batch from one `V6Observation` per row. Each observation's v5 inputs must equal its row, and a carried block missing from an observation is refused. `v6_batch_project_v5` returns the v5 batch only when every block is zero; otherwise it refuses, and never drops a block.

## Store

`write_v6_cache(path, batch)` writes a v6 store in four steps:
1. it writes the v5 part with `v5_data.write_cache` into a temporary sibling directory;
2. it moves that metadata into `v6_metadata.json`, so no `metadata.json` remains;
3. it adds one `.npy` file per block;
4. it renames the directory into place.

A refused or failed write leaves nothing at `path`. Every v5 and v2 cache reader opens `<dir>/metadata.json`, so none of them can open a v6 store.

`read_v6_cache(path, declaration)` requires the run's declaration and checks, in order:
- that the store was written under that declaration; otherwise it refuses, naming both digests;
- that the layout equals the declaration's;
- every digest;
- the v5 part, which it rebuilds through `v5_data.VerifiedCache` itself.

## Boundary

Revalidation happens at construction, at writing and at projection. Surgery on a constructed object (`object.__setattr__`) is outside the guarantee. The two exceptions it does catch are a different v5 batch or a different declaration swapped in: the constructor's checks see those at the next write or projection.
