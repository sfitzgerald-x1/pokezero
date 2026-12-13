# The v6 input contract (skeleton)

`src/pokezero/v6_contract.py` defines the v6 input contract: its schema strings, the descriptors of the blocks a run may declare, the declaration and its digest, and the v6 observation type. It declares; it admits nothing. No existing module imports it, and every v5 consumer refuses its types. Encoding, model layers, checkpoints, collection, search and play under v6 belong to later pull requests.

## What v6 is

v6 is the v5 observation, unchanged, plus an ordered list of declared blocks.

- **Base.** 29 tokens, 41 name columns and 132 numbers per token, exactly as v5 writes them. Token positions: field 0, own Pokémon 1–6, opponent Pokémon 7–12, moves 13–16, switches 17–21, opponent tendency 22, belief 23–28.
- **Blocks.** Each block has a name and a version (its key is `<name>.v<version>`, for example `state.hail.v1`). Each starts at zero weight. In an observation a block is either absent (no key, no tensor) or present.
- **Schema strings.** `pokezero.observation.v6` and `pokezero.training_contract.v6`. Every v5 loader, trainer and evaluator compares the v5 strings by equality, so it refuses data stamped with these.

## Types

| Type | What it holds |
|---|---|
| `V6BlockDescriptor` | One declarable block: name, version, kind, carrier, entry point, tokens, per-state shape, column meanings, divisors, rank, encoder rules, the engine facts it needs, status, initial weight, and the list of open fields. |
| `V6Declaration` | An ordered tuple of descriptors, held by value. One version per block name. May be empty. |
| `V6Observation` | Exactly one public `V5Observation`, the declaration it was written under, and the data of each present block. |

None of them is a subclass of anything a v5 consumer accepts, and every public name they expose starts with `v6_`, so a v5 reader that reads attributes by name finds none it knows.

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

## Status: declared only

The only status the contract accepts is `DECLARED_ONLY`. A descriptor with any other status is refused. A later pull request that admits a block (an encode path, a model layer, collection) adds the check that admission needs.

## The declaration digest

`V6Declaration.v6_digest` is the SHA-256 of a canonical JSON payload: sorted keys, no whitespace, ASCII only, no non-finite numbers. The payload holds the declaration schema, the two v6 schema strings, the v5 base it extends (the two v5 schema strings and the digest of the v5 contract descriptor), and every field of every descriptor, in declaration order. The digest is therefore independent of dictionary insertion order and of the Python version.

**Append only.** `v6_extend` appends blocks after every declared block; nothing is renumbered or replaced. `v6_is_extension_of(parent)` is true only when the parent's blocks are this declaration's first blocks, unchanged. Any reorder, removal or in-place edit of a declared block gives a different digest. For each observation carrier, `v6_carrier_layout` gives the column range of each block in declaration order, so appending a block appends columns and never moves an earlier one.

## Open fields

Some descriptor fields are fixed by later pull requests. Such a field is OPEN: its value is `None`, and `v6_open` names it with who fills it. A field is `None` exactly when it is listed. The digest covers open fields as `null` and covers the `v6_open` list, so filling an open field is an edit of the descriptor and gives a new digest. A declaration made before the fill keeps its own digest, because it holds its descriptors by value.

A block with any open field can be named in a declaration, but it cannot carry observation data: `V6Observation` refuses it. A carrier's layout is refused while one of its blocks has an open shape.

Open in this version:

| Block | Open field | Filled by |
|---|---|---|
| `rows.universe.v1` | rules: ordered extension groups, row strings, row count | the vocabulary pull request |
| `rows.unknown.v1` | rules: the row string and position of each family's unknown row (one row per family: own move, possible move, possible ability, possible item, traced ability, species) | the vocabulary pull request |
| `labels.appended.v1` | columns: the class list | the model pull request |
| `property.v1` | columns: the property columns | the property-table pull request |
| `slot.v1` | rank of the slot layer; rules: the bucket fill order | a later decision; the slot-weights pull request |
| `state.delayed.v1`, `state.locked.v1` | divisors | the state pull request, read from the pinned simulator |
| `state.restrict.v1` | shape, columns, divisors, rules: how the opponent's disabled move is represented | a later decision, then the state pull request |
| `rows.charge.v1` | columns: the move list | the vocabulary pull request with the engine group |

The catalogue (`V0_CATALOGUE`) lists the declarable blocks. It is not a declaration: a run declares the blocks it wants, in its order. The empty declaration is valid.

## The v5-over-v6 identity

A v6 observation whose blocks are all absent or all zero projects to exactly its v5 observation: `v6_project_v5` returns the held `V5Observation` object. A non-zero block has no v5 projection and is refused, never dropped.

The tests show this on the five recorded v4 states of `tests/data/golden_corpus_sample` (one game), lifted to v5 through `append_belief_tokens` with no-source posteriors. Those states carry no real belief content; `recorded_v5_states` in the test is the place to add stored recorded v5 states when they exist.

## What this contract does not do

- It does not encode, train, collect, search or play, and admits no block.
- It does not define model, checkpoint or archive schemas for v6, or a set-of-versions identity.
- It changes no existing file's behaviour: the v5 contract and model sources are unchanged, so every v5 observation, checkpoint, archive, compiled program and cache key is unchanged.
