# Search-side set-table pins

A search-table pin (`src/pokezero/search_tables.py`) names one Showdown commit. The Gen 3 random-battle tables
(`data/random-battles/gen3/sets.json`) and generator (`teams.ts` and its built `teams.js`) move together at that
commit. The pin also names the rules version of this repository's Python port of the generator
(`randbat.GEN3_RULES`).

- `pinned` is the commit that every model input, training run and evaluation uses. It remains the default
  everywhere.
- `sets-24c80eef` is a later commit. The search server can draw its hidden worlds from it (law 3 only, below); every model
  input stays on `pinned`.

## Rules versions

The default rules (`f76228a1`) reproduce the pinned port byte for byte: the same variant list, source hash and
disk cache. Any other rules version enters the source hash, so it never shares an identity or a cache with the
default.

`24c80eef` differs only where that commit's `teams.ts` differs:

- the Poison move checker no longer waives itself when a Bug move is present;
- Unown takes its whole movepool, and one Hidden Power survives;
- `getItem` drops the Bulk Up + Substitute Salac Berry rule;
- `getItem` moves Shedinja's Lum Berry below the Choice Band rules, and Farfetch'd's Stick below the Berry Sweeper
  rules.

Two upstream generator changes do not touch set enumeration. The lead rule (Dugtrio and Wobbuffet never lead)
changes team order only: the Gen 3 code passes `isLead` but never reads it. The Flail/Tyranitar incompatibility
belongs to the joint team model, which is regenerated per pin.

## Derived tables

`scripts/search_tables_generate.cjs` reuses the exact enumerator of `scripts/gen3_generator_weights.cjs` unchanged,
binding it to a registered commit and its executed build instead of the single pinned one. It writes:

- the exact per-variant weight table, over the variant list exported with
  `scripts/export_gen3_variant_manifest.py --rules <version>`;
- the joint team model.

The weight table is refused if any generated set is missing from that variant list. `search_tables.PACK` records
each pin's files and hashes. `pack_payload` reads them through one strict loader and refuses, as `SearchTableError`, any of the following: a file that is too large or unreadable; not strict JSON (duplicate keys, non-finite numbers, oversized integers or nesting); the wrong shape; or a file whose self-hash, recorded hash or commit/build binding differs.

`load_source` binds a checkout to a pin in four ways:

- its table and generator files, byte for byte;
- its git commit, when it is a git checkout;
- its executed generator build: every JS/JSON file the Gen 3 generator loads, including inherited generators and dependencies, hashed by the offline compiler's definition;
- the source hash of the enumerated universe, which also covers the built simulator, the data sources and the resolved dex.

A checkout without a working simulator build, or with a changed inherited generator, cannot pass. Every filesystem, subprocess or parse failure is refused as `SearchTableError`. A cached universe is reused only if its embedded source hash is the one requested.

Rebuild for a pin from a clean, built checkout of its commit (`npm ci && node build`):

```sh
PYTHONPATH=src:. python scripts/export_gen3_variant_manifest.py --root "$ROOT" --rules 24c80eef --output variants.json
node scripts/search_tables_generate.cjs weights "$ROOT" 24c80eefdadc02bbcac1d3a3e69c9f89dad244f7 variants.json \
  src/pokezero/data/gen3_generator_weights-24c80eef.json
node scripts/search_tables_generate.cjs team-model "$ROOT" 24c80eefdadc02bbcac1d3a3e69c9f89dad244f7 \
  src/pokezero/data/gen3_team_model-24c80eef.json
```

At the pinned commit, the same commands reproduce the existing team model byte for byte, and the existing weight table's species, variant order and per-context weights exactly. The weight file itself is not byte-identical: it records this script's digest and not the original enumeration digest.

## Not covered by a pin

- **Model inputs:** vocabulary, calculator tables and belief lanes stay on the commit the model was trained on.
- **Mechanics:** dex data and battle mechanics come from the engine's own pinned build.
- **Moves new since the default pin** fall outside the default vocabulary. Psybeam is not yet modeled with its
  confusion secondary in the GPU engine, so it plays as plain damage.

## World tables and the search server

`search_tables.world_tables(name, root)` loads everything a world would be drawn from under one pin, after `load_source` has verified the checkout (files, commit, executed build, source hash):

- the randbat source;
- the exact K1 prior over that source's variants, built from the pin's own generator weights and team-context counts (which must cover exactly its context-dependent species) and checked against the pin's recorded hash;
- the pin's joint team model.

For `pinned`, these are exactly the default objects: the same files, `K1_PRIOR_SHA256`, and the default team-model path.

**Serving another pin's worlds** (`--search-tables NAME --search-tables-root ROOT`):

- **Two sources.** The encoder-bound source is always `pinned`: B2 admits the root against it and builds the network's
  inputs from it, so those inputs are byte-identical to a default server's. The world source is the pin's, registered
  with its world tables and bound with the pin's identity (`compile_source(search_tables=...)`), so its bindings, ranges,
  AOT keys and world origins never coincide with the default's.
- **No mask by position.** The B2 belief mask indexes the encoder source's variants and is never read on the world axis.
  Each revealed opponent's support is rebuilt from the world source (`_world_axis`): every variant of the species, kept
  where it agrees with the public facts (revealed moves, ability, item, level), weighted by the law-3 posterior folded
  over the world source with the pin's own K1 prior. The owner's own team is matched against the world source too: an
  own set the pin's tables cannot express refuses the root (`OWN_STATIC_IV_FACTS_UNAVAILABLE_OR_AMBIGUOUS`).
- **Law 3 only.** Another pin needs `--set-posterior-law 3` and the `model`, `law3` or `law3-uncapped` world prior. Joint
  generation, oracle requests, public-level worlds, a supplied encoder law snapshot and the device public-world
  samplers (`plan_starts`, `sample_worlds`) are refused for it at configuration time or at the entry point.
- **Records.** Response and header records carry the pin's name and digest; the default records are unchanged. Prepare
  workers receive the pin explicitly; a default worker payload is exactly the historical one.

Not yet adapted under another pin: the damage-evidence likelihoods and the device posterior keep their default
behaviour, and the network's own calculator and belief inputs stay on `pinned` by design.

**Live proxy.** A pinned backend is served directly, not behind the live proxy. With `--probe-requests`, the proxy refuses any backend whose COMPLETE probe answer carries a `search_tables` marker, whatever its value: at start-up it exits, and on recovery or reload it quarantines the backend. Without `--probe-requests` the proxy is transparent and inspects no answer, so it cannot detect such a backend.

The `sets-24c80eef` team-context counts come from 16 seeds and 64,000,032 generated sets of the unmodified generator at that commit.
