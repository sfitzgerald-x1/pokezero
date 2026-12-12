# Search-side set-table pins

A search-table pin (`src/pokezero/search_tables.py`) names one Showdown commit. The Gen 3 random-battle tables
(`data/random-battles/gen3/sets.json`) and generator (`teams.ts` and its built `teams.js`) move together at that
commit. The pin also names the rules version of this repository's Python port of the generator
(`randbat.GEN3_RULES`).

- `pinned` is the commit that every model input, training run and evaluation uses. It remains the default
  everywhere.
- `sets-24c80eef` is a later commit. It may be selected only explicitly, and only for search-side consumers.
- The search server can select a non-default pin explicitly (`--search-tables NAME --search-tables-root PATH`); the default is unchanged.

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

`search_tables.world_tables(name, root)` loads everything a world would be drawn from under one pin, after `load_source` has verified the checkout:

- the randbat source;
- the exact K1 prior over that source's variants, built from the pin's own generator weights and team-context counts (which must cover exactly its context-dependent species) and checked against the pin's recorded hash;
- the pin's joint team model.

For `pinned`, these are exactly the default objects: the same files, `K1_PRIOR_SHA256`, and the default team-model path.

**Only the default pin is served.** A server started with `--search-tables` naming another pin refuses to start, as does one given `--search-tables-root` without one. The reason: the encoder must keep the pinned source while the worlds use another, and that separation is not yet carried through prepare and sampling.

The identity pieces are already in place and checked:

- **Binding:** a non-default identity joins the bound source's binding, and only when it is the registered pin's own identity bound to that pin's source.
- **Registration:** world tables are registered only for their own pin's source, K1 prior and team model, never for the default source. Re-registering an equivalent set is a no-op.
- **Law snapshots:** a supplied encoder law snapshot is refused for registered worlds.
- **Joint generation** is refused with registered tables.
- **Receipts:** world-origin receipts and response identities name the pin, and the live proxy compares it across backends. Default receipts and identities are unchanged.

The `sets-24c80eef` team-context counts come from 16 seeds and 64,000,032 generated sets of the unmodified generator at that commit.
