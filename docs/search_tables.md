# Search-side set-table pins

A search-table pin (`src/pokezero/search_tables.py`) names one Showdown commit. The Gen 3 random-battle tables
(`data/random-battles/gen3/sets.json`) and generator (`teams.ts` and its built `teams.js`) move together at that
commit. The pin also names the rules version of this repository's Python port of the generator
(`randbat.GEN3_RULES`).

- `pinned` is the commit the model's encoder, training runs and evaluations use. It remains the default everywhere: a run
  may instead declare a registered pin as its set source, which its tables, vocabularies, evaluator and actor then
  follow (`docs/set_source.md`).
- `sets-24c80eef` is a later commit. The search server can draw its hidden worlds from it (law 3 only, below); the root
  encoder stays on `pinned`.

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

- **The pin is part of the bound source.** `gpu_engine/search_world_source.bind` is the only way to obtain a non-default
  world source. It loads the pin's tables through the verified loader above, checks the source's ordered variant census
  and species coverage against the pin's authenticated generator manifest, freezes the K1 prior and team model into a
  sealed pin, and compiles the source with it. The pin joins the binding, so bindings, ranges, compile keys and world
  origins never coincide with the default's. There is no registry. A source whose hash is a known non-default pin's but
  which carries no verified pin is refused wherever it is met.
- **Two sources.** The encoder-bound source is the server's home set source (below): `pinned` unless the served archive
  declares another. B2 admits the root against it, and the network's encoder inputs come from it.
- **One admission check** (`search_world_source.admit`), at the constructor, at `world_range` and at
  `materialize_protocol`. It requires a default-bound catalog and encoder source, `--set-posterior-law 3` and the
  `model`, `law3` or `law3-uncapped` world prior. It refuses joint plans or generation, a supplied law snapshot, oracle
  requests and public-level worlds. `protocol.sample` names no world prior and serves the default only. Device
  public-world samplers and detach paths refuse any pinned source. With no pin none of this runs.
- **World support.** The B2 belief mask indexes the encoder source's variants and is never read on the world axis. Each
  revealed opponent's candidate support is every variant of the species in the world source. Under law 3 the variant is
  drawn from the law posterior folded over the owning lines with the pin's own K1 prior. That fold applies the law's own
  rules for revealed facts, including its contradiction fallback; it is not a separate intersection with every listed
  fact.
- **Own team.** The owner's own team is matched against the world source. An own set the pin's tables cannot express
  refuses the root (`OWN_STATIC_IV_FACTS_UNAVAILABLE_OR_AMBIGUOUS`).
- **Law snapshots and memos.** A supplied law snapshot is admitted only if its prior and law digests are those of the
  world source and law, in both directions. Memoised root facts are keyed by source binding, world prior, catalog and
  snapshot.
- **Request contract.** A non-default server serves only requests that carry its exact pin identity (`search_tables`:
  name and sha256). A default server refuses a request naming another pin. Existing clients send no such field, so
  default serving is unchanged. Warm-in and worker requests of a non-default server carry its pin.
- **Compilation cache.** A non-default server uses a pin-specific subdirectory of `--compilation-cache`; the default
  directory is unchanged. A non-default server refuses to start when a persistent cache is configured only through the
  environment.
- **Records.** Response and header records carry the pin's name and digest; the default records are unchanged. Prepare
  workers receive the pin and its checkout explicitly; a default worker payload is exactly the historical one.

**The home set source** (`--set-source NAME --set-source-root ROOT`; `docs/set_source.md`). The set source the root
encoder is built on is the served V2 archive's own declaration, read before the constructor is built. An archive that
declares none is served exactly as above (home `pinned`: every refusal, constant, compiled program and record unchanged,
including `pinned` encoder + another pin's worlds). For a declared archive:

- `--set-source-root` is required (the pin's built checkout, a separate argument from `--showdown-root`, the mechanics
  checkout; neither is inferred from the other). `--set-source`, when given, must equal the declaration.
- Every encoder table comes from one `set_source.load` (never the shared cached loader), made by
  `search_world_source.bind_home(NAME, set_source_root=..., mechanics_root=..., metadata=...)`, which takes the name and
  roots, never tables: the source, the lineage's category vocabulary (the `--vocabulary` document must equal the
  document recomputed from the vocabulary just loaded, `set_source.load_with_vocabulary_document`), the K1 prior. Dex, engine
  metadata and mechanics stay the mechanics checkout's. The actor contract is `ActorContract.for_set_source(NAME)`, and
  the owning config's belief source is the verified source object (`local_showdown.DeclaredSourceConfig`).
- "Default" becomes "home": the home's bound source (`search_world_source.bind_home`) carries a sealed `HomePin`, an
  immutable named tuple that every reader (its own `identity()` included) re-validates in full before reading a field:
  exact class and length, exact field types, digest syntax, the descriptor against the lineage and search-table
  registries, and the K1 prior's and the frozen source's content recomputed against the lineage's digests; the
  known non-default hashes are every registered pin's but the home's (the default pin's included); the genuine encoder
  source is the home's (source hash and variant-row digest from the lineage record); with world = encoder = home the
  historical default path runs on the home's K1 prior, team model and generator weights (`search_tables.world_tables` of
  the home pin), never the module defaults.
- The worlds default to the home's own source. `--search-tables NAME` naming the home itself is refused; another pin
  follows the rules above with the home's encoder. Joint generation, oracle requests and public-level worlds are refused
  under a declared home.
- `check_v2_binding` compares the catalog with the archive's own vocabulary and refuses an archive whose set source is
  not the catalog's home, by name.
- READY and every response carry `set_source` (`{name, sha256}`: the pin and its lineage digest); every request must
  carry exactly it (`SET_SOURCE_REQUIRED` otherwise). A default server's request contract is unchanged (the key is
  unexpected there). `depthn_live_actor.Client(..., set_source=NAME)` sends it, and `websocket_owning.search_factory`
  takes it from the raw factory's contract. The compilation cache is a home-specific subdirectory.
- A declared mechanics revision (`pokezero.mechanics_revision`) is read from the same archive. Absent, everything above is
  unchanged byte for byte. Declared, the contract is `ActorContract.for_set_source(NAME, REVISION)`: `--showdown-root` must
  be checked out at that revision, and a mismatch is refused by name in both directions. The archive's loader is held to
  the revision, and `mechanics_revision` joins the `set_source` object that READY, requests, responses and the client's
  echo carry. It also joins the name of the compilation-cache subdirectory. The default set source on a declared
  revision is refused by name.
- `HomePin` compares and hashes only after both operands pass full validation. A plain tuple of its fields refuses
  rather than comparing equal, and every method calls the module's validation by name. No digest of a home record or
  source is memoised by object identity. Each is recomputed from the content at every use.

**What changes for the network.**
- **Invariant by design:** B2's encoding of the root, which the root encoder produces from the owning lines and own request.
- **Measured, not guaranteed by design:** in the December-generator qualification, the complete post-splice root-forward
  input and the pricer's root input were identical across the two pins on all 61 roots both pins completed. (Corrected
  2026-12-12: an earlier count of 56 came from positions whose own request was paired with a later prefix; the 61 are
  the same 300 positions packed correctly.)
- **World-dependent:** the simulated child observations below the root, which come from the sampled worlds (the point of
  the refresh).

Not yet adapted under another pin: the damage-evidence likelihoods and the device posterior keep their default
behaviour, and the network's own calculator and belief inputs stay on `pinned`.

**Client.** `depthn_live_actor.Client(..., search_tables=NAME)` sends the pin's compact `{name, sha256}` identity as
the request's `search_tables` field; with no name, or `pinned`, it sends no field and its requests are unchanged. A
non-default server requires exactly that identity and a default server refuses any non-default one
(`search_world_source.request_problem`). The client in turn treats a COMPLETE response that names another pin, or none
when it asked for one, as a `server_error` and plays its raw decision.

**Live proxy.** With `--probe-requests`, the proxy refuses any backend whose COMPLETE probe answer carries a `search_tables` marker, whatever its value: at start-up it exits, and on recovery or reload it quarantines the backend. Without `--probe-requests` the proxy is transparent and inspects no answer. The guarantee is the request contract: the wrong pin can never complete a request. A transparent pool mixing pins is an operator error; it fails loudly, with pin-mismatch refusals on the requests routed to the other pin.

**Threat model.** These checks protect against accidental misuse through the public constructors and entry points with honestly constructed objects. The verification mark of a sealed pin is not an init field, so a pin rebuilt with replaced fields (`dataclasses.replace`) is unverified. `pin_of` re-checks the pin's descriptor, prior digest and team-model identity against the registry, the source's binding against the digest the pin recorded, and that the source's original is the very object the pin verified. Admission checks the catalog's compiled source binding against the genuine default encoder source's. Deliberate in-process forgery is out of scope and not fixed:
- rewriting fields of verified objects beyond what these checks catch (for example `object.__setattr__` on a frozen record);
- relabelling hashes before compilation;
- private attribute writes;
- long-lived shared memos with recycled object ids;
- hand-edited law snapshot rows.

The `sets-24c80eef` team-context counts come from 16 seeds and 64,000,032 generated sets of the unmodified generator at that commit.

## Moving to a new upstream snapshot

A checklist for moving the search tables to a later Showdown commit. Times are estimates from the `sets-24c80eef`
refresh: about 1.5–2 days end to end when the generator's set enumeration did not change, 3–4 days when it did (the
Python port and its review dominate), and about 4 hours of compute either way.

1. **Choose the commit and diff it.** Diff `data/random-battles/gen3/{sets.json,teams.ts}` (and every generator file the
   Gen 3 generator inherits) against the current pin, and list every generator rule change. About half an hour.
2. **Build a clean checkout of that commit** (`npm ci && node build`) in a CPU job and record its file digests and its
   executed-build digest, `search_tables.executed_digest(ROOT)` (every JS/JSON file the Gen 3 generator loads). About
   half an hour.
   **Check the item set** of the checkout built in this step. Make sure it is a clean checkout with LF line endings
   (`git -c core.autocrlf=false`). Run `python scripts/gen3_generator_items_table.py ROOT`; it takes about 3 to 30
   minutes of CPU (an estimate). The tool enumerates modeled `randomSet` branches, samples 2,000 whole teams, and
   cross-checks the source statically. It refuses sampled items outside the enumeration or any difference between the
   static and enumerated item sets.

   Append its entry to `scripts/gen3_generator_items.json`. Then compare the entry's items with the pinned vocabulary's
   item rows (`item_set_change` in the same script). If they differ, that is a decision for the vocabulary owner (for
   example extension rows); never edit existing base rows to match. This is an offline check only: nothing at run time
   reads this table, and the pin's identity does not include it.
3. **Register the commit with the generator script.** Add the commit and its executed-build digest to `PINS` in
   `scripts/search_tables_generate.cjs` before generating anything: the script refuses unregistered commits.
4. **Port enumeration changes.** If `teams.ts` changed which sets can be generated, add a `randbat.GEN3_RULES` version
   for the commit (its own PR), as in [Rules versions](#rules-versions). From nothing to about two days.
5. **Generate the tables with that commit's own generator** (the commands under [Derived tables](#derived-tables)):
   the variant manifest for the rules version, then the exact weight table and the joint team model. About half an
   hour. The check here is one-way: the weight table is refused if a generated set is missing from the Python port's
   manifest, but extra manifest variants are accepted with zero weight. So a missed rule that *adds* sets is caught,
   while a missed rule that *removes* sets can pass silently. The other direction needs a per-version comparison, not
   yet automated here: map the real generator's exactly enumerated sets onto the port's variant list in both
   directions, and compare teams drawn by the search sampler with a bank of teams from the real generator.
6. **Team-context counts and the K1 prior digest.** Count the team contexts of the context-dependent species over a
   large sample of the unmodified generator, with the sampling loop of `scripts/gen3_generator_sample.cjs` bound to the
   new commit as in step 3 (the script itself loads only the pinned commit, so this is not yet a single command; the
   current pin used 16 seeds and about 64 million sets, about half an hour of CPU). Then compute the K1 prior from the
   new weight table and counts (the mixture `set_posterior_tables.k1_prior` builds) and record its digest as the pin's
   `k1_prior_sha256`; loading the pin refuses any other prior.
7. **Register the pin** in `search_tables.py` with its pack files and hashes (a PR with review), with unit tests on real
   checkouts of both the default and the new pin. Half a day to a day.
8. **Qualify on CPU** (a goal: the harness used for `sets-24c80eef` is not yet a runnable command in this repository).
   On positions from games generated at the new commit (unscored random play, one root per side per game), run the
   search server's own preparation, completion and build under both pins and report, with explicit denominators:
   served, refused by cause, no world by cause, error; the paired change per root; and that the root encoding, the
   post-splice root-forward input and the pricer's root input are identical across pins wherever both completed. About
   1–1.5 hours of compute.
9. **Compile and check on GPU** (a goal, as step 8). The compiled-program key includes the world binding, so a new pin
   compiles cold (about one GPU-hour, an estimate). Then run real model pricing on the step 8 positions under both
   pins. About 1.5 hours.

Serving a new pin also needs the client to send it (see **Client** above) and the server started with
`--search-tables NAME --search-tables-root ROOT`.
