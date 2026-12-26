# Declared set sources

A v5 run may declare its Gen 3 random-battle set source as a registered search-table pin (`docs/search_tables.md`),
for example `sets-24c80eef`. Every model-input table is then built from that one source. Dex data and battle
mechanics stay on the engine's own pinned build. A run that declares nothing reads the default source (`pinned`)
exactly as before.

Code: `src/pokezero/set_source.py`; the writer `scripts/set_source_tables.py`.

## What a declared pin builds

| Table | Built from |
|---|---|
| Randbat source (belief lanes, device belief and damage-evidence tables) | the pin's checkout, content-verified by `search_tables.load_source` (below), loaded fresh (never from the shared on-disk cache) |
| K1 prior | the pin's own generator weights and team-context counts (`search_tables.world_tables`) |
| K1 class tables (the v5 calculator's) | the pin's source, prior and weights, with the mechanics dex |
| Category vocabulary | the pin's `sets.json` for the species, moves and abilities; the mechanics dex for every dex fact (`randbat_vocab.gen3_randbat_category_strings` and `gen3_category_string_aliases` with `sets_root`); the champion's recipe (base rows, the v4 feature pack, 16 spare rows). Built fresh on every call, never through the cached default builder (`gen3_category_vocabulary`, unchanged), and returned only after its complete lookup has been rebuilt from its rows and aliases and found equal |
| Label vocabulary | the pin's source: every move of its variants (Hidden Power collapsed) plus Struggle, and its full variant axis |

## What "verified" means

Content verification, not commit verification. `search_tables.load_source` checks the pin's `sets.json`, `teams.ts`
and built `teams.js` byte for byte, the executed generator build (every file the Gen 3 generator loads), and the
resulting source hash. It compares the git commit only when the checkout has git metadata; a copied tree without it
passes on content alone.

`set_source.load` is the one verified entry point. `measure` builds without comparing (it is what authoring a lineage
reads); nothing else in the repository passes a set-list root to the vocabulary helpers (a test scans for it).

`load` returns a `SetSourceTables` carrier for its caller to use. No public function accepts one back. Whatever emits or
binds a registered identity takes a pin name and the checkout roots, calls `load` itself, and serialises what it has
just built: `vocabulary_document` and `lineage_files`. Each document's identities are recomputed from its content (the
K1 payload's digest from its canonical JSON, the vocabulary's from its rows), so an embedded digest is a claim checked
here, never the check.

## The lineage record

Each declarable pin has one frozen `SetSourceLineage` in `set_source.LINEAGES`, recorded before any checkpoint trains
on it. It is an immutable named tuple of strings and one int (no attribute can be assigned, re-initialising it changes
nothing), read through `set_source.lineage`, which refuses an entry that is not an intact record of its pin:
- exactly the class and its length;
- every field of its exact type;
- every digest lowercase hex of its exact length;
- the names non-empty;
- the size positive.

The record's own `identity()` and `sha256` run the same check first. It holds
the identity of everything above: the pin's digest, source hash, variant-row digest, payload digest, K1 prior and
class-table digests, the category vocabulary's tokens digest, binding and size, and the label vocabulary's digest.
`set_source.load` rebuilds every table and refuses, naming the pin and the table, unless the build returns exactly the
record's keys (less its name; the K1 class tables only when asked), each of the record's exact type and equal to it. A
lineage is frozen: a later change of the pin's files or of a builder is refused, never absorbed. Changing a lineage
means a new lineage name.

## Every variant has its own rows

Building a declared vocabulary also requires (`set_source.require_coverage`) that every species, move, ability and item
of every variant of the pin's source resolves to an ENUMERATED row (never padding or a spare row: `encode` gives a
nonzero spare-row id for an unknown string, which does not count) whose token is of the right family
(`species:`, `move:`, `belief:possible_move:`, `belief:possible_ability:`, `belief:possible_item:`), and that distinct
values of one family resolve to distinct rows. For `sets-24c80eef` all 1,586 variants pass. Under a declared pin an
unknown id can then arise only from a team member that matches no variant of the source, which the constructor's
membership check refuses.

`pinned` has no lineage and is never declared: an absent `set_source` means it.

| Pin | Lineage | Rows | Category vocabulary |
|---|---|---|---|
| `sets-24c80eef` | `randbat-24c80eef-1` | 1,586 rows over 220 species, at most 44 (Swalot) | 917 rows: the default's 916 with Psybeam and Hidden Power Water added as base rows and Tail Glow's rows gone |

## The declaration

`write_declaration` and `read_declaration` handle declaration METADATA only. They write and check the two keys, and
they do not authenticate the content of the document that carries them. The registered writers of a lineage's content
are `vocabulary_document` and `lineage_files`, which build that content themselves.

Every document that records it writes `set_source` (the pin name) and `set_source_sha256` (the lineage record's
digest) only when a pin is declared (`write_declaration`, `read_declaration`), so an undeclared run's documents,
hashes and compiled programs are those of today. Writing the default removes an existing declaration; a document
that already declares another pin, or carries a malformed declaration, is refused rather than overwritten. `require_equal` refuses a consumer built on another set source and
names both.

## Through the run (part 2)

A declared pin follows the run from its declaration to every place its checkpoint is played:

- **Plan.** `Plan.set_source`. The manifest writes `set_source` and `set_source_sha256` only when declared, and
  `v5_worker._declared_plan` refuses a stale digest. Both vocabularies must be the lineage's
  (`ChampionProfile.configurations`). The v5 trainer route refuses a declared plan: such a run trains on the V2 fused route.
- **Runtime document.** It gains one key, `set_source: {name, root}`, where `root` is the pin's built checkout.
  `showdown` stays the mechanics checkout. Its category vocabulary document is the lineage's (`vocabulary_document`).
  `prepare_device_runtime` rebuilds every table through `set_source.load`, requires the runtime's vocabulary to equal
  the rebuilt one, encodes with the pin's source and the mechanics dex, and refuses a constructor pool whose
  `set_generator` is not the pin's. The Python routes refuse a declared plan.
- **K1 prior and law.** `set_posterior_tables.k1_prior(source)`, called with every default, reads a declared source's own
  weights, context counts and prior hash: the source names its tables. The law hash binds the lineage's prior and source
  (`posterior_law_flag.run_declaration(version, set_source)`).
- **Calculator.** `v5_calc_model.build` refuses K1 class tables built on another source than the run's. For a declared
  run they must be the lineage's tables.
- **Contract.** `ActorContract.for_set_source(name, mechanics_revision=None)` is the champion contract with the
  lineage's source hash, vocabulary digest and size, plus `set_source` in its identity. Masks and model bindings are the
  champion's, and so is `showdown_revision` unless a mechanics revision is declared (below). `for_set_source(None)` is
  `champion()`.
- **Checkpoint and archive.** The trainer checkpoint and the actor archive record the declaration only when declared.
  Resume refuses any change.
- **Loading.** `gpu_engine.v5_model.load(..., expected_set_source=None)` refuses an archive whose set source is not the
  caller's and names both. Every loader not adapted to a declared set source therefore refuses a declared archive by
  name. The adapted loaders read the archive's set source first (`v5_live_protocol.archive_set_source`) and build that
  source's catalog and contract: `v5_evaluation._factory`, `v5_foulplay.load_and_run`, `v5_endpoint`, the fused run's
  actor loads and `websocket_ladder.load_raw_factory` (the websocket ladder client's raw factory, CPU only).
  `take_declaration` refuses a mismatch and never takes it.
- **Teams.** For a declared source, a constructor team member that matches no variant of the source is refused
  (`v5_device_rollout.constructor_truth`).
- **Python reader.** `local_showdown.DeclaredSourceConfig(set_source=name, set_source_tables=tables, ...)` builds a
  `LocalShowdownEnv` (and so a `live_protocol_actor.PythonBackend`) on a declared source. `tables` is exactly what
  `set_source.load(name, ...)` returned; `showdown_root` stays the mechanics checkout. Construction checks the carrier
  against the lineage record by name: exact types at every level of the source (a derived species universe or variant
  is refused even when its payload is identical), the carried lineage record and search-table pin, the source hash, the
  payload digest recomputed from the content, and the category vocabulary's three registered identities
  (`set_source.vocabulary_identities`, which also checks its live lookup). The config then holds its own copy of the
  vocabulary, and each env reads its own copy of the source, rebuilt from the checked content and bound to its belief
  engine. Every read re-checks them (`LocalShowdownEnv._check_declared_reader`, at observation and at the backend's
  ingest and encode), as well as own_moves' always-Pressure species against the declared source. Materialization and
  restore refuse a belief engine that does not read the env's own source before installing anything; snapshot
  restoration and cached tracker reuse likewise require every annotation tracker (`Tier2LiveTracker`,
  `InvestmentLiveTracker`) to be of its exact class and carry this env's own verified dex and (for Tier-2) its declared
  Choice Band whitelist, refusing by name before anything is installed. Cross-environment public materialization between
  two declared environments is unsupported (each owns its own source object) and is refused by name before anything is
  installed. `DeclaredSourceConfig` is for the process-free `PythonBackend` and refuses simulator-owning operations
  (validating or launching a Node BattleStream bridge, `reset`, and related bridge calls) by name.
  `PythonBackend` requires the exact declared carrier whenever either the contract or the config declares, and both
  must name the same set source. The config also carries its mechanics checkout exactly as
  `declared_binding.verify_mechanics_checkout` returned it (`mechanics_checkout=`): the env's root is that checkout's,
  never `POKEZERO_SHOWDOWN_ROOT`; observation, own PP and the trackers read the env's own copy of the verifier's dex
  (`checked_dex`), checked against the verifier's digest at each use, never the path-keyed dex cache; the Choice Band
  whitelist is cached by the source's payload digest and the dex's digest; and the checkout's revision must be the
  contract's Showdown revision. Limit: the reader defends untrusted data crossing its supported APIs (construction,
  snapshot, restore, materialization); deliberate replacement of executable behaviour inside the trusted process —
  instance-level method replacement (such as `object.__setattr__` of a method on a live vocabulary or dex) and
  substituting the internal belief-engine class — is outside what the reader defends. Every other config loads the
  cached default source of its checkout, exactly as before, and reaches none of these checks
  (`tests/test_set_source_python_reader.py`).

## A declared mechanics revision

The champion contract is the April model and keeps its own `showdown_revision`. A run whose engine follows another
Showdown revision declares it (`pokezero.mechanics_revision`), separately from its set source:

- **What is declarable.** Only a revision in `mechanics_revision.DECLARABLE`, exactly a 40-character lowercase hex
  `str`. The champion's own revision is never declared: absent means it. The registry is empty until the engine's
  mechanics-revision constant reaches main, so every declaration is refused until then.
- **Where it is recorded.** `Plan.mechanics_revision` (the manifest's `mechanics_revision` key), the runtime document's
  optional `mechanics_revision` key, the trainer checkpoint, the actor archive and the Foul Play recipe. Each records
  it only when declared, so undeclared documents are byte-identical.
- **Contract.** `for_set_source(name, revision)` sets `showdown_revision` and `mechanics_revision` to the revision. A
  declared contract re-validates both wherever it is read (`identity`, `namespace`, `==`, `hash`, `load_factory`).
- **Both directions refuse by name.** The worker requires the runtime's mechanics checkout to be at the contract's
  revision (`v5_worker._runtime_metadata`), and requires the plan's declaration to equal the runtime's. The evaluator
  and the websocket raw factory compare the archive's declaration with the runtime's and check the checkout. So does
  `v5_model.load(..., expected_mechanics_revision=)`, the choke point every loader passes through. Resume refuses a
  change. The v5 trainer route and the Python routes refuse a declared plan.

### Supported pairings
| Set source | Mechanics | Status |
|---|---|---|
| default (April) | champion's (April), neither declared | supported: the champion, byte-identical to before |
| declared (March or May through December 2026) | declared (`24c80eef`) | all nine monthly rule sets use December mechanics |
| default (April) | declared | refused by name (`mechanics_revision.require_supported`): the default set source is read from the mechanics checkout, so it cannot follow other mechanics |
| declared (`sets-24c80eef`) | champion's (April) | constructible: the pairing this stack was first built on. It cannot run through main's engine once the engine-side guard merges, because the engine's rules are December's. The two dexes agree on every move and species field the tables read (a measurement of both checkouts' dex data) |

The last pairing is for tests of the set-source mechanism in isolation. Nothing registered uses it, and it is not a run
configuration: a December run declares both the set source and the mechanics revision. A training launch that declares
a set source without a mechanics revision is refused by name at the fused trainer's admission
(`mechanics_revision.require_launch`, in `gpu_engine.v2_fused.prepare`, for both the config and the declaration launch).

The refusal fires in the plan, the runtime (before any source is loaded), the contract and the trainer.
`gpu_engine.v2_engine_eval_runner` has a declared mode, `evaluate_declared`, for one run's milestones: both sides of a
match carry the same declared world (the run's rule set, its set source and mechanics revision), and a mixed pair is
refused before any batch. Its bank is the registered bank's original bytes (their digest is the caller's registered
one), and the bank's existing header is checked against independent values: the builder against the plan, the executed
generator against the plan and the set source's pin, the source hash against the lineage, the compiled tree against
the rule set, the seed domain against the set source, and the cluster, address and seed ranges against the plan; every
start is checked in order. The original panels (`evaluate`) refuse a declared run or archive by name before anything is
loaded. Head-to-head between
contracts of different set sources or mechanics is unsupported.

`load_source` runs the declared runtime's Node binary to verify the pin's executed generator build. The runtime binds
that binary by path and digest, and the run manifest records it.

## Team banks

A bank drawn for a declared run carries `set_generator` and `set_generator_sha256`. The object is
`set_source.set_generator(name)`, derived from the registry alone: pin and lineage names, commit, format, the pin's
`sets.json`, `teams.ts` and built `teams.js` digests, its executed generator build (`search_tables.executed_digest`:
every file the Gen 3 generator loads, dependencies included), the seed domain and the payload digest. The digest is
the sha256 of the object's canonical JSON. `check_bank_generator` refuses a bank or pool header whose object or
digest differs. Execution facts (Node, the generator script, the seed range) stay outside the object.

A training pool for a month is drawn by `team_pool.generate_snapshot`. The month's checkout runs its own generator, and
the engine's mechanics checkout encodes the teams (`generate_snapshot_teams.cjs`), so the header has that month's
`set_generator` beside the commit and simulator build of the mechanics checkout. It refuses a name the mechanics checkout
does not have, the 14 excluded items, and any species, move, ability or item outside the ported list. Run it through
`tools/build_pool_segments.py` (below).

## Relation to the set-list version registry

A declared pin is the version registry's rule-port entry at the pin's commit (#2085), bound by the same payload digest
(`source_payload_sha256`, copied from #2085 until it merges). That registry's exact-enumeration list at the same
commit is a different lineage: no checkpoint crosses between them.

## Writing a lineage's files

```sh
PYTHONPATH=src:. python scripts/set_source_tables.py write sets-24c80eef \
  --set-source-root "$DEC_ROOT" --mechanics-root "$PIN_ROOT" --out-dir OUT
```

It writes `set_source.lineage_files`: `k1-tables.json` (the calculator's `--v5-calc-k1`) and
`category-vocabulary.json` (the runtime document of the lineage's vocabulary). Each is written after `load` has compared
every table with the record, and after its own identities have been recomputed from its content. `identities` prints the
values a new lineage records, from a clean, built checkout of the pin's commit.

## Registering a monthly snapshot

A format version selects sets only. The snapshot's checkout supplies `sets.json` and the team generator; dex data and
mechanics come from the engine's mechanics checkout, the same one for every month.

```sh
python tools/register_set_source_snapshot.py --showdown-root SNAPSHOT --mechanics-root PIN --month 2026-06 --out DIR
```

Both checkouts are clean and built (`npm ci && node build`), with LF line endings. The command changes no repository
file. It writes `DIR/data/` (the three derived tables), `DIR/registration.json` and `DIR/REPORT.md`, whose status is one of:

- **REFUSED** (exit code 2): the reason, and what was measured before it. No registry text is written.
- **READY FOR REVIEW**: the compatibility report and the exact text for each registry, in the order to paste it. The
  records passed the registries' own checks beside the records already there, in that process only.
- **ALREADY REGISTERED**: every table was rebuilt and equals the registered lineage.

It refuses, among others: a commit newer than the month; a commit or set list that is already registered; the default
source's commit, which is never declared; any name the shared vocabulary refuses (the 13 past-generation items and
Berry Juice included), each listed; and a mechanics checkout that is not the registered simulator build. A `teams.ts`
no registered pin has needs `--rules`, after its differences have been read. The port must then list no variant the
real generator never makes, unless the reviewer accepts the exact count.

To review a registration, run the command again on a second clean build and compare `registration.json`. A registered
month also needs its checkout in the nightly jobs the report names.

`set_source.check_registry()` checks the lineages as a set: no two may share a name, pin digest, source hash or source
payload.

## Monthly metas

`tools/gen3_monthly_metas.json` maps each month from 2025-10 to 2026-12 to its Showdown commit, its generator rules version
and its relative weight. All 15 months have [verified item and set profiles](search_tables.md#rules-versions).
October 2025 uses the upstream commit of October 1. Later months take the last version in force at month end
by `scripts/gen3_generator_items.json` date. November and December 2025 share `08bcb399` dated 2025-11-25
in that table (UTC committer date 2025-11-26).

April 2026 is the implicit default. A single-source run omits its declaration. Each mixture member requires a
declared lineage, so neither null nor `pinned` works in `trunk.formats`. Both commands below explicitly exclude April.
That leaves 14 months and 13 candidate formats. With unit monthly weights the shared November/December format gets
1,429 parts in 10,000. October 2025 and January and February 2026 get 715 each, and the remaining nine get 714 each.

1. **Check the manifest.** `check` reports eligibility before registration. Optional `probe` reads git objects from
   a Showdown clone, checks matching generator files for consistent profiles and identifies repeated generator/set
   pairs. It reports the manifest date separately from the UTC committer date.

   ```sh
   python tools/monthly_metas.py check
   python tools/monthly_metas.py probe --showdown-clone "$CLONE"
   ```

2. **Build the checkouts** on a CPU node with the pinned Node version.

   ```sh
   python tools/monthly_metas.py commits | while read -r pin commit; do
     git -C "$CLONE" -c core.autocrlf=false worktree add --detach "$CHECKOUTS/$pin" "$commit"
     (cd "$CHECKOUTS/$pin" && npm ci && node build) </dev/null || break
   done
   ```

3. **Register each missing commit once**, then merge the text of its `REPORT.md` (see above). Use November for
   the shared commit. March and May through December 2026 are registered. December (`sets-24c80eef`) supplies
   the mechanics checkout. Four distinct candidates remain across October 2025 through February 2026.

   ```sh
   python tools/monthly_metas.py register 2026-02 --checkouts "$CHECKOUTS" \
     --mechanics-root "$CHECKOUTS/sets-24c80eef" --out "$REPORTS/2026-02"
   ```

4. **Write the pool jobs** from a draft plan recipe (next section) whose `trunk.formats` is `[]`, then run every job. The
   segment size follows from the number of formats and the memory limit. `manifest` reads every file back.

   ```sh
   python tools/monthly_metas.py jobs draft.json --checkouts "$CHECKOUTS" --pools "$POOLS" --out "$JOBS" --exclude gen3rb-2026-04
   python tools/build_pool_segments.py "$JOBS/$PIN.json" shard "$INDEX"     # an array job; jobs prints the ranges
   python tools/build_pool_segments.py "$JOBS/$PIN.json" segment "$INDEX"
   python tools/build_pool_segments.py "$JOBS/$PIN.json" manifest
   ```

5. **Complete the recipe and build the plan.**

   ```sh
   python tools/monthly_metas.py recipe draft.json --checkouts "$CHECKOUTS" --pools "$POOLS" --out recipe.json --exclude gen3rb-2026-04
   python tools/build_multimeta_plan.py recipe.json --out "$PLAN"
   ```

Use the same draft, exclusions and flags for `jobs` and `recipe`. The default global layout covers the whole
run in each format. At 200M games that takes 5.2 billion teams across 13 formats.

Add `--packed` to both commands to set `trunk.pool_addressing` to `"packed"`. Each format gets exactly two
rows per game assigned to it, in stream order. That takes 400 million teams total for 200M games. Sizing
scans the declared streams once using the mixture seed and integer weights. Use the shard and segment
ranges printed for each pin. Packed jobs list the team counts in `segment_teams`, one per segment.
Each segment holds whole rounds and splits into nonempty shards that differ by at most one team.

For one format per rank, add `--format-block-games 5000` to both `jobs` and `recipe` and use a positive
`stream_start` divisible by 5,000. The block number is the absolute stream ID divided by 5,000, rounded down.
Unaligned shards can span multiple formats. This mode uses the original integer monthly weights, with no
rounding to 10,000. Smooth weighted round robin breaks ties in declaration order. The sampling seed still
controls each game's unknown/live draw. Changing the block size changes the declaration digest.

With nine equal formats, eight blocks use eight formats. For the unused format run only the job's
`manifest` step. It builds a 64-team preparation anchor with no playable segments. The packed recipe records
`format_team_counts` including zeros. A 60,000-game smoke plays twelve blocks and covers all nine formats.

For a four-rank throughput smoke across the nine registered formats, use a fresh run ID and output paths,
set `specialize` to null and replace the exclusion in both commands with these arguments.

```sh
--packed --smoke-games 40000 \
  --exclude gen3rb-2025-10 --exclude gen3rb-2025-11 --exclude gen3rb-2025-12 \
  --exclude gen3rb-2026-01 --exclude gen3rb-2026-02 --exclude gen3rb-2026-04
```

Two rounds of 5,000 games per rank require 80,000 teams
total. Smoke sizes are 40,000, 60,000, 80,000 or 100,000 games. The flag overrides the draft game count
and sets `trunk.smoke` to true. The declaration and launch record both mark the smoke, and the generated
fused launch requires `--smoke`. Production trunks support 100M, 120M, 135M, 150M or 200M games. `--max-iterations`
only limits execution and leaves the declared pool requirements unchanged.

## Cross-meta plans

`tools/build_multimeta_plan.py RECIPE.json --out DIR` builds the declarations of a WSD or power-decay trunk over several
registered formats and, once the newest format is registered, of the `--fork-mode specialize` run onto it. It writes the
shared vocabulary, a declaration and a runtime document per run, and `launch.json`. It launches nothing. Every digest
in the recipe is the reviewer's; a wrong one is refused when the file is read.

```json
{"schema": "pokezero.multimeta_plan_recipe.v1",
 "mechanics_revision": "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7",
 "control_inventory": {"path": "/...", "sha256": "..."},
 "runtime": {"source_commit": "...",
             "showdown": {"root": "/...", "commit": "24c80eef...", "compiled_tree_sha256": "...", "node": {"path": "/...", "sha256": "..."}},
             "versions": {"python": "...", "jax": "...", "numpy": "...", "torch": "...", "torch_cuda": "..."},
             "memory_policy": {"environment": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_PYTHON_CLIENT_MEM_FRACTION": null,
                                               "XLA_PYTHON_CLIENT_ALLOCATOR": null}, "torch_fraction": null},
             "precision_policy": {"training": "bfloat16", "inference": "bfloat16", "jax_x64": false, "jax_matmul": "highest",
                                  "torch_matmul": "high"}},
 "model": {"layers": 6, "expert_width": 2048},
 "options": {"self_moves": true, "train_both_seats": true, "historical_anchor_slots": 8, "learner_matmul_precision": "high"},
 "launch": {"recipe": "R2x1", "lr_scaling": "sqrt", "lr_warmup_updates": 8000},
 "trunk": {"run_id": "...", "games": 200000000, "out": "/...", "selection_seed": 1, "sampling_seed": 2,
           "unknown_per_10000": 1500, "live_per_10000": 1000,
           "addresses": {"stream_start": 10000001, "team_start": 20000000, "identity_seed_start": 10000000,
                         "constructor_seed_start": 10000, "sampling_seed_start": 10000, "gender_seed": 60,
                         "gender_domain": 7, "gender_root_start": 10000000},
           "formats": [{"format_id": "gen3-2026-06", "set_source": "sets-...", "root": "/...", "weight": 4000,
                        "constructor_pool": {"path": "/...", "sha256": "..."}, "gender_policy": {"path": "/...", "sha256": "..."}}]},
 "specialize": null}
```

For the 135M trunk, use `R2x1`, `sqrt`, 24000 warmup updates and `high` learner matmul precision.
Add these fields inside `trunk` and omit `lr_trunk` (the legacy default is `"wsd"`).

```json
{"games": 135000000, "block_games": 5000, "pool_addressing": "packed", "row_permutation_seed": 1582026,
 "checkpoint_retention": {"retain_every_rounds": 100, "pin_completed_rounds": [4500, 5400, 6000, 6750],
                          "retain_last_committed": 2},
 "continuous_schedule": {"shape": "power", "knee_game": 90000000, "end_game": 135000000,
                         "end_fraction": 0.5, "warmup_updates": 24000, "peak_lr": 0.000118}}
```

Use nine equal weights, a positive stream start divisible by 180000 and packed pools.
Each format needs 30M teams. With `--format-block-games`, `monthly_metas.py` fills in a missing
shuffle seed with 1582026. Explicit block and power recipes must include the seed. Production
power trunks require exactly 1582026 and an explicit retention policy, including in drafts.
Both roles use the trunk seed. Direct shuffled launches use the same row layout as
`gpu_engine.v2_distributed --ranks 1`.
Use identical launch arguments on resume and add `--require-resume`. A 60k smoke can use the same
power schedule with fresh addresses and pools. Its declared games cover only the start of the curve.

Production power runs must retain every 100th round and pin all milestones shown above within
the run. A more frequent interval must divide 100. Extra pins and a larger recent window are
allowed. Only power smokes and non-power 120M/135M recipes get a default policy with pins
limited to their horizon. The worker also keeps the initializer, at least the last two committed
rounds and all actor archives. For a previous cut, use the committed checkpoint digest and a
separate branch output. Same-output resume always follows the durable pointer.

The general recipe rules follow.

- **Formats.** At least two in the trunk. Each is a registered set source with a rule set on the recipe's mechanics
  revision, on that rule set's simulator build. Legacy trunk weights are integers that add up to 10,000.
- **Format ids.** `unknown_per_10000` and `live_per_10000` are both positive in the trunk. A later format has no row of
  its own, so its games are shown only as `live/latest` or `unknown`, and the trunk must have trained both.
- **Pools.** All plain pools of a run hold the same number of teams, reach the run's last team address (two teams per game) and
  carry their set source's `set_generator`. A run too long to hold its pools names segments instead (next section), for
  every format or for none. A pool's header states its `seed_start`, and its `seeds` rows are exactly the contiguous
  range from there; a pool without either is refused, because its teams could not be compared with another run's.
- **Specialize.** It has the trunk's run keys except `live_per_10000` and `formats`, plus `format` (one format, no
  weight), `parent` (`games`, a trunk gate, and `checkpoint_sha256`), `optimizer`, `lr_schedule` and `tail_end_lr`. A
  `carry` schedule is a linear tail of 6M to 10M games down to `tail_end_lr`; a `reset` schedule has its own warmup and
  constant rate, and a null `tail_end_lr`. It reuses no address of the trunk; ranges below the trunk's keep its pool small.
- **Parent gate.** The specialize launch carries `--fork-parent-games` and `--fork-parent-identity`, and `launch.json`
  records both under `parent`. The identity is the digest of the trunk's declaration without its `train` section, which a
  launch replaces. The worker refuses a checkpoint at another gate, another trunk, and any address in the trunk's whole
  declaration, including rounds it has not played yet.
- **Unknown digests.** Until the parent checkpoint exists its digest is null. The launch is then listed under
  `unresolved` with no arguments.

### Pools in segments

`gpu_engine/pool_segments.py` splits a format's teams into files, of which a
run holds one at a time. In the recipe, `pool_segments` replaces `constructor_pool` and `gender_policy`:

```json
{"format_id": "gen3-2026-06", "set_source": "sets-...", "root": "/...", "weight": 4000,
 "pool_segments": {"path": "/.../manifest.json", "sha256": "..."}}
```

`tools/build_pool_segments.py JOB.json` writes the files. The job for the trunk above:

```json
{"schema": "pokezero.pool_segments_job.v1", "set_source": "sets-...", "snapshot_root": "/...",
 "showdown": {"root": "/...", "commit": "24c80eef...", "compiled_tree_sha256": "...", "node": {"path": "/...", "sha256": "..."}},
 "row_start": 20000000, "seed_start": 0, "segments": 40, "segment_teams": 10000000, "shards_per_segment": 50, "out": "/..."}
```

Run `shard 0` to `shard 1999` in any order, `segment 0` to `segment 39` once their shards are finished, then `manifest`,
which prints the record for the recipe. A one-segment job also gives an ordinary pool and gender policy.

- **Rows.** Global jobs start at `team_start`. Packed jobs start at zero for each format. A batch's assigned rows
  must fit in one segment. The collector computes offsets before rank slicing, so a resumed rank sees the same teams.
- **Memory.** A loaded team takes 384 bytes. The largest segments of all formats together must fit in 8 GiB per rank: two
  formats at 10M teams need 7.2 GiB. Every rank loads its own copy.
- **No overlap.** Inside a manifest no seed, file or digest repeats. The plan builder also refuses a specialize run that
  draws a team seed of a set source it shares with the trunk.
- **Resume.** A batch's rows alone decide its segment, so there is no cursor to save. The plan's `pool_sha256` binds every
  manifest, and each file is hashed again when it is loaded (`MIXTURE_POOL_SEGMENT` in the progress log).
- **Tables.** They are built from the manifest's small anchor pool, which no game is played from, so they do not change
  between segments. Every segment must have the anchor's static metadata and only ported members.

The `--material` option stays refused for a mixture: it binds a single constructor pool.

## Evaluating a cross-meta checkpoint

```sh
python -m gpu_engine.mixture_evaluation REGISTRATION.json --sha256 DIGEST --out RECEIPT.json --batch-size 512
```

The other evaluators still refuse a mixture archive, because its declaration names no single world to play in. This one
takes that world from the registration: one registered `ruleset`, which decides the games, belief source, tables, bank
and simulator. The candidate, and the opponent unless it is `"max_damage"`, each state `declaration`, `runtime`,
`plan_arm`, `archive`, `checkpoint_sha256`, `conditioning_id` and `ancestors`. The module's docstring has the remaining
keys.

An archive names the run id, `pool_sha256` and team rows of the run that trained it, and is refused beside any other
declaration. It also lists the runs its weights descend from (`trained_from`).

- **Format id.** A run trained with format ids needs one it trained: the target's own, `live/latest` or `unknown`. After a
  specialize run onto the newest month only the last two exist. A run without format ids states null.
- **Same vocabulary.** Both policies must have the same shared vocabulary.
- **Bank.** The bank must be drawn by the target's generator. For segmented runs, a bank whose seeds the run trained on is
  refused. A plain pool's seeds are not read: the receipt then has `bank_checked_against_training_seeds: false`.
- **Ancestors.** A specialized checkpoint has also seen its trunk's teams. `ancestors` lists the `declaration`, `runtime`
  and `plan_arm` of every run in the archive's `trained_from`, in that order, and the bank is compared with each. With
  `[]` for such a checkpoint the evaluation still runs, but the receipt has `bank_checked_against_training_seeds: false`.
  `bank_unchecked_reasons` says what was not compared.

## Tests and CI

`tests/test_multimeta_segments_and_eval.py` (nightly learner-and-adapters-2) covers snapshot pools, segments, the
segmented 200M plan and the evaluation of its checkpoints, on synthetic months and pools of a few teams. Two tests use the
real December checkout and Node.

`tests/test_set_source_lineages_and_builder.py` (nightly learner-and-adapters-2) covers several registered months, the
registration command and the plan builder. Its months are synthetic records patched in for a test, and one test rebuilds
the registered December records from the real checkout.

`tests/test_monthly_metas.py` (the same lane) covers the monthly manifest and its tool, with the standard library only.

`tests/test_set_source.py` is in the nightly learner-and-adapters-2 lane. Its December tests (`DecemberLineageTests`) and
the default-pin tests need built checkouts (`POKEZERO_SHOWDOWN_ROOT`, `POKEZERO_SEARCH_TABLES_ROOT_24C80EEF`, the
variable `tests/test_search_tables_worlds.py` reads); until the nightly provisions the December checkout they skip
there and run in each pull request's evidence job.
