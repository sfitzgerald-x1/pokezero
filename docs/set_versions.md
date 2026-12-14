# Set-list versions

`src/pokezero/set_versions.py` is a registry of Gen 3 random-battle generator versions and the loader of each version's
set list and prior. It is stage 1 groundwork for encoding teams of more than one generator version. Nothing existing
imports it: the default encoder, belief, calculator, search and training paths do not read it.

`set_versions` owns canonical set-list identity, ordering, weights and prior (1,178 sets at December); `set_source` owns
the training lineage and its vocabulary, label and calculator bindings (1,586 variant rows). A shared upstream commit
does not make them interchangeable: any later integration binds both payload identities explicitly, never by commit
alone.

A set-list version selects and certifies a set list and its prior only. It does **not** select or certify battle
mechanics: the simulator that plays a battle is pinned separately, and nothing here reads or changes that pin.

## The registry

A version is one upstream Showdown commit, and a registry holds each commit at most once: a second entry for a
registered commit (another build of it, or any other entry) is refused. Entries and registries are immutable values: an
entry is a `SetVersion` named tuple of primitives built by `set_version`, which validates it, and a registry is a tuple
of entries built by `set_version_registry`. `registry_version` validates the registry and every entry again on each
read, in this order: the exact type (a subclass is refused), the exact length before any field is read (an over-long or
shortened instance is refused), the exact primitive type of every field (`index` an `int`, not a `bool`; every other
field a `str`, not a str-like), then the values. A listed set and a built set list are checked the same way
(`check_listed_set`, `check_set_list`). Every public method and property of the three record types (`identity`,
`sha256`, `key`, `census`) validates its own record first. A set list's contents are checked too: every table a
non-empty read-only mapping keyed by exact `str` species; each species' rows a non-empty tuple of checked listed sets
under their own key; the weights and the prior keyed exactly like the sets, with one column and one probability per
listed set; a port list's rows exactly its source's variants; and the computed row census, the team-context counts and
the prior held to the entry's hashes. Each entry records:

- the commit and its executed generator build (`search_tables.executed_digest`);
- the upstream `sets.json` hash;
- the set list's identity: the randbat source hash for a port-built version, the enumeration file's sha256 otherwise;
- everything the set list is read from (`payload_sha256`): for a port-built version, every species universe (species,
  level and each variant's fields, in source order) and the resolved dex metadata for moves and species
  (`source_payload_sha256`); for an enumeration, the enumeration file;
- the row census binding (`source_rows_sha256`);
- the per-context weight table, the team-context counts and the prior (`set_posterior_law.prior_sha256`).

Entries are numbered from 1. Index 0 means "no list": `registry_version(registry, 0)` and `build_set_list(registry, 0)` return
`None`. `DEFAULT_REGISTRY` holds one entry, the April default pin (`f76228a1`), whose hashes are written out in the module
and checked against today's constants and a fresh build in `tests/test_set_versions.py`. The December head (`24c80eef`)
is a tested example built from its recorded enumeration; it is not a member of the default registry.

## What each recorded digest is checked against

Every digest an entry carries is a claim. A set list stores derived content (its weight table, prior and rows) that a
caller could replace while keeping every digest field, so each stored part is bound to a commitment of its own and
recomputed on every read:

| Field | Checked on every read of a set list | Checked when the set list is built |
|---|---|---|
| `table_sha256` (a literal of each entry) | recomputed from the stored weight table: every species, ordered variant ids, denominator and context row | port: the generator table; enumeration: the file's table |
| `rows_sha256` | recomputed from the listed sets (enumeration) or the source (port) | the same |
| `contexts_sha256` | recomputed from the stored team-context counts | recomputed from the counts given |
| `prior_sha256` | recomputed from the stored prior | `k1_prior` reproduces it |
| `payload_sha256` | port: recomputed from the stored source; enumeration: equals `source_hash` | port: recomputed from the fresh load; enumeration: the file's own hash |
| `source_hash` | port: inside the payload; enumeration: the stored file's recomputed self-hash | port: the fresh source's; enumeration: the file's self-hash |
| `weights_sha256` | port: the default entry, constructed anew; enumeration: equals `source_hash` | port: the weight table's provenance; enumeration: the file's hash |
| `sets_sha256`, `executed_sha256`, `showdown_commit` | port: the default entry, constructed anew; enumeration: the stored file's recorded build | port: the checkout's files, commit and executed build; enumeration: the file's recorded build |

The variant ids of the stored weight table are also held to the listed sets (enumeration) or the source's variants
(port), in order, and no weight may be negative. A port list's entry must equal the default entry constructed anew, so
no caller-supplied entry stands in for it. An enumeration list carries its enumeration file, which is validated again
on every read and must be the entry's file and build. The December entry (a tested example, not a registry member)
reaches its fixture only through literal digests: the file's own hash (`source_hash`) and the table commitment
(`table_sha256`); a test checks that admission from the file gives the same commitment as the literal.

Every digest field is also syntax-checked on each read: 64 lowercase hex characters (the commit 40, a port source hash
16).

## Two ways to build a set list

- **Rule port** (the default version only). `build_set_list(DEFAULT_REGISTRY, 1, showdown_root=ROOT)` checks the
  checkout's files, commit and executed build as `search_tables.load_source` does, then loads the source **fresh from the
  checkout**. It never reads or writes the on-disk source cache, which accepts a cached object on its embedded hash
  alone. It then checks the source hash and the whole source payload (`payload_sha256`), builds the default weight table,
  context counts and `set_posterior_tables.k1_prior`, and checks every recorded hash. The listed sets are the port's rows
  in source order, including rows the generator never produces.
- **Exact enumeration** (any other version). `build_set_list(registry, i, enumeration=FILE, contexts=COUNTS)` reads a file
  recorded from that commit's own generator. The set list is every set the generator produces in any of the 16 team
  contexts, in set-key order; the prior is `k1_prior` over the file's exact per-context weights and that version's own
  team-context counts. No rule port is involved. `enumeration_version` authors a registry entry from the two files.

Record an enumeration from a clean, built checkout (`npm ci && node build`) of the commit:

```sh
node scripts/set_versions_enumerate.cjs "$ROOT" enumeration-<commit>.json
```

The recorder reuses the exact enumerator of `scripts/gen3_generator_weights.cjs` unchanged and records the checkout's
commit, executed build, `sets.json` hash and both scripts' hashes. The loader refuses a file whose self-hash, shape,
commit syntax, set order, duplicate sets, weight rows (sums, duplicates), context rows or build binding is wrong, a listed
set that no context generates, context counts of another build or not covering exactly the context-dependent species,
and a set whose prior weight is zero. A built set list keeps a deep read-only copy of the team-context counts it was
given.

## Authoring a new entry

`enumeration_version` writes an entry's hashes from a file and its counts. It refuses what the files themselves show to
be wrong (everything `validate_enumeration` checks, counts of another build, counts that do not cover exactly the
context-dependent species). It cannot tell a complete file from an incomplete one that is still well formed: a file with
a species removed, with the species in another order, or with a set removed and its denominator repaired (and the
self-hash recomputed) authors an entry, and that entry builds. Once an entry is pinned, `build_set_list` refuses each of
those edits, because the file no longer has the entry's hash.

So the loader does not prove completeness for a newly authored file. Authoring a new entry needs one of:

- an independent census of the same generator build (per-species set counts and build digests from a separate tool), or
- a re-execution of the recorder on a fresh clean build of the commit that reproduces the file byte for byte.

The December entry was checked both ways before it was recorded in the tests.

`tests/fixtures/set_versions/enumeration-24c80eef.json` is the December head (`24c80eef`) recorded this way. It is
checked against an earlier census of the real generator (per-species set counts, build digests) and against the
`sets-24c80eef` search-table pin's committed weight table and prior hash.

## Not here

Lane placement across versions (a shared lane map), a version field on team rows, per-version device tables and
per-version identity checks are later steps.
