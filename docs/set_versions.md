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

## Two paths: registered and authoring

The module has two paths that never mix. The committed registry (`DEFAULT_REGISTRY`) holds **the April version only**;
the December head (`24c80eef`) stays a **candidate** on the authoring path.

| Path | Functions | Takes | Returns |
|---|---|---|---|
| Registered | `registered_version`, `registry_identity`, `registry_sha256`, `build_set_list` | a version name or index only; `build_set_list` also a checkout | `SetVersion`, `SetList` |
| Authoring | `candidate_version`, `candidate_registry`, `author_enumeration_version`, `author_set_list` | fields, an enumeration file and its team-context counts | `CandidateVersion`, `CandidateSetList` |
| Structural (not an authority) | `check_listed_set` | a listed set | the listed set |

**Registered path: names in, records out.** No registered function takes a caller-supplied entry or set list as
authority. `build_set_list(name_or_index, *, showdown_root=None)` is the boundary: it looks the entry up in the
committed registry, then loads, derives and checks the set list itself. Its root is caller-supplied, so it is held to
the entry's pinned files and commit on every build: the checkout's table and generator files byte for byte, its git
commit when Git metadata is present, and its executed generator build. Without Git metadata (no `.git`), the content
verification alone is accepted, by design. A root with an altered file, or whose Git metadata names another commit,
refuses. A root of `None` refuses: there is no default checkout. Every method of a `SetVersion` or `SetList` a caller holds (`identity`, `sha256`,
`census`, equality and hash) first establishes that the value is the registered one: the whole entry must equal the
committed registry's entry of its name, and a set list's stored table must match that entry's `table_sha256` literal.
A well-formed, self-consistent value that is not registered refuses.

**Authoring path.** Computing an entry for a set list not yet registered is a separate, explicitly named path. Its
outputs are `CandidateVersion` and `CandidateSetList`: distinct types that share no base with `SetVersion` or `SetList`,
which every registered function refuses at its exact-type check. Their digest and census have distinct names
(`candidate_identity`, `candidate_sha256`, `candidate_census`, each marked `candidate`), so a candidate's digest cannot be
mistaken for a registered version's. No function converts a candidate into a registered value: a candidate becomes
registered only as a reviewed literal committed to the registry in the module's source.

**A listed set is not an authority.** A single row cannot be shown to be registered on its own. Its key identifies its
content, and its methods check only its stored form (canonical ids, one to four sorted distinct moves, the ability and
item rules). Whether a row belongs to a version is established only by the set list that holds it, which is checked.

## The registry

A version is one upstream Showdown commit, and a registry holds each commit at most once: a second entry for a
registered commit (another build of it, or any other entry) is refused. Entries and registries are immutable values: an
entry is a named tuple of primitives, and a registry is a tuple of entries. The committed registry is validated again on
every read, and a candidate registry when it is built, in this order: the exact type (a subclass, or the other path's
type, is refused), the exact length before any field is read (an over-long or shortened instance is refused), the exact
primitive type of every field (`index` an `int`, not a `bool`; every other field a `str`, not a str-like), then the
values. A listed set and a built set list are checked the same way. Every public method and property of the five record
types validates its own record first. A set list's contents are checked too: for a port list, its entry and its source
(the source's shape by exact type, then its whole payload, then its rows) before any species or variant of the source is
read; every table a non-empty read-only mapping keyed by exact `str` species; each species' rows a non-empty tuple of
checked listed sets under their own key; the weights and the prior keyed exactly like the sets, with one column and one
probability per listed set; and the computed row census, the team-context counts and the prior held to the entry's
hashes. Each entry records:

- the commit and its executed generator build (`search_tables.executed_digest`);
- the upstream `sets.json` hash;
- the set list's identity: the randbat source hash for a port-built version, the enumeration file's sha256 otherwise;
- everything the set list is read from (`payload_sha256`): for a port-built version, every species universe (species,
  level and each variant's fields, in source order) and the resolved dex metadata for moves and species
  (`source_payload_sha256`); for an enumeration, the enumeration file;
- the row census binding (`source_rows_sha256`);
- the per-context weight table, the team-context counts and the prior (`set_posterior_law.prior_sha256`).

Entries are numbered from 1. Index 0 means "no list": `registered_version(0)` and `build_set_list(0)` return `None`.
`DEFAULT_REGISTRY` holds one entry, the April default pin (`f76228a1`), whose hashes are written out in the module and
checked against today's constants and a fresh build in `tests/test_set_versions.py`. The December head (`24c80eef`) is
a candidate built from its recorded enumeration; it is not a member of the registry.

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
| `sets_sha256`, `executed_sha256`, `showdown_commit` | port: the default entry, constructed anew; enumeration: the stored file's recorded build | port: the checkout's files, commit (when Git metadata is present) and executed build; enumeration: the file's recorded build |

The variant ids of the stored weight table are also held to the listed sets (enumeration) or the source's variants
(port), in order, and no weight may be negative. A port list's entry must equal the default entry constructed anew, so
no caller-supplied entry stands in for it. An enumeration list carries its enumeration file, which is validated again
on every read and must be the entry's file and build. The December candidate (not a registry member) reaches its
fixture only through literal digests: the file's own hash (`source_hash`) and the table commitment
(`table_sha256`); a test checks that admission from the file gives the same commitment as the literal.

Every digest field is also syntax-checked on each read: 64 lowercase hex characters (the commit 40, a port source hash
16).

## Two ways to build a set list

- **Rule port** (registered; the default version only). `build_set_list('f76228a1', showdown_root=ROOT)` checks the
  checkout's files, commit (when Git metadata is present) and executed build as `search_tables.load_source` does, then loads the source **fresh from the
  checkout**. It never reads or writes the on-disk source cache, which accepts a cached object on its embedded hash
  alone. It then checks the source hash and the whole source payload (`payload_sha256`), builds the default weight table,
  context counts and `set_posterior_tables.k1_prior`, and checks every recorded hash. The listed sets are the port's rows
  in source order, including rows the generator never produces.
- **Exact enumeration** (authoring; any other version). `author_set_list(candidate, enumeration=FILE, contexts=COUNTS)`
  reads a file recorded from that commit's own generator. The set list is every set the generator produces in any of the
  16 team contexts, in set-key order; the prior is `k1_prior` over the file's exact per-context weights and that
  version's own team-context counts. No rule port is involved. `author_enumeration_version` computes a candidate entry
  from the two files.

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

`author_enumeration_version` writes a candidate entry's hashes from a file and its counts. It refuses what the files themselves show to
be wrong (everything `validate_enumeration` checks, counts of another build, counts that do not cover exactly the
context-dependent species). It cannot tell a complete file from an incomplete one that is still well formed: a file with
a species removed, with the species in another order, or with a set removed and its denominator repaired (and the
self-hash recomputed) authors a candidate, and its set list builds. Once a candidate is recorded, `author_set_list` refuses
each of those edits for it, because the file no longer has the recorded hash.

So authoring does not prove completeness for a newly authored file. Authoring a new entry needs one of:

- an independent census of the same generator build (per-species set counts and build digests from a separate tool), or
- a re-execution of the recorder on a fresh clean build of the commit that reproduces the file byte for byte.

The December candidate was checked both ways before it was recorded in the tests.

`tests/fixtures/set_versions/enumeration-24c80eef.json` is the December head (`24c80eef`) recorded this way. It is
checked against an earlier census of the real generator (per-species set counts, build digests) and against the
`sets-24c80eef` search-table pin's committed weight table and prior hash.

## Not here

Lane placement across versions (a shared lane map), a version field on team rows, per-version device tables and
per-version identity checks are later steps.
