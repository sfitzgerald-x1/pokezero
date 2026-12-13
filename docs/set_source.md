# Declared set sources

A v5 run may declare its Gen 3 random-battle set source as a registered search-table pin (`docs/search_tables.md`),
for example `sets-24c80eef`. Every model-input table is then built from that one source. Dex data and battle
mechanics stay on the engine's own pinned build. A run that declares nothing reads the default source (`pinned`)
exactly as before.

Code: `src/pokezero/set_source.py`; the writer `scripts/set_source_tables.py`.

## What a declared pin builds

| Table | Built from |
|---|---|
| Randbat source (belief lanes, device belief and damage-evidence tables) | the pin's checkout, verified four ways by `search_tables.load_source`, loaded fresh (never from the shared on-disk cache) |
| K1 prior | the pin's own generator weights and team-context counts (`search_tables.world_tables`) |
| K1 class tables (the v5 calculator's) | the pin's source, prior and weights, with the mechanics dex |
| Category vocabulary | the pin's `sets.json` for the species, moves and abilities; the mechanics dex for every dex fact (`randbat_vocab.gen3_category_vocabulary(..., sets_root=...)`); the champion's recipe (base rows, the v4 feature pack, 16 spare rows) |
| Label vocabulary | the pin's source: every move of its variants (Hidden Power collapsed) plus Struggle, and its full variant axis |

## The lineage record

Each declarable pin has one frozen `SetSourceLineage` in `set_source.LINEAGES`, recorded before any checkpoint trains
on it. It holds the identity of everything above: the pin's digest, source hash, variant-row digest, payload digest,
K1 prior and class-table digests, the category vocabulary's tokens digest, binding and size, and the label vocabulary's
digest. `set_source.load` rebuilds every table and refuses, naming the pin and the table, unless each equals the
record. A lineage is frozen: a later change of the pin's files or of a builder is refused, never absorbed. Changing a
lineage means a new lineage name.

`pinned` has no lineage and is never declared: an absent `set_source` means it.

| Pin | Lineage | Rows | Category vocabulary |
|---|---|---|---|
| `sets-24c80eef` | `randbat-24c80eef-1` | 1,586 rows over 220 species, at most 44 (Swalot) | 917 rows: the default's 916 with Psybeam and Hidden Power Water added as base rows and Tail Glow's rows gone |

## The declaration

Every document that records it writes `set_source` (the pin name) and `set_source_sha256` (the lineage record's
digest) only when a pin is declared (`write_declaration`, `read_declaration`), so an undeclared run's documents,
hashes and compiled programs are those of today. `require_equal` refuses a consumer built on another set source and
names both.

## Team banks

A bank drawn for a declared run carries `set_generator` and `set_generator_sha256`. The object is
`set_source.set_generator(name)`, derived from the registry alone: pin and lineage names, commit, format, the pin's
`sets.json`, `teams.ts` and built `teams.js` digests, its executed generator build (`search_tables.executed_digest`:
every file the Gen 3 generator loads, dependencies included), the seed domain and the payload digest. The digest is
the sha256 of the object's canonical JSON. `check_bank_generator` refuses a bank or pool header whose object or
digest differs. Execution facts (Node, the generator script, the seed range) stay outside the object.

## Relation to the set-list version registry

A declared pin is the version registry's rule-port entry at the pin's commit (#2085), bound by the same payload digest
(`source_payload_sha256`, copied from #2085 until it merges). That registry's exact-enumeration list at the same
commit is a different lineage: no checkpoint crosses between them.

## Writing a lineage's files

```sh
PYTHONPATH=src:. python scripts/set_source_tables.py write sets-24c80eef \
  --set-source-root "$DEC_ROOT" --mechanics-root "$PIN_ROOT" --out-dir OUT
```

It writes `k1-tables.json` (the calculator's `--v5-calc-k1`) and `category-vocabulary.json` (the runtime document
of the lineage's vocabulary), each after `load` has compared every table with the record. `identities` prints the
values a new lineage records, from a clean, built checkout of the pin's commit.
