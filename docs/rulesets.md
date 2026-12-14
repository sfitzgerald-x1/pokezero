# Rule sets

A rule set is one name for the rules and the world a run plays in: the Gen 3 random-battle format, the set source, the
Showdown mechanics revision, the compiled simulator tree, and the team generator. It is a name on top of what
`docs/set_source.md` already declares, not a parallel mechanism.

Code: `src/pokezero/rulesets.py` (the rule sets) and `src/pokezero/ruleset_opponents.py` (opponent facts). Tests:
`tests/test_rulesets.py`.

## The record

Each rule set is one `RuleSet`, an immutable named tuple of primitives. Its fields are of two kinds:

| Field | Kind | Meaning |
|---|---|---|
| `name` | the record's name | lowercase letters, digits, `.` and `-` |
| `set_source` | identity the run declares | a registered set-source pin (`set_source.LINEAGES`), or `None` for the default source |
| `mechanics_revision` | identity the run declares | the Showdown revision the rule set follows (40 lowercase hex), or `None` for the champion's |
| `format` | evaluation-side fact | `gen3randombattle` |
| `simulator_compiled_tree_sha256` | evaluation-side fact | the compiled simulator tree of a checkout at that revision |
| `team_builder` | evaluation-side fact | the repository path of the team generator |

The run declares only the pair. The record adds the evaluation-side facts that sit nowhere else. It holds no model
identity: vocabularies, labels, the set-posterior law and the calculator stay in the set-source lineage and the run's
plan, and a route reaches them through `declared_binding.effective_binding` and `ActorContract.for_set_source`.
Opponent facts (below) are never part of a rule set's identity.

`RuleSet.identity()` is the record's canonical value: every field, read from the record's own slots, plus
`schema: pokezero.ruleset.v1`. `sha256` is the digest of its canonical JSON. Every method first checks the record (exact
class and length, exact field types, every value well formed) and the record class's own layout, so a field shadowed or
added on the class is refused rather than read.

## One pair, one name; a name is never reinterpreted

- Each name has exactly one record, and each (`set_source`, `mechanics_revision`) pair has exactly one name. A new
  rule-set name therefore needs a DISTINCT pair. A pair cannot be renamed or given a second record.
- Each record's canonical bytes are pinned in the module by their sha256. A record whose bytes differ from its pin is
  refused, so a name can never come to mean other values.
- Lookups select only from the module's literal records, checked against those pins on every call, and return a fresh
  record built from the checked values. `rulesets.RULESETS` is a read-only view of the same records for reading and
  documentation. No lookup reads it, so replacing or altering it changes nothing a lookup returns.

## Attaching a rule set to a run

A run is attached to a rule set by the pair its declaration already carries: `set_source` and `mechanics_revision`.
There is no rule-set key in any declaration, plan, checkpoint or archive, and no change to resume.

- `rulesets.of(set_source, mechanics_revision)` returns the rule set of a declared pair. Each half must be exactly a
  `str` or `None`, checked before any other module sees it. A registered pair returns its record. Any other pair is
  checked by its own modules (a registered pin; a declarable revision; a supported pairing) and then refused, naming the
  pair.
- `rulesets.of(None, None)` returns the April rule set `gen3rb-2026-04`: an undeclared run, checkpoint or archive plays
  in the champion's world.
- `rulesets.get(name)` returns a rule set by name.

An evaluator reads the pair from the archive (`v5_live_protocol.archive_set_source` and `archive_mechanics_revision`),
asks `of` for its rule set, and builds the world through `effective_binding` and `for_set_source` as before.

**Freezing.** A consumer that freezes a run against a rule set compares the COMPLETE canonical record (`identity()` or
`sha256`) with an independently pinned value, not only the declaration pair. The run's declared pair must equal the
record's.

Only new evaluation code reads this module. No existing route (training, the engine, the ladder, the undeclared
evaluators) imports it, so every undeclared route behaves exactly as before. A test scans the tree for importers and
keeps an explicit list of allowed readers.

## A revision that is not declarable yet

A record names the mechanics revision its rule set follows, even before the engine supports it. The revision becomes
declarable when the engine registers it in `mechanics_revision.DECLARABLE`. Until then the record stays registered,
and `get` and `of` refuse it, naming the rule set ("rule set '…' is registered but not usable on this tree"). Tests
use it under a stand-in registration (`mechanics_revision.DECLARABLE` patched), the same way the declared-binding tests
do. Once the revision is registered, the record is usable with no change to this module.

The December rule set `gen3rb-2026-12` (`sets-24c80eef` on `24c80eef…`) is in this state.

## Opponent facts

`ruleset_opponents` is a second, separate registry. Each record is keyed by (rule-set name, opponent, revision). For
Foul Play it binds the set-prediction file the opponent reads, by sha256 and size.

- `opponent_world(ruleset, opponent, revision)` follows the rule set (it refuses whatever `rulesets.get` refuses). It
  refuses a key with no record. There is no "latest" default: a consumer names the revision it uses.
- Corrected opponent facts are a NEW revision under the same rule set. The rule set's pair and name are unchanged.
- Records are pinned by their canonical bytes like rule sets (`schema: pokezero.ruleset_opponent.v2`).
  `ruleset_opponents.OPPONENT_WORLDS` is a read-only view that no lookup reads.
- A rule set may have no opponent record (April has none). `rulesets` never reads this module, and training, the
  engine and the ladder never import it.

## Adding a rule set

For a hypothetical next rule set, on a pair no record has yet:

1. Register its set-list pin and lineage (`search_tables`, `set_source.LINEAGES`), as in `docs/set_source.md`.
2. Register its mechanics revision in `mechanics_revision.DECLARABLE` once the engine follows it.
3. Add one record under a new name, with its compiled simulator tree, measured from a verified checkout at that
   revision by the pinned procedure, and pin its canonical bytes' sha256 beside it. Add opponent records (revision 1)
   if an opponent needs them.
4. Pin the same canonical bytes independently in `tests/test_rulesets.py`.

A run that declares the new pair is then attached to the new rule set by its existing declaration. No evaluator code
changes. Older runs keep their own rule set.

## Tests and CI

`tests/test_rulesets.py` is in the nightly learner-and-adapters lane (`docs/ci.md`: new tests go to nightly).
