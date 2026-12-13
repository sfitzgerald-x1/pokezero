# The table identity gate

A change that rebuilds the tables the encoder, the belief and the calculator read (a new layout, a version axis, a lane
map) must leave every model input of an existing game exactly as it was. The gate checks this byte for byte on recorded
decision states of the pinned format: categorical ids, numeric features, the other encoder outputs, the v5 calculator
features, and the v5 actor's policy logits, value and value logits.

A zero-difference report is evidence about the measured states and the branches they activate, and nothing more. A
table entry no measured state reads (for example a species absent from the games) can change without a single
differing byte; see [What the fixture covers](#what-the-fixture-covers).

Code: `gpu_engine/table_gate.py` (recording, encoding, comparison profiles), `gpu_engine/table_gate_world.py` (the
games, the production bundle and a command line), `gpu_engine/table_gate_tables.py` and its leaf manifest
`gpu_engine/table_gate_manifest.json` (leg 1), `gpu_engine/table_gate_rule.py` (the gate command, its admission
checks, the report check and the advisory closure). The gate compares; it decides nothing about the full GPU gate.

## Comparison profiles

`compare` admits two encodings only under a named profile (`table_gate.PROFILES`); otherwise it refuses, and a refusal
is neither a pass nor a fail:

- `complete` (the command line, and every base-versus-head comparison): every encoder output except the per-call error
  counts (8 fields, each with its dtype and per-state shape), the 18 calculator feature fields and the actor's three
  outputs;
- `encoder-only` (the in-tree replay checks that run no calculator or actor): the 8 encoder fields, and nothing else.

Either profile refuses a missing, extra, empty or misshapen field or channel, a row count other than the state count,
zero states, decision coordinates that are not distinct (step, game, seat) triples in order, and encodings whose headers
do not name the same states (the stored fixture's or the recording's digest) and the same actor parameters.

## Leg 1: the tables profile

Byte identity of a layout change has two legs, both required: the compiled tables (leg 1) and the encoding of recorded
states (leg 2, the forms below). Leg 1 is `gpu_engine/table_gate_tables.py`, run by the gate command
([below](#the-gate-command-a-comparison-and-nothing-else)) on the two trees it writes from two commits.

It builds each tree's tables in its own interpreter (its own source, home and caches; CPU, no engine step) and
compares every leaf of the prepared observation tables (the encoder's and the belief tables), every leaf of the v5
calculator tables, and the v4 encoder catalog's binding, by path and by each leaf's ORIGINAL shape (its rank included:
a scalar against a one-element vector is a difference), dtype and bytes. The K1 device arrays (the belief tables'
law_valid, law_logp, law_p1 and law_count and the calculator's K1 class tables), over every row including padding row 0,
are reported as their own family.

Before any comparison, each side on its own must match the committed **leaf manifest**
(`gpu_engine/table_gate_manifest.json`, version 1): exactly its leaf paths per family (version 1: 175 observation leaves,
129 calculator leaves and 1 binding leaf; 27 of the 305 are rank 0), each of its rank, dtype and whole shape (every
dimension). A leaf missing on both sides is refused there, as is any extra leaf. Every leaf must be nonempty (a
zero-byte leaf refuses, and so does a comparison of zero bytes), and the 80 leaves the manifest puts on the source
species axis must have its 221 rows (padding row 0 and the 220 species), so a zero-length species axis refuses. Each
leaf also carries a class (fold-read or encoder-only, from the advisory classification below); nothing reads it to
decide anything. Every later layout change runs the gate command against its base and quotes leg 1's leaf counts per
family.

**A layout change changes the manifest in its diff.** A change that adds, removes or reshapes a leaf (a new version
axis, a lane map) writes the next manifest version (`python -m gpu_engine.table_gate_world manifest OUT.json --version
N --mapping TEXT`) and states in its `mapping` what each leaf of the previous version became. That diff is what the
reviewer reads. The profile compares two trees under one manifest; a base whose own manifest lists other leaves is
refused, so a layout change also adds the entry-for-entry proof of its mapping.

## The gate command: a comparison and nothing else

```sh
python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT --simulator-root PATH [--json OUT] [--advise]
```

It materialises both commits, builds both trees' tables, compares them and reports (`table_gate_rule.gate`,
`table_gate_rule.main`). **It decides nothing about the full GPU gate.** Whether a change needs that run is the
Captain's rule, applied from GitHub's changed-file list: every PR runs it unless the Captain waives it in writing, and
stacked PRs may share one run at the top of the stack.

| Exit | Meaning |
|---|---|
| 0 | leg 1 is identical |
| 3 | leg 1 found a difference |
| 2 | refused, or failed for any reason: a malformed or non-canonical commit id, a tree holding a symbolic link, a first-party module loaded from outside its tree, a build that fails or times out, a bad simulator root, an existing report file, an argument error, any exception |

There is no exit 1, and no report field says whether a full gate is required.

1. **Commit ids.** Each must be exactly the repository's object-format length (40 hex digits for SHA-1, 64 for
   SHA-256) in lower case, name a commit, and equal what `git rev-parse --verify ID^{commit}` resolves it to. A ref, a
   branch name, an abbreviation, a tree id, an id in upper case and a 64-digit id on a 40-digit repository (git resolves
   the head followed by 24 zeroes to the head) refuse.
2. **The trees from git objects.** It resolves each commit to its tree in the object database of the repository it runs
   from, writes each tree into a fresh temporary folder from `git archive` and verifies the folder file by file against
   `git ls-tree -r`: every blob a regular file of its mode whose bytes hash to the listed blob id, every gitlink an empty
   folder, nothing missing and nothing else. It never reads a checkout, an index or `git status`, so an
   assume-unchanged or skip-worktree edit, an untracked file or an ignored file in the caller's checkout cannot reach
   the build.
3. **No symbolic links.** The census of main's tree when this rule was set (at the current main merged here) found no
   symbolic link at all, so the rule is the strict one: a tree holding ANY symbolic link refuses, wherever it points.
   The archive's unpacking and the file-by-file verification refuse links as well.
4. **The build.** Leg 1 builds both trees' tables from those folders, each in its own interpreter, with the tree first on
   the import path and the simulator checkout given explicitly. After its imports, each build child asserts that every
   first-party module it loaded (`pokezero`, `gpu_engine`, and any other package or module the tree provides at its top
   or under `src/`) came from inside the materialised tree, from its file and every package path, and that nothing came
   from the checkout the tool runs from (`check_origins`). Otherwise the child exits non-zero and the gate refuses. Each
   child prints how many first-party modules per package it loaded from its tree; the command prints that account. Both
   folders are verified again after the build, so a build that writes into the tree it builds from refuses.
5. **The parent imports nothing from the engine.** `table_gate_world._entry` hands `gate` to `table_gate_rule.main`
   before importing anything else. The parent process then imports only the gate's own modules (`table_gate_rule`,
   `table_gate_tables`), the standard library and numpy, never `pokezero`, an engine module or `table_gate`. The
   simulator checkout is not resolved through engine code: it is the explicit `--simulator-root`.
6. **The report.** It checks the report with the same assertion a stored report gets (`check_report`, below). It
   prints leg 1's counts, the simulator commit and the build children's import accounts. `--json OUT` creates the report
   exclusively, after everything else has passed: an existing file at `OUT` refuses before any work starts and is left
   as it was, and a run that fails writes nothing, so an earlier report can never look current.
7. **`--advise`** prints, clearly labelled as advisory, the paths whose entries differ between the two trees with each
   one's importer chain in the static import closure ([below](#advisory-only)). Nothing consumes it.

**The report** holds exactly these fields: the report schema and the tables profile; the manifest version; the two
commit ids, their tree ids, each side's top-level folder trees (`folder_trees`) and submodule commits (`submodules`);
the simulator commit (`simulator`); leg 1's per-leaf bytes (`measured`) and shapes (`shapes`), the per-family, total and
K1 counts, `identical`, the differing leaves and the first located examples. There is no decision field.

**Submodules.** The table build does not need submodule contents. The repository has one submodule,
`third_party/foul-play`. In a materialised tree its gitlink is an empty folder, and leg 1 builds every manifest leaf
there, so the build demonstrably runs without it. The report records each side's gitlink commits.

**The report check** (`check_report`), on the report the command has just produced and on a stored one. It refuses
(exit 2), whatever the types it meets, unless:

- the report holds exactly the fields above (an unknown field, a decision field among them, refuses), with well-formed
  commit, tree, folder-tree, submodule and simulator ids;
- every manifest leaf is measured and nothing else, each at the manifest's rank and dimensions, with exactly the bytes
  its manifest dtype and shape hold;
- every differing leaf is a manifest leaf, listed once, differing in its bytes only (each side carried the manifest's
  dtype and shape), by a positive byte count no larger than the leaf, with both sides' shapes the manifest's;
- the per-family, total and K1 counts (leaves, bytes, differing leaves and differing BYTES) equal the sums over the
  leaves, and the K1 rows the manifest's;
- `identical` holds exactly when no leaf differs, and the located examples are exactly the first entries of the
  differing list, each of its manifest dtype and shape with its first differing entry inside that shape.

**A stored report.** A later step that consumes a stored report must call `table_gate_rule.check_stored(report)` before
reading any of it. It validates everything a consumer may read: it admits the report's commit ids as the command does
(canonical length, a commit, resolving to itself), re-derives from them both trees (each side on its own), their
top-level folder trees and their submodule commits and refuses any mismatch; with `simulator_root` it also compares the
simulator commit; then it runs the report check above under the head commit's committed manifest. Today's consumer is
the full-gate job's record: the GPU packet of the corpus change stacked on this one (#2093) is to call `gate` and then
`check_stored`, and read only validated fields.

**Trust.** The gate still trusts exactly these, and nothing else:

- the git object database of the repository it runs from (its git commands read no system or global git
  configuration, no `GIT_*` variable and no replacement objects, and every materialised file is checked against its
  blob);
- the Python environment's third-party packages and the interpreter (installed, not checked);
- the simulator checkout at its recorded commit (its files are not verified);
- the tool's own code (`table_gate_rule`, `table_gate_tables`, `table_gate_world`) at the commit it is run from.

It reads no checkout, index, `git status` or report of the engine's code. Environment settings (for example XLA flags)
remain a stated limit.

## Floats are compared in-process, never through a pinned digest

XLA's CPU float output differs between x86_64 and ARM64 by up to 1 ulp. No digest in S0 that is carried across runs
covers float bytes:

- `table_gate.discrete_digest` (an encoding) and `table_gate._digest` (a pytree) hash every leaf's shape and dtype and
  the bytes of its integer, boolean and categorical leaves only; a float leaf contributes its shape and dtype. For the
  engine state, the actions and the decision masks, which hold no floats, that is every byte.
- The two pins in `tests/test_table_gate.py` cover integer, boolean and categorical leaves only: the encoder outputs'
  categorical ids, token types, attention and legal-action masks, switch and move targets and error bits on the stored
  fixture, and the integer and boolean leaves of bundle A's observation tables. Their reference architecture is x86_64.
- Floats are compared in-process, both sides in one job: the direct production encoder, calculator and actor against
  the gate's rows, every leaf of bundle A against the independently built bundle B, and leg 1's two builds in one
  command. The actor's identity in an encoding's header is its parameters' structure, dtypes, configuration and
  precision; its float values are compared through its outputs.
- The fixture header's earlier all-bytes table digest is recorded provenance, not checked. A regenerated fixture records
  the discrete digest and the architecture it was taken on.

## Two forms

**Encoder-only check, over a stored fixture** (`tests/fixtures/table_gate/states.npz`): the engine states and public
tracker carries of eight recorded games at a few steps. It encodes them with the encoder alone, so it covers the tables
the encoder, the calculator and the actor read. It runs on CPU in seconds. `tests/test_table_gate.py` runs it nightly
against itself; a change runs it against its base:

```sh
# in the base tree
python -m gpu_engine.table_gate_world encode base.npz
# in the changed tree
python -m gpu_engine.table_gate_world encode head.npz
python -m gpu_engine.table_gate_world compare base.npz head.npz --json report.json
```

`compare` prints states compared, bytes compared and differing bytes per channel, and the first differences located by
game, step, seat and position. It exits 0 when identical, 1 on any difference and 2 when it refuses. Quote those numbers
in the change's description. Both encodings come from one job on one machine: their float fields are compared byte for
byte, and float output differs across CPU architectures.

**Full gate** (`tests/test_table_gate_full.py`), **PROVISIONAL**: it replays the games through the public engine step,
so the tables the belief fold reads inside the step (the fact masks, the pool mask, the law's tables) are covered too.
It is base versus head on a common recording: the games are recorded once in the base tree, and the same decision
coordinates, actions and actor parameters are replayed and encoded in each tree (`table_gate_world record` and
`replay`; the module docstring has the commands). The engine step's compile does not fit a hosted runner, so it runs on
an accelerator. An earlier commit of the gate's code had one clean base-versus-head run (10 tests; 5,240 states and
373,585,800 bytes compared, 0 differing). The gate's code at this head has not had one yet. Until it has, it is not an
admission criterion, and a change that uses it says that it ran on the provisional gate. Its in-tree determinism control (bundle A against an
independently compiled bundle in the same tree) is not the gate: a change in the shared compiler moves both of its
sides.

## Advisory only

These help a reviewer read a change. Nothing the gate reports depends on them, and nothing consumes them.

- *The static closure.* It is the static import closure of the engine step, the belief fold, the belief tables'
  schema and builder, the table preparation, the team build and the gate's own build of tables and games (10 entry
  modules; 443 files at the previous head). It comes from an AST walk over every import statement in each file, nested
  ones included, with relative imports resolved and parent packages added. A name that is both a module (`name.py`) and
  a package (`name/__init__.py`) resolves to both files, since the import system prefers the package. `gate --advise`
  prints the importer chain of each changed path, from the materialised trees.
- *The field classification.* Every field of the belief tables (`engine_device_belief.Tables`, 41 fields: 18 fold-read,
  23 encoder-only, 0 exempt) is classified; the manifest records each leaf's class from it.
- *The measurements.* The tests trace the engine step's initialisation and step and the encoder (without compiling
  them) with the belief tables wrapped and labelled. They also record what the table and game build runs, imports and
  starts, and the regular files it opens through Python in the build process (by a str, bytes or path-like path).
  They do not see what a child process opens (the node scripts read the simulator checkout) or an open by file
  descriptor.
- *What fails the tests.* The fields read must agree with the field classification, and a new or unclassified field
  fails. The tests fail when a traced file or a measured first-party import lies outside the closure (unless it is one
  of the gate's own files), when a data file the build opens is not listed, and when a listed one is not opened.
- *Where they run.* The nightly subset measures the initialisation, the encoder and the build. Tracing the step itself
  takes minutes and several GB, so `tests/test_table_gate_full.py` (`TableGateRuleStepTests`, CPU, no compile)
  measures it.

`src/pokezero/belief.py` binds Pressure's never-pressured move set at import time, and `gpu_engine/public_moves.py` turns
it into the fold-read field `public_foe_targeted`. A measured trace does not see it; the closure holds both files, and
with one move removed from the set in a copy of the tree, leg 1 finds `public_foe_targeted` differing.

## Proof that it can fail

The gate command is tested on synthetic repositories, with leg 1's build replaced by tables made from the manifest:
identical tables exit 0 and differing tables 3, whatever changed; a ref, an abbreviation, a tree id, an id in upper case
and a 64-digit id on a 40-digit repository refuse at the command and in a stored report; a missing, absent,
non-checkout or nested simulator root refuses; a build that raises, times out, returns nothing usable or writes into its
tree, and any other exception, exits 2; an existing report file refuses and is left as it was, and a failed run writes
none; a symbolic link (absolute, inside the tree, escaping it) in either tree refuses; the dispatcher, run in a fresh
interpreter through a whole comparison, imports nothing from the repository but the gate's own modules; an
assume-unchanged and a skip-worktree edit in the checkout (git status empty) never reach leg 1; a materialised tree whose
file bytes, mode, entries, links or gitlink folder differ refuses, and so does a build that writes into either tree;
submodule commits are recorded and the build sees empty folders; a stored report whose base tree or head tree (each on
its own), folder trees, submodules or simulator commit is not its own, whose leaf shapes are not the manifest's (the
dimensions swapped with the same bytes included), or which holds a decision field, refuses. The build child's origin
check is tested on its own and in a fresh interpreter whose import path puts another `gpu_engine` before the tree's.
Leg 1 is tested on this tree's dumps: one changed byte, a dtype changed with the same bytes, a scalar against a
one-element vector and a changed K1 padding row are each found; a leaf removed on one side, a fold-read field or a
calculator field omitted on both sides, six leaves on both sides, every leaf sliced to zero length and the species axis
cut to its padding row are each refused; and the dump's shapes equal the production tables' own and the manifest's, read
directly as an independent oracle. Each form of leg 2 is tested against deliberate changes in the second bundle only:
one K1 prior lane, one pool-mask bit, one calculator class-table entry and one category vocabulary row (encoder-only
check), and one belief fact-mask bit read by the fold (full gate). Each must report differing bytes in the channel that
reads it. The comparator is also tested directly: one flipped byte in each of the 29 fields the `complete` profile admits
is found in its channel, counted once and located; 0.0 against -0.0 is a difference; a float moved by one ulp leaves the
digests unchanged. `gpu_engine/table_gate_mutations.py` breaks each check on a copy of the source and requires each named
test to fail by assertion, judged from the test results: detected, errored (the test raised something else), broken (a
test was not run) or survived.

## What the fixture covers

Measured on the stored fixture (`python -m gpu_engine.table_gate_world coverage`; pinned in `tests/test_table_gate.py`):
124 decision states from 64 stored (step, game) rows of 8 games.

- Teams: 79 of the 220 source species, 76 moves, 46 abilities and 8 items; revealed to the opponent by the stored
  steps: 52 moves, 2 abilities and 3 items.
- Conditional features (stored rows with at least one): HP below maximum 51, at most half 40, at most a third 28, at
  most a quarter 19; fainted 35; status 22; spikes 4; wish 1. Absent: weather (no row has a weather), recharge, charge
  turns, encore, substitute, transform.
- Belief evidence: moves revealed 55, abilities shown 29, items shown 49, items removed 4, damage dealt 44 and taken
  50, non-proc item exclusions 11, excluded items 35, law evidence 64, law stay-move 55. Absent: belief pins, visible
  pins, excluded abilities, belief conflicts, law conflicts, port knowledge.

So a zero-difference report from this fixture says nothing about the 141 species, the weather and recharge branches
and the evidence kinds the fixture lacks.

## Regenerating the fixture

The fixture's header records what produced it: source and Showdown commits, table digests, the seeds and the command.
Apart from the observation-table digest, which the nightly test checks against bundle A, those values are recorded
provenance and are not enforced at run time. The random keys the engine draws from are in the stored state arrays.

```sh
POKEZERO_TABLE_GATE_FIXTURE_OUT=states.npz python -m unittest \
  tests.test_table_gate_full.TableGateFullTests.test_stored_fixture_is_these_states
```

A new fixture changes `PINNED_OBSERVATION_SHA256` and `PINNED_COVERAGE` in `tests/test_table_gate.py`.
