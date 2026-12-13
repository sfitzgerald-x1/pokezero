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
`gpu_engine/table_gate_manifest.json` (leg 1), `gpu_engine/table_gate_rule.py` (when the full gate is required).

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
([below](#the-gate-command-two-commit-ids-in)) on the two trees it writes from two commits.

It builds each tree's tables in its own interpreter (its own source, home and caches; CPU, no engine step) and
compares every leaf of the prepared observation tables (the encoder's and the belief tables), every leaf of the v5
calculator tables, and the v4 encoder catalog's binding, by path and by each leaf's ORIGINAL shape (its rank included:
a scalar against a one-element vector is a difference), dtype and bytes. The K1 device arrays (the belief tables'
law_valid, law_logp, law_p1 and law_count and the calculator's K1 class tables), over every row including padding row 0,
are reported as their own family.

Before any comparison, each side on its own must match the committed **leaf manifest**
(`gpu_engine/table_gate_manifest.json`, version 1): exactly its leaf paths per family (version 1: 175 observation leaves,
of which 115 are fold-read belief leaves and 60 encoder-only, 129 calculator leaves and 1 binding leaf; 27 of the 305
are rank 0), each of its rank and dtype. A leaf missing on both sides is refused there, as is any extra leaf. Every leaf
must be nonempty (a zero-byte leaf refuses, and so does a comparison of zero bytes), and the 80 leaves the manifest
puts on the source species axis must have its 221 rows (padding row 0 and the 220 species), so a zero-length species
axis refuses. Every later layout change runs the gate command against its base and quotes leg 1's leaf counts per
family.

**A layout change changes the manifest in its diff.** A change that adds, removes or reshapes a leaf (a new version
axis, a lane map) writes the next manifest version (`python -m gpu_engine.table_gate_world manifest OUT.json --version
N --mapping TEXT`) and states in its `mapping` what each leaf of the previous version became. That diff is what the
reviewer reads. The profile compares two trees under one manifest; a base whose own manifest lists other leaves is
refused, so a layout change also adds the entry-for-entry proof of its mapping.

The report's `value_rule` lists the differing leaves that require the full gate (below).

## The gate command: two commit ids in

```sh
python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT [--json REPORT.json] [--advise]
```

One command computes leg 1 and the trigger decision ([below](#when-the-full-gate-is-required)) in the same invocation
(`table_gate_rule.gate`). It takes two full commit ids and nothing else. A ref, a branch name, an abbreviation or a tree
id refuses, and there is no option to pass a checkout, a folder or a report.

1. It resolves each commit to its tree in the object database of the repository it runs from.
2. It writes each tree into a fresh temporary folder from git objects (`git archive` of the commit) and verifies the
   folder file by file against `git ls-tree -r`. Every blob must be a file of its mode whose bytes hash to the listed
   blob id, every gitlink an empty folder, with nothing missing and nothing else. It never reads a checkout, an index
   or `git status`, so an assume-unchanged or skip-worktree edit, an untracked file or an ignored file in the caller's
   checkout cannot reach the build.
3. Leg 1 builds both trees' tables from those folders, each in its own interpreter, and compares them. Both folders
   are verified again after the build, so a build that writes into the tree it builds from refuses.
4. The changed paths come from a diff of the two TREE objects: `git -c diff.ignoreSubmodules=none diff-tree -r
   --no-renames -z --ignore-submodules=none BASE_TREE HEAD_TREE`. The diff is cross-checked against the two trees'
   own `ls-tree` listings, and any disagreement refuses. Git's submodule-ignore settings (`ignore = all` in
   `.gitmodules`, or in the repository's configuration) cannot hide a changed gitlink.
5. It checks the report it has just produced for internal consistency (`check_report`, below) and applies the two rules
   to the report and the changed paths.

It prints leg 1's counts and the decision. It exits 0 when leg 1 is identical and the full gate is not required, 1
when leg 1 is identical and the full gate is required, 3 when leg 1 found a difference (the decision then says whether
the full gate is required too), and 2 when it refuses. `--json` writes the report: the two commit ids and their tree
ids, every leaf's bytes and shape, the differing leaves, the submodules' commits and the decision. The report is an
output only. No command reads a decision back from a file; the earlier `tables BASE_TREE HEAD_TREE` and `triggers
BASE HEAD --tables REPORT` commands are gone.

**Submodules.** The table build does not need submodule contents. The repository has one submodule,
`third_party/foul-play`. In a materialised tree its gitlink is an empty folder, and leg 1 builds every manifest leaf
there, so the build demonstrably runs without it. The report records each side's gitlink commits (`submodules`) and
`submodules_materialised: false`. A changed gitlink is a changed path. Under `third_party/` it lies under a root, and a
gitlink anywhere else requires the full gate too, because its contents are not paths of the tree. `.gitmodules` is a
root.

**The internal consistency assertion** (`check_report`) on the report the command has just produced. It refuses (exit
2), whatever the types it meets, unless:

- every manifest leaf is measured and nothing else, each with a positive byte count equal to its recorded shape's size
  times its manifest dtype's item size, at the manifest's rank, on the manifest's 221 rows when it lies on the species
  axis (the manifest records rank and dtype, not whole shapes);
- every differing leaf is a manifest leaf, listed once, with known kinds, a differing byte count that is positive
  exactly when its bytes differ and never more than the leaf holds, and both sides' shapes;
- the per-family, total and K1 counts (leaves, bytes, differing leaves and differing BYTES) equal the sums over the
  leaves;
- `identical` holds exactly when no leaf differs, the located examples are exactly the first entries of the differing
  list, and `value_rule` is the one the rule computes.

**A stored report.** A later step that consumes a stored report must call `table_gate_rule.check_stored(report)`. It
re-derives both tree identities from the report's commit ids in the object database, refuses when the base's tree or
the head's tree differs from the report's (each checked on its own), and re-runs the consistency assertion under the
head commit's committed manifest. The report also carries each side's top-level folder trees (`folder_trees`: `src`,
`gpu_engine`, `schemas`, `tests`, ... as git names them), which `check_stored` re-derives too. Today's consumer is the
full-gate job's record: the GPU packet of the corpus change stacked on this one (#2093) consumes a stored report through
one function, `tree_identities()`, which re-derives the git tree ids of the folders it built from and refuses on a
mismatch.

**Trust boundary.** The gate trusts two things and nothing else: the git object database of the repository it runs
from, and the Python environment it runs in (the interpreter, the installed packages and this tool's own code). It
reads no checkout, index, `git status` or report. Its git commands read no system or global git configuration, no
`GIT_*` variable and no replacement objects. The repository's own configuration can change neither the diff (submodule
ignoring is overridden) nor the trees (each is checked against `ls-tree`). What lies outside that boundary stays a
stated limit. The simulator checkout and node, which the build runs, are external simulator inputs. The installed
packages are trusted, not checked. Environment settings (for example the JAX and XLA flags) are not checked either.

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
in the change's description.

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

## When the full gate is required

The full gate is required when EITHER of two rules in `gpu_engine/table_gate_rule.py` fires. **The trigger is
deliberately coarse.** It decides only from changed paths and from the leg-1 report the same invocation produced. No
reasoning about imports and no measurement can turn it off, so almost every change to the engine's source needs the
full gate once, at its final head.

**(a) The PATH rule.** The full gate is required when any changed, added, removed or renamed path lies under one of
the engine's source roots, or is a Python file anywhere, unless it is exempt. The roots (`ENGINE_ROOTS`, each with its
reason in the code):

| Root | Why |
|---|---|
| `gpu_engine/` | the engine step, the belief fold, the belief tables' schema and builder, the table preparation, the team build, the scripts the build runs on the simulator, and the gate itself |
| `src/` | first on the step's and the build's import path: `src/pokezero`, its data files, and any package added beside it |
| `scripts/` | importable as the `scripts` package, because the repository root is on the import path; engine modules import from it |
| `third_party/` | vendored code and patches: `src/pokezero/foulplay_bridge.py` puts `third_party/foul-play` on the import path, and the native search engine is built with the patches |
| `rust/` | the native search engine, which `src/pokezero` imports as an installed extension |
| `pyproject.toml`, `uv.lock` | the dependency pins and locked versions: another jax or numpy can change the compiled step or a table |
| `.gitmodules` | the submodule settings: where `third_party/foul-play` comes from, and whether git ignores its changes |

A Python file outside these roots also counts, because the repository root is on the import path, and so does a
changed gitlink (a submodule) anywhere.

Exempt, and nothing else:

- by prefix: `tests/`, `docs/` and `.github/workflows/`;
- by exact path: the committed `EXEMPT` list, each entry with a reason (23 files today: benchmarks, canaries,
  depth-search gates and analysis tools, each run by hand as its own program). No folder or pattern exempts a file,
  and a new file or package under a root is on no list. An entry must name a file that exists under a root and is
  neither a closure entry nor build data, so an entry whose file was removed or renamed refuses (`check_exempt`).

A change to an exempt file's CONTENT is not gated: the rule sees an exempt path and lets it through, whatever the file
now does. Such a change needs a human look in review. That is the residual cost of exact-path exemptions.

The changed paths come from the diff of the same two tree objects leg 1 compares (the command, above), not from the
merge base, so a renamed file counts as the removal of its old path and the addition of its new one.

- It sees any change to a file under the roots, whatever the file does, and any new file there.
- It cannot see what lies outside the repository (the simulator checkout, the installed packages themselves),
  environment variables and flags, a change to an exempt file's content, what a changed gitlink's submodule now
  contains (the gitlink itself is seen), or a file outside the roots that code under a root reads by its path. For the last, the build measurement below checks that every data file the build opens through Python
  lies under a root.

**(b) The VALUE rule.** Leg 1 found a difference in a leaf whose manifest class is fold-read (the engine step's
initialisation or step reads it), or in a leaf the manifest does not classify. Every field of the belief tables
(`engine_device_belief.Tables`, 41 fields: 18 fold-read, 23 encoder-only, 0 exempt) is classified, and a new or
unclassified field fails the nightly test. A belief leaf takes its field's class. Every other leaf (the encoder's
tables, the calculator's tables, the binding) is encoder-only, because the step is given the belief tables alone.

It reads the report the same invocation has just produced from the trees it materialised, never a file, and only
after that report passed the internal consistency assertion.

- It sees a changed table value whatever caused it: a constant bound when a module is imported, a data file, the
  simulator checkout, an installed package.
- It cannot see what leg 1 does not build or compare: a change to the step's or the fold's code (the tables stay
  identical), the engine's own mechanics tables (which the step reads and leg 1 does not dump), and tables under other
  build inputs than leg 1's single contract, team bank and simulator.

**Advisory only.** These help a reviewer judge an exemption; neither can turn the full gate off.

- *The static closure.* It is the static import closure of the engine step, the belief fold, the belief tables'
  schema and builder, the table preparation, the team build and the gate's own build of tables and games (10 entry
  modules; 443 files today). It comes from an AST walk over every import statement in each file, nested ones
  included, with relative imports resolved and parent packages added. A name that is both a module (`name.py`) and a
  package (`name/__init__.py`) resolves to both files, since the import system prefers the package. `gate
  --advise` prints the importer chain of each path the PATH rule flags, from the materialised trees.
- *The measurements.* The tests trace the engine step's initialisation and step and the encoder (without compiling
  them) with the belief tables wrapped and labelled. They also record what the table and game build runs, imports and
  starts, and the regular files it opens through Python in the build process (by a str, bytes or path-like path).
  They do not see what a child process opens (the node scripts read the simulator checkout) or an open by file
  descriptor.
- *What fails the tests.* The fields read must agree with the field classification. The tests fail when a traced
  file or a measured first-party import lies outside the closure (unless it is one of the gate's own files), when an
  exempt file is imported or run, when a data file the build opens is not listed or lies outside the roots, and when
  a listed one is not opened.
- *Where they run.* The nightly subset measures the initialisation, the encoder and the build. Tracing the step itself
  takes minutes and several GB, so `tests/test_table_gate_full.py` (`TableGateRuleStepTests`, CPU, no compile)
  measures it.

The case that forced the redesign: `src/pokezero/belief.py` binds Pressure's never-pressured move set at import time,
and `gpu_engine/public_moves.py` turns it into the fold-read field `public_foe_targeted`. A measured trace does not see
it. The tests check it against both rules. With one move removed from the set in a copy of the tree, leg 1 finds
`public_foe_targeted` differing and the VALUE rule requires the full gate. The PATH rule requires it for `belief.py`,
which lies under `src/`.

## Proof that it can fail

The gate command is tested on synthetic repositories, with leg 1's build replaced by tables made from the manifest:
an assume-unchanged edit and a skip-worktree edit in the checkout (git status empty) never reach leg 1; a materialised
tree whose file bytes, mode, entries or gitlink folder differ refuses, and so does a build that writes into either
tree; a changed gitlink is a changed path with git's submodule-ignore settings off and on; a change to `.gitmodules`
alone requires the full gate; the diff must agree with the two trees' listings; a stored report whose base tree or
whose head tree is not its commit's refuses (each tested on its own); a ref, an abbreviation, a tree id and a report
input are refused. Leg 1 is tested on this tree's dumps: one changed byte, a dtype changed with the same bytes, a scalar against a
one-element vector and a changed K1 padding row are each found; a leaf removed on one side, a fold-read field or a
calculator field omitted on both sides, six leaves on both sides, every leaf sliced to zero length and the species axis
cut to its padding row are each refused; and the dump's shapes equal the production tables' own, read directly as an
independent oracle. Each form of leg 2 is tested against deliberate changes in the second bundle only: one K1 prior lane, one pool-mask bit, one
calculator class-table entry and one category vocabulary row (encoder-only check), and one belief fact-mask bit read by
the fold (full gate). Each must report differing bytes in the channel that reads it. The comparator is also tested
directly: one flipped byte in each of the 29 fields the `complete` profile admits is found in its channel, counted once
and located; 0.0 against -0.0 is a difference. `gpu_engine/table_gate_mutations.py` breaks each check on a copy of the
source: the guards of the comparator, the profiles, leg 1 and its manifest, the VALUE rule and the report's consistency
assertion (the K1 differing-byte total among it), the PATH rule's changed paths (added, removed and renamed files, the
two trees rather than the merge base, changed gitlinks under both submodule-ignore settings, `.gitmodules`, the
cross-check against the listings), the trees written from git objects (an assume-unchanged edit, a skip-worktree edit,
the verification after the build), a stored report's base tree and head tree checked separately, the exempt list, and
the advisory closure's edges and its cross-check. It requires each named test to fail by
assertion, judged from the test results: detected, errored (the test raised something else), broken (a test was not
run) or survived.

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
