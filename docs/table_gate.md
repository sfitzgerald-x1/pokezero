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
checks and the report check). The gate compares; it decides nothing about the full GPU gate.

## Comparison profiles

`compare` admits two encodings only under a named profile (`table_gate.PROFILES`), and only when both were made in one
job ([below](#computed-floats-compared-only-within-one-job-never-through-a-pinned-digest)); otherwise it refuses, and a
refusal is neither a pass nor a fail:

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
species axis must have its 221 rows (padding row 0 and the 220 species), so a zero-length species axis refuses. A
manifest entry holds exactly a rank, a dtype and a shape. Every later layout change runs the gate command against its
base and quotes leg 1's leaf counts per family.

**A layout change changes the manifest in its diff.** A change that adds, removes or reshapes a leaf (a new version
axis, a lane map) writes the next manifest version (`python -m gpu_engine.table_gate_world manifest OUT.json --version
N --mapping TEXT`) and states in its `mapping` what each leaf of the previous version became. That diff is what the
reviewer reads. The profile compares two trees under one manifest; a base whose own manifest lists other leaves is
refused, so a layout change also adds the entry-for-entry proof of its mapping.

## The gate command: a comparison and nothing else

```sh
python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT --simulator-root PATH [--json OUT]
```

It materialises both commits, builds both trees' tables, compares them and reports (`table_gate_rule.gate`,
`table_gate_rule.main`). **It decides nothing about the full GPU gate.** Whether a change needs that run is the
Captain's rule, applied from GitHub's changed-file list: every PR runs it unless the Captain waives it in writing, and
stacked PRs may share one run at the top of the stack.

| Exit | Meaning |
|---|---|
| 0 | leg 1 is identical |
| 3 | leg 1 found a difference |
| 2 | refused, or failed for any reason: a malformed or non-canonical commit id, a tree holding a symbolic link, a first-party module loaded from outside its tree, a build that fails or times out, a bad simulator root, an existing report file, an argument error, a failure to print or flush its output or to write the report, any exception |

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
   from the checkout the tool runs from (`check_origins`). The simulator root is resolved once, in the parent, to an
   absolute path (`resolve_simulator_root`), before its commit is recorded and before either child starts; both
   children, which run in other working directories, get that path, so a relative root cannot mean two places. Otherwise the child exits non-zero and the gate refuses. Each
   child prints how many first-party modules per package it loaded from its tree; the command prints that account. Both
   folders are verified again after the build, so a build that writes into the tree it builds from refuses.
5. **The parent imports nothing from the engine.** `table_gate_world._entry` hands `gate` to `table_gate_rule.main`
   before importing anything else. The parent process then imports only the gate's own modules (`table_gate_rule`,
   `table_gate_tables`), the standard library and numpy, never `pokezero`, an engine module or `table_gate`. The
   simulator checkout is not resolved through engine code: it is the explicit `--simulator-root`.
6. **The report, published last.** It checks the report with the same assertion a stored report gets (`check_report`,
   below). It prints leg 1's counts, the simulator commit, the build children's import accounts and a one-line summary,
   and flushes them. Only then does `--json OUT` create the report, exclusively; nothing that can fail follows, and a
   failure while the report is written or flushed removes it. An existing file at `OUT` refuses before any work starts
   and is left as it was. A run that exits 2 for any reason, a closed pipe at the final print included, leaves no
   report, so an earlier or a failed run's report can never look current.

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
- the redundant fields are held to the same exact types as the measured ones: a differing leaf's `base_shape` and
  `head_shape` are lists of integers, and a located example's `differing_bytes` is an integer (`[916.0]` and `true`,
  which Python compares equal to `[916]` and `1`, refuse);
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

## Computed floats: compared only within one job, never through a pinned digest

**The rule.** Computed floating-point outputs (encoder features, calculator features, actor outputs, tracker beliefs)
may be compared only between runs produced inside one controlled job, on the same device, with the same runtime and
libraries, and only when that job also shows a self-comparison, the same tree run twice in separate processes,
bit-identical. They are never compared with, or pinned as, a value or fingerprint persisted from another job, run or
machine. Stored input bytes (a committed fixture's arrays, as written) may be pinned anywhere.

**What the code enforces.**

- **Job identity.** A job is a random nonce (128 bits) and the runtime fingerprint of the process that creates it:
  device kinds and count, CPU model, GPU driver, CUDA driver and runtime, cuBLAS and cuDNN versions (recorded as
  `absent` on CPU, explicitly), Python, jax, jaxlib, numpy, platform and architecture, and `XLA_FLAGS`
  (`table_gate.new_job`, the `job` command). It is created once per job and passed to every process of the job in
  `POKEZERO_TABLE_GATE_JOB`.
- **Every process checks itself.** Before it encodes or writes, a process given a job measures its own fingerprint and
  refuses unless it equals the job's (`table_gate.current_job`), so a process on another device or runtime cannot
  claim the job. An encoding made in a job carries the nonce and the fingerprint in its header, with a random id of the
  process that made it. One made outside any job records none. `save_encoded` writes only an encoding of the writing
  process's own job.
- **Every comparison of encodings is bound to one job.** `table_gate.compare`, and everything that calls it (the
  `compare`, `self-compare` and `verdict` commands, the full gate's base-against-head test), refuses, with no
  override, unless both encodings carry a nonce, the nonces are equal and the fingerprints are equal. An encoding
  without a nonce cannot be compared. Two encodings carrying one nonce with different fingerprints (a nonce reused by
  another job, or claimed on another device) are refused.
- **In-process comparisons are separate.** Comparisons of two encodings that one process computed itself (bundle A
  against bundle B, the gate's rows against the direct oracle, the "gate can fail" proofs) go through
  `table_gate.compare_in_process`. It admits only the exact objects the encoder returned in this process: they are held
  weakly in a module-private registry keyed by id and checked by identity, so an entry dies with its object and a
  later object at a reused id is not in it. The mark is not on the encoding (no field, no attribute), so an encoding
  read by `load_encoded`, a copy (`copy.copy`, `copy.deepcopy`, `dataclasses.replace`), a pickle round-trip and a
  hand-built `Encoded`, whatever attributes it is given, are all refused. One process is one device, one runtime and
  one set of libraries, so it needs no job; the nightly subset, which runs outside any job, uses it. Nothing on the
  job-bound path calls it: `compare`, `self_comparison`, `verdict`, `check_receipt` and the command line run with it
  made to fail.
- **The self-comparison is a precondition of the verdict.** In each job the head tree's replay runs twice, in two
  separate processes, and the two encodings are compared (`self-compare`). The stored record holds the job, whether
  they are identical, the bytes compared, the differing bytes, the two process ids, the comparison report and the
  record's digest. The base-against-head verdict (`table_gate.verdict`: the full gate's test and the `verdict`
  command) refuses, and never passes, unless that stored self-comparison exists, reproduces its digest, is from the
  same job (nonce and fingerprint), is of two separate processes and of the head's states and actor parameters, and is
  bit-identical over a nonempty comparison. A difference between base and head is then a difference that the job's
  own run-to-run noise does not explain. The in-process determinism controls remain as controls.
- **Receipt.** The `verdict` command's receipt records the verdict, the job's nonce and fingerprint, the
  self-comparison's digest and the report. `check-receipt` (`table_gate.check_receipt`) checks it afterwards: the
  encodings and the self-comparison must carry the receipt's job, the self-comparison's digest must be the receipt's,
  and the verdict recomputed from them must equal the receipt.

What this does not cover: the nonce and fingerprint are what a process declares and measures, not a signature. A
fingerprint covers the device and libraries listed above, not every setting that can move a float. Which tree each
encoding came from is in the packet's records, not in the encoding.

XLA's CPU float output differs between x86_64 and ARM64 by up to 1 ulp. No digest in S0 that is carried across runs
covers float bytes:

- `table_gate.discrete_digest` (an encoding) and `table_gate._digest` (a pytree) hash every leaf's shape and dtype and
  the bytes of its integer, boolean and categorical leaves only; a float leaf contributes its shape and dtype. For the
  engine state, the actions and the decision masks, which hold no floats, that is every byte.
- The two pins in `tests/test_table_gate.py` cover integer, boolean and categorical leaves only: the encoder outputs'
  categorical ids, token types, attention and legal-action masks, switch and move targets and error bits on the stored
  fixture, and the integer and boolean leaves of bundle A's observation tables. Their reference architecture is x86_64.
- Computed floats are compared only within one job: base against head through the job-bound `compare`, and, in one
  process (`compare_in_process` and the tests' direct comparisons), the direct production encoder, calculator and
  actor against the gate's rows, every leaf of bundle A against the independently built bundle B, and leg 1's two
  builds in one command. The actor's identity in an encoding's header is its parameters' structure, dtypes, configuration and
  precision; its float values are compared through its outputs.
- The fixture header's earlier all-bytes table digest is recorded provenance, not checked. A regenerated fixture records
  the discrete digest and the architecture it was taken on.

## Supported environments

The encoder's floating-point output is not the same bytes on every CPU. Measured on the stored fixture (657 decision
states), with the nightly runner's XLA flags and with none (the flags change nothing):

- x86_64 (AMD EPYC with AVX-512, the cluster's CPU nodes) and ARM64 (Arm Neoverse N1 and AmpereOne on the cluster, and
  Apple ARM64 under macOS) form two classes. Within a class every field is bit-identical.
- Between the classes, 96 of 2,514,996 `numeric_features` elements differ by 1 ulp (at most 1.5e-8), all in the first
  belief token of 5 states, and 9 elements of the calculator's `mine` field by at most 4 float16 ulp, downstream of
  them. Every integer, boolean and categorical field, the other calculator fields and the actor's three outputs are
  identical.

So, as the section above states, the nightly test pins no digest of floating-point output. It runs unchanged, with
nothing skipped, on x86_64 Linux (the hosted nightly runner, GitHub's `ubuntu-latest`, and the cluster's CPU nodes),
on ARM64 Linux and on macOS ARM64. A base-versus-head comparison of encodings (`compare`) and the full gate encode both sides on the same
platform, in the same job; the tool refuses anything else ([above](#computed-floats-compared-only-within-one-job-never-through-a-pinned-digest)).

## Two forms

**Encoder-only check, over a stored fixture** (`tests/fixtures/table_gate/states.npz`): the engine states and public
tracker carries of the 32 corpus games at a few steps. It encodes them with the encoder alone, so it covers the tables
the encoder, the calculator and the actor read. It runs on CPU in seconds. `tests/test_table_gate.py` runs it nightly
against itself; a change runs it against its base:

```sh
# one job, on one machine: create it once, every process below inherits it
export POKEZERO_TABLE_GATE_JOB="$(python -m gpu_engine.table_gate_world job)"
# in the base tree
python -m gpu_engine.table_gate_world encode base.npz
# in the changed tree, twice, in two processes
python -m gpu_engine.table_gate_world encode head-1.npz
python -m gpu_engine.table_gate_world encode head-2.npz
python -m gpu_engine.table_gate_world self-compare head-1.npz head-2.npz self-comparison.json
python -m gpu_engine.table_gate_world verdict base.npz head-1.npz self-comparison.json --json receipt.json
```

`verdict` prints states compared, bytes compared and differing bytes per channel, the first differences located by game,
step, seat and position, and the self-comparison it required. It exits 0 when identical, 1 on any difference and 2 when
it refuses: a missing, foreign or non-identical self-comparison, or encodings of another job or none. Quote those
numbers in the change's description. Encodings are compared only inside the job that made them (see the rule above);
`compare` measures two encodings of one job without the self-comparison and is not a verdict.

**Full gate** (`tests/test_table_gate_full.py`), **PROVISIONAL**: it replays the games through the public engine step,
so the tables the belief fold reads inside the step (the fact masks, the pool mask, the law's tables) are covered too.
It is base versus head on a common recording: the games are recorded once in the base tree, and the same decision
coordinates, actions and actor parameters are replayed and encoded in each tree, all in one job: the head tree's
replay twice, in separate processes, for the job's self-comparison, which the base-against-head test requires
(`table_gate_world record`, `replay`, `self-compare`, `verdict`; the module docstring of
`tests/test_table_gate_full.py` has the commands). The engine step's compile does not fit a hosted runner, so it runs on
an accelerator. The direct oracle compiles the engine programs with the gate's own `CompileSpec` (the one statement of
their XLA options, `table_gate.CompileSpec`); before compiling it computes the compile-cache key it is about to request
and refuses, before anything is compiled, unless it is the key the gate's compile requested, so an accelerator run
compiles the engine step once. `TableGateReuseTests` shows on CPU that both lowerings are one module and that both
actual compile calls request that key. An earlier commit of the gate's code had one clean base-versus-head run (10
tests; 5,240 states and 373,585,800 bytes compared, 0 differing). The gate's code at this head has not had one yet. Until it has, it is not an
admission criterion, and a change that uses it says that it ran on the provisional gate. Its in-tree determinism control (bundle A against an
independently compiled bundle in the same tree) is not the gate: a change in the shared compiler moves both of its
sides.

## An import-time constant

`src/pokezero/belief.py` binds Pressure's never-pressured move set at import time, and `gpu_engine/public_moves.py` turns
it into the belief-table field `public_foe_targeted`. A trace of the engine step would not see it; leg 1 compares the
compiled tables, and with one move removed from the set in a copy of the tree, leg 1 finds `public_foe_targeted`
differing.

## Proof that it can fail

The gate command is tested on synthetic repositories, with leg 1's build replaced by tables made from the manifest:
identical tables exit 0 and differing tables 3, whatever changed; a ref, an abbreviation, a tree id, an id in upper case
and a 64-digit id on a 40-digit repository refuse at the command and in a stored report; a missing, absent,
non-checkout or nested simulator root refuses; a build that raises, times out, returns nothing usable or writes into its
tree, and any other exception, exits 2; an existing report file refuses and is left as it was, and a failed run writes
none, a closed pipe at the final print, a failed flush and a failed write of the report included (the report is
created only after the output is flushed); a relative simulator root is resolved once, and the build gets the absolute
path; through the real `build_trees` routing (only the per-tree build child replaced, writing each tree's dump from
what that tree holds), two distinct dumps differing at the final byte of a leaf exit 3 with that last entry located; a symbolic link (absolute, inside the tree, escaping it) in either tree refuses; the dispatcher, run in a fresh
interpreter through a whole comparison, imports nothing from the repository but the gate's own modules; an
assume-unchanged and a skip-worktree edit in the checkout (git status empty) never reach leg 1; a materialised tree whose
file bytes, mode, entries, links or gitlink folder differ refuses, and so does a build that writes into either tree;
submodule commits are recorded and the build sees empty folders; a stored report whose base tree or head tree (each on
its own), folder trees, submodules or simulator commit is not its own, whose leaf shapes are not the manifest's (the
dimensions swapped with the same bytes included), whose redundant shapes or counts are of another type (`[916.0]`,
`true`), or which holds a decision field, refuses. The build child's origin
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
test was not run) or survived. Its rows include the sixth review's two comparison mutations, which survived the earlier
tests: the base dump loaded twice, and the final byte of every leaf left out of the comparison.

## The canonical corpus

The committed fixture is the canonical corpus, bound to its contents by constants in code
(`table_gate_world.CANONICAL_CORPUS`), not by anything the file says about itself:

- its counts: 15 stored steps, 480 stored (step, game) rows and 657 decision states, each checked by name first, so a
  truncated corpus is refused before any digest is compared;
- the sha256 of every array the file holds (the header included), and `table_gate.snapshot_digest` of the loaded
  fixture, every byte of its states and tracker carries.

Both digests are byte-complete digests of stored INPUT bytes, the arrays as written, not of anything computed here, so
they are the same on every architecture; the rule for computed floats
([above](#computed-floats-compared-only-within-one-job-never-through-a-pinned-digest)) is unaffected.

A NEWLY GENERATED fixture (the full gate writes one from its recording when `POKEZERO_TABLE_GATE_FIXTURE_OUT` is set)
holds tracker floats computed in that run, so it is not held to those pins. It must reproduce the canonical corpus's
discrete content (`table_gate_world.check_reproduction`): its decision coordinates, decision masks and the exact
integer, boolean and categorical state and tracker fields, a float field contributing its shape and dtype only. Its
floats are compared in the same process instead: its encoder rows must equal the replay's, byte for byte. `encode` and `coverage` admit the canonical corpus only (`admit-fixture` checks it without the engine),
the nightly tests check it, and the full-gate job refuses to run unless both of its trees hold it. Another fixture,
including a newly recorded one, goes only through `--unpinned-fixture PATH`; its encodings and printed results are
labelled non-canonical, `compare` prints both sides' labels, and the full-gate job has no such path.

A stored recording's digest covers its normalised `CompileSpec`, so a recording whose compile options were changed no
longer reproduces its digest and `load_recording` refuses it.

## What the fixture covers

The stored fixture is the gate's leg-2 corpus: 32 games (table_gate_world.CorpusWorld) whose 64 teams were chosen from
600 generated teams to put every source species and every conditional branch family on a team. Measured on the stored
fixture (`python -m gpu_engine.table_gate_world coverage`; pinned in `tests/test_table_gate.py`): 657 decision states
from 480 stored (step, game) rows at 15 steps.

Two counts are given for each feature: stored rows (stored (step, game) rows with at least one) and decision-bearing
rows (those rows where a seat also has a decision, the rows whose encoding the gate compares).

- Teams: all 220 source species (208 of them active in a stored row), 117 moves, 71 abilities and 13 items; revealed to
  the opponent by the stored steps: 96 moves, 27 abilities and 6 items.
- Weather values: none, rain, sun and sand; no hail.

| Conditional feature | Stored rows | Decision-bearing rows |
|---|---|---|
| Weather | 64 | 39 |
| Recharge | 1 | 1 |
| Charge turn | 1 | 1 |
| Encore | 1 | 1 |
| Substitute | 24 | 18 |
| Wish | 12 | 1 |
| Spikes | 109 | 55 |
| HP below maximum / at most half / a third / a quarter | 404 / 268 / 226 / 166 | 293 / 190 / 158 / 117 |
| Fainted | 346 | 206 |
| Status | 307 | 217 |
| Transform | 0 | 0 |

| Belief evidence | Stored rows | Decision-bearing rows |
|---|---|---|
| Moves revealed | 443 | 303 |
| Abilities shown | 346 | 219 |
| Items shown | 424 | 284 |
| Items removed | 203 | 101 |
| Damage dealt / taken | 390 / 423 | 258 / 283 |
| Non-proc item exclusions | 189 | 53 |
| Excluded items | 401 | 261 |
| Law evidence | 480 | 340 |
| Law stay-move | 441 | 301 |
| Port knowledge | 2 | 2 |
| Belief pins, visible pins, excluded abilities, belief conflicts, law conflicts | 0 | 0 |

The full gate's recording of the same 32 games covers more than the stored steps (5,240 decision states over 185
steps; weather in 814 recorded rows, again none, rain, sun and sand, no hail; recharge, charge turns and encore in more
rows; its decision-bearing rows were not counted separately). A zero-difference report is evidence about the measured
states and the branches they activate only: here, nothing about hail, transform or the absent evidence kinds, and
recharge, charge turns, encore and wish rest on one decision-bearing row each in the stored fixture.

## Regenerating the fixture

The fixture's header records what produced it: source and Showdown commits, table digests, the seeds and the command.
Those values are recorded provenance and are not enforced at run time (the nightly test pins the discrete digest of
bundle A's observation tables instead). The header also lists the random keys and where each is used; the
engine's per-battle keys travel in the stored state arrays.

```sh
POKEZERO_TABLE_GATE_FIXTURE_OUT=states.npz python -m unittest \
  tests.test_table_gate_full.TableGateFullTests.test_stored_fixture_is_these_states
```

A new fixture is non-canonical until a change commits it with new `CANONICAL_CORPUS` constants, and changes
`PINNED_OBSERVATION_DISCRETE_SHA256` and `PINNED_COVERAGE` in `tests/test_table_gate.py`.
