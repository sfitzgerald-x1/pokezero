# The table identity gate

A change that rebuilds the tables the encoder, the belief and the calculator read (a new layout, a version axis, a lane
map) must leave every model input of an existing game exactly as it was. The gate checks this byte for byte on recorded
decision states of the pinned format: categorical ids, numeric features, the other encoder outputs, the v5 calculator
features, and the v5 actor's policy logits, value and value logits.

A zero-difference report is evidence about the measured states and the branches they activate, and nothing more. A
table entry no measured state reads (for example a species absent from the games) can change without a single
differing byte; see [What the fixture covers](#what-the-fixture-covers).

Code: `gpu_engine/table_gate.py` (recording, encoding, comparison profiles), `gpu_engine/table_gate_world.py` (the
games, the production bundle and a command line), `gpu_engine/table_gate_rule.py` (when the full gate is required).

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
states (leg 2, the forms below). Leg 1 is `gpu_engine/table_gate_tables.py`:

```sh
python -m gpu_engine.table_gate_world tables BASE_TREE HEAD_TREE --json tables.json
```

It builds each tree's tables in its own interpreter (its own source, home and caches; CPU, no engine step) and
compares, by path, shape, dtype and bytes: every leaf of the prepared observation tables (the encoder's and the belief
tables), every leaf of the v5 calculator tables, and the v4 encoder catalog's binding. The K1 device arrays (the belief
tables' law_valid, law_logp, law_p1 and law_count and the calculator's K1 class tables), over every row including
padding row 0, are reported as their own family. It exits 0 when every leaf is identical, 1 on any difference and 2
when it refuses: a leaf on one side only, a family with zero leaves, or K1 arrays whose row counts disagree. Every
later layout change runs it against its base and quotes its leaf counts per family.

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
an accelerator. It has not yet had its first clean run in this form; until it has, it is not an admission criterion,
and a change that uses it says that it ran on the provisional gate. Its in-tree determinism control (bundle A against an
independently compiled bundle in the same tree) is not the gate: a change in the shared compiler moves both of its
sides.

## When the full gate is required

`gpu_engine/table_gate_rule.py` classifies:

- every field of the belief tables (`engine_device_belief.Tables`, 41 fields: 18 fold-read, 23 encoder-only, 0 exempt): `fold-read` fields are read by the
  engine step's initialisation or step, so a change to their values needs the full gate; `encoder-only` fields are
  read by the encoder alone; `exempt` fields are read by neither, each with its reason. A field the rule does not
  classify fails the nightly test;
- the repository files that read the tables or build them and the games (104 files: 16 step, 60 source, 9 encoder, 19 exempt): `step` and `source` files
  require the full gate; `encoder` files (the encoder's own code and the calculator's) are covered by the encoder-only
  check; `exempt` files say why they are outside both.

The classification is checked from the source towards the lists. The tests trace the engine step's initialisation and
step and the encoder (without compiling them) with the belief tables wrapped and labelled, record every field read and
every file whose code reads or computes on table data, and record every repository function the table and game build
runs, every data file it opens and every script it starts. A field or file the measurement finds and the rule does not
classify, or classifies in a class that does not cover it, fails; so does a listed file nothing measured touches. They
also check that the engine state never depends on the belief tables. The nightly subset measures the initialisation,
the encoder and the build; tracing the step itself takes minutes and several GB, so
`tests/test_table_gate_full.py` (`TableGateRuleStepTests`, CPU, no compile) measures it and requires every fold-read
field and step file to be read there.

`python -m gpu_engine.table_gate_world triggers BASE HEAD` lists the changed paths of class step or source. It reads
paths, not values: a value-only change that reaches a fold-read field without touching a classified path (for example
another simulator checkout, or a data file that a classified file newly reads) is not flagged by it. For such a change,
the author applies the field classification: if a fold-read field's values can change, the full gate is required.

## Proof that it can fail

Each form is tested against deliberate changes in the second bundle only: one K1 prior lane, one pool-mask bit, one
calculator class-table entry and one category vocabulary row (encoder-only check), and one belief fact-mask bit read by
the fold (full gate). Each must report differing bytes in the channel that reads it. The comparator is also tested
directly: one flipped byte in each of the 29 fields the `complete` profile admits is found in its channel, counted once
and located; 0.0 against -0.0 is a difference. `gpu_engine/table_gate_mutations.py` breaks each check on a copy of the
source and requires the named test to fail by assertion, judged from the test results.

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
