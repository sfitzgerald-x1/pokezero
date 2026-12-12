# The table identity gate

A change that rebuilds the tables the encoder, the belief and the calculator read (a new layout, a version axis, a lane
map) must leave every model input of an existing game exactly as it was. The gate checks this byte for byte on recorded
decision states of the pinned format: categorical ids, numeric features, the other encoder outputs, the v5 calculator
features, and the v5 actor's policy logits, value and value logits.

Code: `gpu_engine/table_gate.py` (recording, encoding, comparison), `gpu_engine/table_gate_world.py` (the games, the
production bundle and a command line).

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

`compare` prints states compared, bytes compared and differing bytes per channel, the first differences located by game,
step, seat and position, and exits 1 on any difference. Quote those numbers in the change's description.

**Full gate** (`tests/test_table_gate_full.py`): replays the games through the public engine step under both table
bundles, so the tables the belief fold reads inside the step (the fact masks, the pool mask, the law's tables) are
covered too. The step's CPU compile needs far more memory than a CPU test machine has, so it runs on an accelerator.

## When the full gate is required

`python -m gpu_engine.table_gate_world triggers BASE HEAD` lists the changed files that require it: those in
`table_gate.FULL_GATE_STEP_FILES` (the engine step's public hooks and belief fold) and `table_gate.FULL_GATE_SOURCE_FILES`
(what the belief tables and the constructed games are built from). `table_gate.FOLD_TABLE_FIELDS` names the belief-table
fields the step reads; a change to their values needs the full gate as well. Every other table change is covered by the
encoder-only check.

## Proof that it can fail

Each form is tested against deliberate changes in the second bundle only: one K1 prior lane, one pool-mask bit, one
calculator class-table entry and one category vocabulary row (encoder-only check), and one belief fact-mask bit read by
the fold (full gate). Each must report differing bytes in the channel that reads it.

## Regenerating the fixture

The fixture's header records what produced it: source and Showdown commits, table digests, every seed and the command:

```sh
POKEZERO_TABLE_GATE_FIXTURE_OUT=states.npz python -m unittest \
  tests.test_table_gate_full.TableGateFullTests.test_stored_fixture_is_these_states
```

A new fixture changes `PINNED_OBSERVATION_SHA256` in `tests/test_table_gate.py`.
