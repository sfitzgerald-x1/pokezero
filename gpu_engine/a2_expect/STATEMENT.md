# Authoring statement for the witness expectations

Every `*.a2_expect.json` file under this directory was written by hand from two sources only: the December simulator source (commit 24c80eef; each fact cites file and line) and the scenario's own actions. After an expectation was committed, it was checked against the simulator's own per-boundary state, recorded by `gpu_engine/a2_witness_transcript.py`, which reads only the simulator snapshot and its protocol lines.

The author did not read, run or copy any reader of these facts while writing them. That excludes the public-fact readers and their outputs (the wire and device folds, the encoder, the belief and protocol trackers, the fact extraction modules `a2_facts` and the Python parity extraction), the reader-side facts files, and the engine's state.

The Transform facts are covered by this statement. They are on `transform_sleeptalk`, `transform_pressure`, `transform_struggle` and `pin_n3_pressure_sleeptalk_transform`. The copied-slot facts compare the simulator's base move slots with its current move slots (`sim/pokemon.ts:1291-1345`), so Transform itself, a base move rather than a current slot, is never marked as copied.

Commit range on the authoring branch: from 769cec8d (the first expectation files) to the commit that adds this statement. The PP and copied-slot facts for the Transform witnesses were authored in bb9a9f06 and their sleep facts in 2d3dd9e4. In every case the expectation commit precedes the first run that compared any reader with it.
