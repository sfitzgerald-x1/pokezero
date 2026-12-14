# Guard witnesses: how they were made

Each `*.json` scenario in this directory is a mechanical conversion of one recorded source-guard fixture of the December simulator (24c80eef). The conversion keeps the fixture's two teams, the per-turn choices and the state edits made before each choice. The edits are HP, status, stored stats, remaining PP and the confusion or infatuation volatile. The probe applies them identically to the simulator battle and to the engine state, then compares the two states exactly before the turn proceeds (`gpu_engine/effect_probe.py`, "before").

What differs from the recording, and why:

- **Format.** The probe's Custom Game format is used with the same packed teams, so both simulators can run the teams as authored.
- **Chance.** Chance comes from the probe's neutral chance tape (no crit, minimum damage roll, hits, no secondary, and so on), not the recording's seed. A scenario that needs another outcome sets the tape field explicitly.
- **Edits that roll in the recording.** A status set through the simulator's setStatus (which rolls a sleep duration) is written directly, with a stated sleep timer of 3 turns. A confusion added through addVolatile (which rolls a duration) is written with 3 turns. An infatuation is written with the opposing active as its source.
- **Firing step.** `a2_guard.firing_step` is the first owner request after the protocol line of the fixture's last required line. That is the boundary at which the branch's PP consequence is complete.

Every converted scenario is run on both simulators and must be EXACT against the engine, including the exact check after each edit. Its December transcript must also contain the fixture's required protocol lines in order, with the last of them in the firing step's turn. These runs are labelled guard_d_only. The public readers see state that no protocol line explains, so only the D-side S-PP anchors judge them.

No reader code or reader output was read or used to make these scenarios.
