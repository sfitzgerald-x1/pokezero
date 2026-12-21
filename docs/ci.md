# CI policy

`premerge` is the single merge gate. On a ready pull request, it requires all eight core lanes and hygiene to pass on the proposed merge result. Its budget is **15 minutes of wall time**, including queueing. Each core lane has a **20-minute timeout**. Split existing work or move eligible tests to nightly if a lane approaches the cap. Keep the cap at 20 minutes.

| Lane | Coverage |
| --- | --- |
| `turn` | Engine state, transitions, move execution, chance, and turn order |
| `collect` | V2 collection, actor banks, device rollout, and model integration |
| `encode` | Device observations, trackers, public hooks, batched transitions, and self-move encoding |
| `encode-parity` | Observation parity at the Showdown boundary |
| `search` | DepthN live search, pricing, reductions, and hedging |
| `oracle` | Showdown-backed accuracy and ability identity checks |
| `learn` | V2 optimizer identity, checkpoint/resume, actor export, distributed layout, and the certified transition program guard |
| `serve` | DepthN server and legal fallback, Showdown and Foul Play adapters, and battle progress |
| `hygiene` | Python syntax floor, credential scanning, and the CI allowlist |

## Where tests belong

- **Premerge** runs fast, deterministic guards for the live path. Eligible surfaces are V2 collection, learning and encoding, DepthN search and serving, and the Showdown and Foul Play adapters. Keep the approved workflow and lane list in [the allowlist](../.github/ci-premerge-allowlist.json). A new PR workflow or lane requires a deliberate policy change with the allowlist updated in the same PR.
- **Nightly** is the default for new tests. Put slow or compile-heavy checks, memory checks, real wall-clock budgets, citation or source-line checks, artifact or report consistency, and historical certification here when they still provide value. Nightly tier shards have a **150-minute timeout** and DepthN light has 25 minutes. Split a shard or move tests when one nears its cap; do not raise it. The CPU component light tier packs its shards by measured module seconds (tests/gpu_component_light_weights.json, run_gpu_component_shard.py --weights); when new modules are added, re-measure and regenerate that table or raise the shard count, as tests/test_gpu_component_shards.py requires. Memory-report artifacts are kept for 14 days.
- **Manual** covers affected native build and differential qualification, heavy environment-specific tests, and extended qualification for a scored bind. Before an S0, 100M, or scored screen bind, run extended against the exact source commit. This gate keeps the public-world regression that escaped in #1967.

Set `BIND_COMMIT` to the exact bind commit and dispatch the extended tier.

```sh
gh workflow run gpu-engine-components-extended.yml --repo sfitzgerald-x1/pokezero --ref main -f source="$BIND_COMMIT"
```

## Nightly on an unchanged commit

A scheduled nightly does not re-test a commit that already had a nightly (that saves about 1,300 runner-minutes a night), but it repeats that nightly's outcome. Each tested run leaves a small cache marker keyed `nightly-outcome-<sha>-<run id>-<attempt>-passed` or `-failed`. `mark-tested` writes `passed` only when every job it needs succeeded. `mark-failed` writes `failed` when any of them failed, was cancelled or was skipped, or when the run was cancelled. A key is never written twice. A scheduled night looks the commit up by prefix and reads the most recently created marker:

- `passed`: the test jobs are skipped and the night is green;
- `failed`: the test jobs are skipped and `last-nightly-failed` turns the night red; its summary names the run that recorded the failure;
- no marker (a new commit, or an evicted marker): everything runs.

Manual dispatch and **Re-run all jobs** (`run_attempt` > 1) always run everything, and their outcome becomes the newest marker. So a passing re-run on a red commit makes later nights green, and a failing one makes them red. **Re-run failed jobs** on a red replay night re-runs only `last-nightly-failed` and stays red. Use **Re-run all jobs** or dispatch.

## Adding a test

1. Put it in a nightly suite. GPU component and DepthN suites discover matching modules. Add other modules to the named nightly job selection.
2. Promote a test to an existing premerge lane only when it is fast on a hosted runner, deterministic under contention, and guards one of the live paths above. Use the smallest selector that covers the behavior and keep the lane and total wall time within budget.
3. Run the hygiene guard locally with PyYAML installed if a workflow changes. Run `python -m unittest tests.test_ci_premerge_policy`.

## Why this budget exists

Before the 2026-11-20 prune, the median merge cycle was **207 minutes**. Premerge alone took **84.4 minutes** and postmerge extended took **86.8 minutes**. The lean gate now targets **about 15 minutes**. The first hosted cutover passed in **17m16s** including queueing, and the encode split passed in **15m29s** from first job to aggregate. The merge-cycle target is **10–20 minutes**. Keep correctness checks such as Showdown fidelity and bitwise identity on the affected work while moving slower checks off the merge path.
