# The evaluation-plan reader

`src/pokezero/evaluation_plan.py` reads an evaluation plan (schema `pokezero.v5.evaluation_plan.v1`). It checks
identity and roster membership only. Whether a plan's values are the registered ones is decided by the plan's freeze
and its execution registration, not by this reader.

- `load(path, expected_sha256)` and `verify(plan_bytes, request, declaration)` return an `EvaluationPlan`: an opaque,
  immutable handle to the verified bytes and their digest. `panels`, `ruleset`, `roster_member` and `document` accept
  only such a handle and parse the plan again from those bytes on every call.
- **Holding a handle is not proof of request admission.** Both functions issue the same type, and `load` checks only
  that the bytes hash to the digest its caller supplies, so a modified plan loads under its own digest. An evaluator
  calls `verify` itself for each request and compares the handle's `sha256` with its independent execution
  registration. `verify` also requires the declaration's run id, evaluation interval and (set source, mechanics
  revision) pair to equal the plan's, and admits only a pair the trainer can launch (both declared, or neither). `load`
  still opens an unfinished template for inspection.
- The request's milestone ownership, snapshot, checkpoint and VOID checks (`v5_deferred_evaluation.read_owned_milestone`)
  are separate prerequisites.
- Schedules follow the trainer's milestone grid (positive multiples of the evaluation interval); a named opponent
  milestone is an earlier milestone of the same run on that grid.
- `panels` returns checked records (`src/pokezero/checked_record.py`): built from the plan's values in a fixed field
  order, each named field reading back as exactly its value, their classes keeping their sealed layout.
- The Foul Play roster is checked for structure and totals only. It does not establish an opponent cadence or a number
  of games.

## What the reader guarantees

Through its public functions, used as documented, every record the reader returns agrees with the verified plan bytes.
Ordinary mistakes are refused or change nothing: a public constant rebound at run time (the module's public names are
documentation; the reader uses private bindings taken at import), a handle copied or pickled, a handle that was only
loaded passed where a verified one is meant.

It does not claim to withstand code in the same process that deliberately replaces methods or descriptors on its
classes or on the checked-record helper's. Protection against scoring a wrong plan is independent of the reader: the
evaluator calls `verify` itself and compares the digest with the execution registration, and the freeze check hashes
the registered bytes with its own code.

Tests: `tests/test_evaluation_plan.py` and `tests/test_checked_record.py`, in the nightly learner-and-adapters-2 lane.
