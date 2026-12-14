"""Build the scratch initializer a declared V2 run starts from.

The fused learner (`gpu_engine.v2_fused`) starts a fresh run from `--reference-run`: a run root whose journal holds one
iteration -1 SNAPSHOT of untrained weights. This tool writes that run root, deterministically, from:

- the run's own declaration (path and SHA-256): it fixes the model shape, which must be one of `v5_run.RUN_SHAPES`,
  and the category vocabulary size;
- the run's runtime document (path and SHA-256): it supplies the category vocabulary the declaration is checked
  against;
- the declared arm (for example B0) and an explicit uint32 weight seed.

The weights are drawn on the CPU under the seed with the model constructor the trainer uses, then loaded into a fresh
V2 runtime and written as `artifacts/train-initial.pt`. The tool then reads the run root back through the same checks
the learner applies at start-up (the original initializer proof and the fused start-up configuration) and writes
`result.json` beside it. `result.json` names the checkpoint SHA-256 that the learner binds: the initial snapshot's
`checkpoint_sha256`, which is also the anchor `--learner-token-backward <mode> <sha256>` takes.

Two builds from the same inputs produce the same checkpoint bytes and the same actor archive bytes. Only the actor
archive's file name (a fresh UUID) and the journal's wall-clock times differ between builds.

    python -m scripts.build_v2_scratch_initializer --declaration plan.json --declaration-sha256 <sha256> \\
        --runtime runtime.json --runtime-sha256 <sha256> --arm B0 --seed 2000000000 --out /fresh/run/root
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

RESULT_SCHEMA = 'pokezero.v2_scratch_initializer.v1'
CHECKPOINT = 'artifacts/train-initial.pt'


def declared_plan(*, declaration, declaration_sha256, runtime, runtime_sha256, arm):
    """The declared Plan, checked against the runtime's category vocabulary. Reads JSON only; allocates no model."""
    from pokezero import v5_worker
    document = v5_worker._record(dict(path=str(declaration), sha256=declaration_sha256))
    runtime_document = v5_worker._record(dict(path=str(runtime), sha256=runtime_sha256))
    # The initializer needs no game material, so the constructor pool file is not read; its digest is still bound.
    profile, _, _, category = v5_worker._runtime_metadata(
        runtime_document, expected_pool_sha256=document['pool_sha256'], verify_pool_file=False)
    return v5_worker._declared_plan(document, profile, arm, category)


def build(*, declaration, declaration_sha256, runtime, runtime_sha256, arm, seed, out):
    from gpu_engine.v2_bench_trainer import configurations
    from pokezero import checkpoint_self_moves, v2_trainer, v5_run, v5_training
    from pokezero.v5_model import build_v5_model
    v5_run._seed(seed)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('fresh initializer run root required')
    plan = declared_plan(declaration=declaration, declaration_sha256=declaration_sha256, runtime=runtime,
                         runtime_sha256=runtime_sha256, arm=arm)
    shape = v5_run.run_shape(plan.model)   # the Plan has already refused any shape outside v5_run.RUN_SHAPES
    torch = v5_training._torch()
    with v5_training._rng_scope(torch, 'cpu', seed=seed):
        weights = build_v5_model(plan.model, enable_v5=True)
    trainer = v2_trainer.create(plan.model, plan.loss, plan.train, enable_v5=True, device='cpu',
                                self_moves=plan.self_moves)
    trainer.model.load_state_dict(weights.state_dict(), strict=True)
    del weights
    store = v5_run.Store(out, plan)
    path = store.path / CHECKPOINT
    path.parent.mkdir()
    receipt = v2_trainer.save_checkpoint(path, trainer)
    del trainer
    path.chmod(0o444)
    checkpoint = dict(iteration=-1, path=CHECKPOINT, sha256=receipt['sha256'], steps=0, rows=0,
                      **({'encoding_receipt': receipt['encoding_receipt']} if 'encoding_receipt' in receipt else {}))
    store.emit('CHECKPOINT', **checkpoint)
    snapshot = store.snapshot(checkpoint, iteration=-1)
    # Read the root back as the learner does: the original initializer proof, then the fused start-up recipe.
    initializer, proof = checkpoint_self_moves.original_initializer(store.path, snapshot)
    recipe = configurations(path, expected_checkpoint_sha256=snapshot.checkpoint_sha256,
                            expected_self_moves=plan.self_moves, off_provenance=proof,
                            weights_only_initializer=initializer)[:3]
    if recipe != (plan.model, plan.loss, plan.train):
        raise ValueError('initializer fails the fused start-up configuration checks')
    result = dict(schema=RESULT_SCHEMA, declaration_sha256=declaration_sha256, runtime_sha256=runtime_sha256,
                  arm=arm, seed=seed, shape=dict(zip(('width', 'layers', 'attention_heads', 'expert_width'), shape)),
                  category_vocab_size=plan.model.categorical_vocab_size,
                  model_sha256=v5_run._sha(plan.model.metadata()), snapshot=asdict(snapshot),
                  checkpoint_sha256=snapshot.checkpoint_sha256)
    (store.path / 'result.json').write_text(v5_run._json(result) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--declaration', required=True, help="the run's declaration (Plan manifest) JSON")
    parser.add_argument('--declaration-sha256', required=True)
    parser.add_argument('--runtime', required=True, help="the run's runtime document JSON")
    parser.add_argument('--runtime-sha256', required=True)
    parser.add_argument('--arm', required=True, help='declared plan arm, for example B0')
    parser.add_argument('--seed', type=int, required=True, help='explicit uint32 weight seed')
    parser.add_argument('--out', required=True, help='fresh run root to write')
    args = parser.parse_args(argv)
    result = build(declaration=Path(args.declaration).resolve(), declaration_sha256=args.declaration_sha256,
                   runtime=Path(args.runtime).resolve(), runtime_sha256=args.runtime_sha256, arm=args.arm,
                   seed=args.seed, out=args.out)
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
