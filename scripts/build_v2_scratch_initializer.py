"""Build the scratch initializer a declared V2 run starts from.

The fused learner (`gpu_engine.v2_fused`) starts a fresh run from `--reference-run`: a run root whose journal holds one
iteration -1 SNAPSHOT of untrained weights. This tool writes that run root, deterministically, from:

- the run's own declaration (path and SHA-256): it fixes the model shape, which must be one of `v5_run.RUN_SHAPES`,
  and the category vocabulary size;
- the run's runtime document (path and SHA-256): it supplies the category vocabulary the declaration is checked
  against;
- the declared arm (for example B0) and an explicit uint32 weight seed;
- the producer source: a commit label and the source archive (path and SHA-256) the executing code must match.

The weights are drawn on the CPU under the seed with the model constructor the trainer uses, then loaded into a fresh
V2 runtime and written as `artifacts/train-initial.pt`. The tool then reads the run root back through the same checks
the learner applies at start-up (the original initializer proof and the fused start-up configuration) and writes
`result.json` beside it. `result.json` names the checkpoint SHA-256 that the learner binds: the initial snapshot's
`checkpoint_sha256`, which is also the anchor `--learner-token-backward <mode> <sha256>` takes.

In the same controlled software environment (the same source, interpreter and installed packages), two builds from the
same inputs produce the same checkpoint bytes and the same actor archive bytes. Only the actor archive's file name (a
fresh UUID) and the journal's wall-clock times differ between builds.

The declaration must name the runtime's constructor pool. A training declaration whose pool_sha256 is a material
plan's digest (the fused worker's segmented route) is refused: such a run registers a separate initializer
declaration with identical model, loss and train blocks, and builds from that.

Producer source. The tool makes one claim, and checks it fully: the files this process imported equal the supplied
archive. The archive is read once, and that byte snapshot is hashed against the declared SHA-256 and parsed. Its
member paths must be canonical and relative, and no name may repeat. Under the compared roots only regular files and
directories are allowed. The executing trees are resolved from the imported modules (pokezero, gpu_engine) and this
builder's own file, and must contain no symlinked file or directory. Every .py file under src/pokezero/ and
gpu_engine/, plus this builder, must then equal the archive's copy, as an exact file set. The commit is a label
declared by the caller (`commit_declared`). Tying it to the archive is the job of the guarded launcher's receipt. NOT
covered: non-.py data files, the contents of modules already imported, the Python interpreter and the installed
packages. This is not a full environment attestation.

`result.json` is an ordinary file: the tool records what produced it but cannot attest itself. A registered run binds
the result through the receipt of the guarded job that produced it.

    python scripts/build_v2_scratch_initializer.py --declaration plan.json --declaration-sha256 <sha256> \\
        --runtime runtime.json --runtime-sha256 <sha256> --arm B0 --seed 2000000000 \\
        --source-commit <40 hex> --source-archive source.tgz --source-archive-sha256 <sha256> --out /fresh/run/root
"""

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import posixpath
import re
import stat
import sys
import tarfile

RESULT_SCHEMA = 'pokezero.v2_scratch_initializer.v3'
CHECKPOINT = 'artifacts/train-initial.pt'
SOURCE_PACKAGES = ('src/pokezero', 'gpu_engine')
SHAPE_NAMES = ('width', 'layers', 'attention_heads', 'expert_width')
BUILDER = 'scripts/build_v2_scratch_initializer.py'
SOURCE_NOT_COVERED = ('non-.py data files, the contents of modules already imported, the Python interpreter and the '
                      'installed packages')


def _sha256_hex(value, what):
    if type(value) is not str or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{what} must be 64 lowercase hex')
    return value


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _refuse_repeated(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('registered document repeats a JSON member')
    return dict(pairs)


def registered_document(path, sha256, what):
    """One of the builder's two registered inputs: its bytes must hash to sha256 and decode strictly (a repeated JSON
    member is refused, not silently overwritten) to an object."""
    _sha256_hex(sha256, f'{what} SHA-256')
    if type(path) is not str or not Path(path).is_absolute():
        raise ValueError(f'explicit absolute {what} path required')
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha256:
        raise ValueError(f'{what} digest differs')
    document = json.loads(blob, object_pairs_hook=_refuse_repeated)
    if type(document) is not dict:
        raise ValueError(f'{what} must be a JSON object')
    return document


def _imported_sources():
    """The trees this process actually imported, keyed by their archive prefix, and this builder's own file."""
    import gpu_engine
    import pokezero
    return ({'src/pokezero': Path(pokezero.__file__).parent, 'gpu_engine': Path(gpu_engine.__file__).parent},
            Path(__file__))


def _compared(name):
    return name == BUILDER or any(name.startswith(prefix + '/') for prefix in SOURCE_PACKAGES)


def _archived_sources(blob):
    """{member name: sha256} of the compared .py members of one archive byte snapshot, after the structural checks."""
    archived, seen = {}, set()
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:*') as bundle:
        for member in bundle.getmembers():
            stored = member.name
            name = stored[:-1] if member.isdir() and stored.endswith('/') else stored
            if (not name or '\\' in name or name.startswith('/') or '..' in name.split('/')
                    or posixpath.normpath(name) != name):
                raise ValueError(f'producer source archive member path is not canonical: {stored!r}')
            if name in seen:
                raise ValueError(f'producer source archive repeats a member: {name!r}')
            seen.add(name)
            under = _compared(name) or name in SOURCE_PACKAGES or any(p.startswith(name + '/') for p in (*SOURCE_PACKAGES, BUILDER))
            if under and not (member.isreg() or member.isdir()):
                raise ValueError(f'producer source archive member is not a regular file or directory: {name!r}')
            if member.isreg() and _compared(name) and name.endswith('.py'):
                archived[name] = hashlib.sha256(bundle.extractfile(member).read()).hexdigest()
    return archived


def _refuse_unreadable(error):
    raise ValueError(f'imported package tree could not be enumerated: {error}')


def _executing_sources(roots, builder):
    """{archive name: sha256} of every .py file in the imported trees and the builder. Every directory is traversed,
    cache directories included; an enumeration failure and any symlink are refused."""
    executing = {}
    for prefix, root in roots.items():
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f'imported package root is not a plain directory: {prefix}')
        for directory, subdirectories, files in os.walk(root, onerror=_refuse_unreadable, followlinks=False):
            for entry in (*subdirectories, *files):
                if (Path(directory) / entry).is_symlink():
                    raise ValueError(f'imported package tree holds a symlink: {prefix}')
            for entry in files:
                path = Path(directory) / entry
                if entry.endswith('.py'):
                    if not stat.S_ISREG(path.lstat().st_mode):
                        raise ValueError(f'imported package file is not a regular file: {prefix}')
                    executing[f'{prefix}/{path.relative_to(root).as_posix()}'] = _file_sha256(path)
    if builder.is_symlink() or not stat.S_ISREG(builder.lstat().st_mode):
        raise ValueError('the builder file is not a regular file')
    executing[BUILDER] = _file_sha256(builder)
    return executing


def verify_source(*, archive, archive_sha256):
    """The files this process imported (the pokezero and gpu_engine trees and this builder) equal the supplied archive.
    Returns the number of files compared."""
    _sha256_hex(archive_sha256, 'producer source archive SHA-256')
    if type(archive) is not str or not Path(archive).is_absolute():
        raise ValueError('explicit absolute producer source archive path required')
    blob = Path(archive).read_bytes()   # one snapshot: hashed and parsed from the same bytes
    if hashlib.sha256(blob).hexdigest() != archive_sha256:
        raise ValueError('producer source archive digest differs')
    archived = _archived_sources(blob)
    executing = _executing_sources(*_imported_sources())
    if not archived or archived != executing:
        raise ValueError('executing source differs from the producer source archive')
    return len(executing)


def _commit_label(commit):
    if type(commit) is not str or re.fullmatch('[0-9a-f]{40}', commit) is None:
        raise ValueError('producer source commit label must be 40 lowercase hex')
    return commit


def declared_plan(*, declaration, declaration_sha256, runtime, runtime_sha256, arm):
    """The declared Plan, checked against the runtime's category vocabulary. Reads JSON only; allocates no model.
    Returns (plan, declaration document, runtime document)."""
    from pokezero import v5_worker
    if type(arm) is not str:
        raise ValueError('explicit str arm required')
    document = registered_document(declaration, declaration_sha256, 'declaration')
    runtime_document = registered_document(runtime, runtime_sha256, 'runtime')
    pool = runtime_document.get('constructor_pool')
    if type(pool) is not dict or document.get('pool_sha256') != pool.get('sha256'):
        raise ValueError('the initializer declaration must name the runtime constructor pool; a segmented training '
                         'declaration (material plan) needs its own initializer declaration with identical '
                         'model, loss and train blocks')
    # The initializer needs no game material, so the constructor pool file is not read; its digest is still bound.
    profile, _, _, category = v5_worker._runtime_metadata(
        runtime_document, expected_pool_sha256=document['pool_sha256'], verify_pool_file=False)
    plan = v5_worker._declared_plan(document, profile, arm, category)
    # The worker's equality between the runtime and the plan (v5_worker.load_inputs), before any weights or output:
    # the runtime's set source and mechanics revision are exactly the plan's.
    from pokezero import set_source as declared_source, mechanics_revision as declared_mechanics
    declared_source.require_equal(declared_source.runtime_declaration(runtime_document)[0], plan.set_source,
                                  context='scratch initializer runtime')
    declared_mechanics.require_equal(declared_mechanics.read_declaration(runtime_document, context='runtime'),
                                     plan.mechanics_revision, context='scratch initializer runtime')
    return plan, document, runtime_document


def build(*, declaration, declaration_sha256, runtime, runtime_sha256, arm=None, seed, source_commit, source_archive,
          source_archive_sha256, out):
    from gpu_engine.v2_bench_trainer import configurations
    from pokezero import checkpoint_self_moves, v2_trainer, v5_run, v5_training
    from pokezero.v5_model import build_v5_model
    v5_run._seed(seed)
    commit = _commit_label(source_commit)
    compared = verify_source(archive=source_archive, archive_sha256=source_archive_sha256)
    builder_sha256 = _file_sha256(Path(__file__).resolve())
    out = Path(out)
    plan, _, runtime_document = declared_plan(declaration=declaration, declaration_sha256=declaration_sha256,
                                              runtime=runtime, runtime_sha256=runtime_sha256, arm=arm)
    shape = v5_run.run_shape(plan.model)   # the Plan has already refused any shape outside v5_run.RUN_SHAPES
    # The training launch's admission, applied before any model is built: a declared set source needs its declared
    # mechanics revision (and v2_trainer.create below refuses an undeclarable revision and the unsupported pairing).
    from pokezero import mechanics_revision as declared_mechanics
    declared_mechanics.require_launch(getattr(plan, 'set_source', None), getattr(plan, 'mechanics_revision', None),
                                      context='scratch initializer')
    torch = v5_training._torch()
    with v5_training._rng_scope(torch, 'cpu', seed=seed):
        weights = build_v5_model(plan.model, enable_v5=True)
    # A declared plan's checkpoint and archive declare its set source and mechanics revision. No calculator: the
    # initializer stays pre-layer, and the fused start adds exactly the layer (v2_fused.load_scratch_weights).
    declared = {name: getattr(plan, name) for name in ('set_source', 'mechanics_revision')
                if getattr(plan, name, None) is not None}
    trainer = v2_trainer.create(plan.model, plan.loss, plan.train, enable_v5=True, device='cpu',
                                self_moves=plan.self_moves, **declared)
    trainer.model.load_state_dict(weights.state_dict(), strict=True)
    del weights
    store = v5_run.Store(out, plan)   # refuses a non-empty run root (FileExistsError) before anything is written
    path = store.path / CHECKPOINT
    path.parent.mkdir()
    # A declared initializer is saved against the ADMITTED PLAN's set source and mechanics revision and its explicit
    # pre-layer state (no law, no calculator), derived here from the plan, never read back from the runtime. The
    # plan's full declaration (law and commitment) stays in the run's manifest and journal; the export below admits
    # the missing layers only through the store's own proof.
    saved = {} if not declared else dict(run_declaration=(plan.set_source, plan.mechanics_revision, None, None))
    receipt = v2_trainer.save_checkpoint(path, trainer, **saved)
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
    result = dict(
        schema=RESULT_SCHEMA,
        producer=dict(commit_declared=commit, source_archive_sha256=source_archive_sha256, builder_sha256=builder_sha256,
                      compared_files=compared, not_covered=SOURCE_NOT_COVERED),
        inputs=dict(declaration_file_sha256=declaration_sha256, runtime_file_sha256=runtime_sha256,
                    store_declaration_sha256=store.events[0]['payload']['declaration_sha256'],
                    runtime_declared_source_commit=runtime_document['source_commit']),
        seed=seed, arm=plan.model.arm + str(plan.model.replicate), shape=dict(zip(SHAPE_NAMES, shape)),
        category_vocab_size=plan.model.category_vocab_size, model_sha256=v5_run._sha(plan.model.metadata()),
        checkpoint_sha256=snapshot.checkpoint_sha256, archive_sha256=snapshot.archive_sha256, snapshot=asdict(snapshot))
    (store.path / 'result.json').write_text(v5_run._json(result) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--declaration', required=True, help="the initializer declaration (Plan manifest) JSON")
    parser.add_argument('--declaration-sha256', required=True)
    parser.add_argument('--runtime', required=True, help="the run's runtime document JSON")
    parser.add_argument('--runtime-sha256', required=True)
    parser.add_argument('--arm', required=True, help='declared plan arm, for example B0')
    parser.add_argument('--seed', type=int, required=True, help='explicit uint32 weight seed')
    parser.add_argument('--source-commit', required=True, help='the producer source commit, recorded as a declared label')
    parser.add_argument('--source-archive', required=True,
                        help='the producer source archive (src/pokezero, gpu_engine and scripts/build_v2_scratch_initializer.py)')
    parser.add_argument('--source-archive-sha256', required=True)
    parser.add_argument('--out', required=True, help='fresh run root to write')
    args = parser.parse_args(argv)
    result = build(declaration=str(Path(args.declaration).resolve()), declaration_sha256=args.declaration_sha256,
                   runtime=str(Path(args.runtime).resolve()), runtime_sha256=args.runtime_sha256, arm=args.arm,
                   seed=args.seed, source_commit=args.source_commit, source_archive=str(Path(args.source_archive).resolve()),
                   source_archive_sha256=args.source_archive_sha256, out=args.out)
    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write('\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
