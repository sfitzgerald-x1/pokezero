"""V2 milestone actors for the Foul Play panel arms (raw and search), loaded outside the deferred-evaluation job.

`load_v2_factory` is v5_evaluation._factory's CPU path for one committed milestone, without its binding to the
deferred evaluator's launched source commit (the panel records its own source instead): the same pinned Showdown
compiled tree, category vocabulary, public belief source, champion routing contract re-bound to the milestone's
checkpoint/model, and gpu_engine.v5_live_protocol.load_factory, which takes the archive's own encoding declaration
(self_moves), so the actor encodes exactly as the milestone was trained. Greedy, float32, 60 s learner budget, as
the progress panels' raw V2 actor.

Law and calculator archives (the Foul Play matrix, 2026-12-06): the contract and catalog take the set-posterior law the
archive declares (gpu_engine.v5_live_protocol.archive_law, as v5_evaluation._factory does) and load_factory's
take_declaration refuses any (version, law hash) that differs from that catalog's own declaration; on a tree without the live
law path a law archive is refused here, never served on legacy inputs. A v5 calculator archive is loaded as declared (its
forward computes its own calculator features). The spec may pin both (expected_set_posterior_law, expected_v5_calc): a
binding that drifts refuses. The loaded law, calculator and self_moves declarations are returned for the record.

Import loads nothing heavy.
"""
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class LoadedV2:
    request: object
    factory: object
    runtime_versions: dict
    declarations: dict = None   # set_posterior_law (version, law hash), v5_calc (on/off), self_moves, as loaded


def archive_declarations(path):
    """(set_posterior_law version, law sha256, v5 calculator declared, self_moves) from an actor archive's metadata, read
    before its digest check only to choose the catalog; load_factory binds the digest and the law."""
    import numpy as np
    from pokezero.posterior_law_flag import read_declaration
    from pokezero.v5_calc_model import METADATA_KEY
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].tobytes())
    version, law_sha = read_declaration(metadata, context='v5 archive')
    return dict(set_posterior_law=version, set_posterior_law_sha256=law_sha, v5_calc=METADATA_KEY in metadata,
                damage_calc_v1='damage_calc' in metadata, self_moves=bool(metadata.get('self_moves', False)))


def _versions():
    import sys
    import jax
    import numpy as np
    import torch
    return dict(python='.'.join(map(str, sys.version_info[:3])), jax=jax.__version__, numpy=np.__version__,
                torch=torch.__version__, torch_cuda=torch.version.cuda)


def load_v2_factory(spec):
    """spec: dict(dispatch={path, sha256}, runtime={path, sha256}, label_vocabulary_sha256, expected_checkpoint_sha256,
    allow_maybe_trapped_switches, compute_dtype='float32'[, expected_set_posterior_law (None, 2 or 3), expected_v5_calc (bool),
    expected_self_moves (bool)])."""
    import jax
    import torch
    from pokezero import v5_deferred_evaluation as deferred, v5_run as run
    from pokezero.v5_evaluation import Artifact
    from pokezero.v5_phasec import category_binding
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from gpu_engine import v4_encoder, public_belief
    from gpu_engine.v5_live_protocol import load_factory

    if os.environ.get('JAX_PLATFORMS') != 'cpu' or any(d.platform != 'cpu' for d in jax.devices()) or torch.cuda.is_available():
        raise ValueError('the V2 panel actor runs on CPU only')
    request = deferred.read_owned_milestone(Artifact(**spec['dispatch']))
    if request.snapshot.checkpoint_sha256 != spec['expected_checkpoint_sha256']:
        raise ValueError('the dispatch names another checkpoint')
    runtime = Artifact(**spec['runtime']).document()
    versions = _versions()
    if versions != runtime['versions']:
        raise ValueError(f'V2 runtime versions differ: {versions} != {runtime["versions"]}')
    precision = runtime['precision_policy']
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', precision['jax_matmul'])
    torch.set_float32_matmul_precision(precision['torch_matmul'])
    torch.set_num_threads(1)
    show = runtime['showdown']
    script = Path(__file__).resolve().parents[2] / 'gpu_engine' / 'gender_policy.cjs'
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    compiled = json.loads(subprocess.check_output([show['node']['path'], '-e', code, str(script), str(Path(show['root']) / 'dist')], text=True))
    if compiled['sha256'] != show['compiled_tree_sha256']:
        raise ValueError('original compiled Showdown tree differs')
    vocabulary = Artifact(**runtime['category_vocabulary']).document()
    original = ActorContract.champion()
    v = CategoryVocabulary(tuple(vocabulary['tokens']), vocabulary['oov_buckets'], vocabulary['aliases'])
    if _vocab_sha(v) != original.category_vocab_sha256:
        raise ValueError('original categorical row order required')
    source = load_gen3_randbat_source_cached(show['root'])
    if source.metadata.source_hash != original.belief_set_source_hash:
        raise ValueError('original public source differs')
    declared = archive_declarations(request.archive_path)
    for key, field in (('expected_set_posterior_law', 'set_posterior_law'), ('expected_v5_calc', 'v5_calc'), ('expected_self_moves', 'self_moves')):
        if key in spec and spec[key] != declared[field]:
            raise ValueError(f'the archive declares {field}={declared[field]!r}, the binding expects {spec[key]!r}')
    if declared['damage_calc_v1']:
        raise ValueError('a v1 damage-calc archive is not a Foul Play panel actor')
    try:   # workstream P's live law path (law catalogs, take_declaration's law check)
        from gpu_engine.v5_live_protocol import archive_law
    except ImportError:
        archive_law = None
    if archive_law is None and declared['set_posterior_law'] is not None:
        raise ValueError('a set-posterior-law archive needs the live law path (workstream P), absent from this tree')
    law = None if archive_law is None else archive_law(request.archive_path)
    contract = replace(original, checkpoint_sha256=request.snapshot.checkpoint_sha256, model_config_sha256=request.snapshot.model_sha256,
                       set_posterior_law=law)
    from gpu_engine.public_moves import checkout_simulator_revision
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), load_showdown_dex_cached(show['root']), v,
                                         simulator_revision=checkout_simulator_revision(show['root']),checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    factory = load_factory(request.archive_path, catalog=catalog, contract=contract,
                           expected_archive_sha256=request.snapshot.archive_sha256,
                           expected_checkpoint_sha256=request.snapshot.checkpoint_sha256,
                           expected_category_vocabulary_sha256=category_binding(v),
                           expected_label_vocabulary_sha256=spec['label_vocabulary_sha256'],
                           compute_dtype=spec.get('compute_dtype', 'float32'), learner_seconds=60., deterministic=True,
                           enable_v5=True, allow_maybe_trapped_switches=bool(spec['allow_maybe_trapped_switches']))
    if run._sha(factory.config.metadata()) != request.snapshot.model_sha256:
        raise ValueError('exact frozen evaluation model configuration differs')
    if factory.contract.set_posterior_law != declared['set_posterior_law'] or bool(factory.contract.self_moves) != declared['self_moves']:
        raise ValueError('the loaded contract differs from the archive declarations')
    return LoadedV2(request, factory, versions, declarations=dict(declared, self_moves=bool(factory.contract.self_moves)))


def search_factory(factory, *, client, telemetry_path, cell):
    """A search arm's owning factory: the V2 raw factory with a DepthN search client (v5_live_search), per-request mode and
    battle tag carried by the client."""
    from gpu_engine.v5_live_search import search_factory as build
    return build(factory, client=client, telemetry_path=telemetry_path, cell=cell)


def warm_v2(factory, capture, *, decisions=12):
    """Compile the V2 actor's owning encode and forward before its first scored game (v5_live_protocol.prime_evaluation's
    method, on `decisions` captured decisions spread over one owning-wire capture, as depthn_live_panel.warm_actor does for
    the champion): each in a fresh disposable game with no deadline, no choice and no Foul Play. Returns the seconds per
    decision."""
    import math
    import time
    import jax
    from pokezero.phase_d_owning_capture import read_capture
    from gpu_engine.v5_live_protocol import check_factory
    check_factory(factory)
    rows = list(read_capture(capture))
    if type(decisions) is not int or decisions < 1 or len(rows) < decisions:
        raise ValueError(f'a warmup capture with at least {decisions} decisions required')
    rows = rows[::max(1, len(rows) // decisions)][:decisions]
    seconds = []
    with jax.default_matmul_precision('highest'), jax.enable_x64(False):
        for k, row in enumerate(rows):
            actor = factory.create_actor()
            actor.begin_game(battle_id=f'v2-warmup-{os.getpid()}-{k}', owner=row['owner'], seed=k, stream_id=k + 1)
            try:
                actor.accept_owner_stream(battle_id=actor.battle_id, owner=row['owner'], generation=actor.generation,
                                          prefix_sha256=actor.prefix_sha256, lines=tuple(row['lines']))
                snapshot = actor.snapshot_boundary()
                backend = actor._backend
                backend.deadline = math.inf
                started = time.monotonic()
                backend.encode(snapshot)
                jax.block_until_ready(factory.forward(backend.pending[2]))
                seconds.append(time.monotonic() - started)
            finally:
                actor.close_game()
    return seconds
