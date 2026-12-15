"""The raw v5 actor factory the websocket ladder client plays: one committed milestone of a run, loaded on CPU.

``load_raw_factory`` builds the ``OwningActorFactory`` that ``websocket_owning.WebsocketOwningClient`` plays (and that
``websocket_owning.search_factory`` wraps for a search arm). It is the counterpart of
``v2_foulplay_arms.load_v2_factory`` for a milestone named by its run folder and snapshot instead of a deferred-evaluation
dispatch. It checks the runtime versions and precision policy, the mechanics checkout's compiled tree, the category
vocabulary and the belief source, then calls ``gpu_engine.v5_live_protocol.load_factory``.

A declared set source (pokezero.set_source) is read from the archive before anything is built, and only to choose:
the caller states the set source it expects, the runtime must be built on it, the catalog and contract are that set
source's (every table rebuilt from the pin and checked against its lineage), and load_factory refuses an archive
declaring any other. The set source never comes from the environment.

CPU only, by assertion. Import loads nothing heavy.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess


# Declared operation (a set source or a mechanics revision) is refused here, by name, before any artifact is read, until
# part 3 of declared set sources binds this route to independent expectations. Undeclared operation is unchanged, and a
# declared archive or runtime reached with no declaration is refused by the comparisons below (the absent direction).
DECLARED_REFUSED = ('websocket raw actor: declared operation (a set source or mechanics revision) is refused until part '
                    '3 of declared set sources')


def load_raw_factory(run_directory, *, runtime, snapshot, expected_archive_sha256, expected_checkpoint_sha256,
                     expected_set_source=None, expected_mechanics_revision=None, allow_maybe_trapped_switches=False):
    """The greedy float32 raw factory of ``snapshot`` (a ``v5_run.Snapshot`` of the run in ``run_directory``).

    ``runtime`` is the run's runtime document record ``{path, sha256}``. ``expected_archive_sha256`` and
    ``expected_checkpoint_sha256`` must be the snapshot's. ``expected_set_source`` is the declared set source the caller
    plays (None = the default); an archive or runtime built on another is refused, naming both.
    ``expected_mechanics_revision`` likewise (None = the champion's), and the runtime's mechanics checkout must be at the
    contract's Showdown revision."""
    import jax
    import numpy as np
    import torch
    from . import set_source as declared_source, mechanics_revision as declared_mechanics, v5_run as run, v5_worker as worker
    from .v5_evaluation import Artifact
    from .v5_phasec import category_binding
    from .v2_foulplay_arms import _versions
    from .dex import load_showdown_dex_cached
    from .randbat import load_gen3_randbat_source_cached
    from .category_vocab import CategoryVocabulary
    from .live_protocol_actor import ActorContract, _vocab_sha
    from gpu_engine import v4_encoder, public_belief
    from gpu_engine.v5_live_protocol import archive_law, archive_mechanics_revision, archive_set_source, load_factory

    if expected_set_source is not None or expected_mechanics_revision is not None:
        raise ValueError(DECLARED_REFUSED)
    if os.environ.get('JAX_PLATFORMS') != 'cpu' or any(d.platform != 'cpu' for d in jax.devices()) or torch.cuda.is_available():
        raise ValueError('the websocket raw actor runs on CPU only')
    if type(snapshot) is not run.Snapshot:
        raise ValueError('a v5_run.Snapshot is required')
    if type(allow_maybe_trapped_switches) is not bool:
        raise ValueError('explicit bool allow_maybe_trapped_switches required')
    if (snapshot.archive_sha256, snapshot.checkpoint_sha256) != (expected_archive_sha256, expected_checkpoint_sha256):
        raise ValueError('the snapshot names another archive or checkpoint than the caller expects')
    expected_set_source = declared_source.check(expected_set_source, context='websocket raw actor')
    expected_mechanics_revision = declared_mechanics.check(expected_mechanics_revision, context='websocket raw actor')
    root = Path(run_directory).resolve()
    archive = (root / snapshot.archive).resolve()
    if not archive.is_relative_to(root) or not archive.is_file() or run._file_sha(archive) != expected_archive_sha256:
        raise ValueError('the milestone archive is missing, outside its run folder or not the expected bytes')
    # Read only to choose the catalog; load_factory binds the archive's digest and refuses any other set source.
    declared_source.require_equal(archive_set_source(archive), expected_set_source, context='websocket raw actor archive')
    declared_mechanics.require_equal(archive_mechanics_revision(archive), expected_mechanics_revision,
                                     context='websocket raw actor archive')
    document = Artifact(**runtime).document()
    declared_source.require_equal(declared_source.runtime_declaration(document)[0], expected_set_source,
                                  context='websocket raw actor runtime')
    declared_mechanics.require_equal(declared_mechanics.read_declaration(document, context='runtime'),
                                     expected_mechanics_revision, context='websocket raw actor runtime')
    versions = _versions()
    if versions != document['versions']:
        raise ValueError(f'runtime versions differ: {versions} != {document["versions"]}')
    precision = document['precision_policy']
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', precision['jax_matmul'])
    torch.set_float32_matmul_precision(precision['torch_matmul'])
    torch.set_num_threads(1)
    show = document['showdown']
    worker._record(show['node'], json_value=False)
    script = Path(__file__).resolve().parents[2] / 'gpu_engine' / 'gender_policy.cjs'
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    compiled = json.loads(subprocess.check_output([show['node']['path'], '-e', code, str(script), str(Path(show['root']) / 'dist')],
                                                  text=True))
    if compiled['sha256'] != show['compiled_tree_sha256']:
        raise ValueError('original compiled Showdown tree differs')
    vocabulary = Artifact(**document['category_vocabulary']).document()
    original = ActorContract.for_set_source(expected_set_source, expected_mechanics_revision)
    head = subprocess.check_output(['git', '-C', show['root'], 'rev-parse', 'HEAD'], text=True).strip()
    if show['commit'] != original.showdown_revision or head != original.showdown_revision:
        raise ValueError(f"websocket raw actor: the mechanics checkout is at {head} (runtime says {show['commit']}), but "
                         f"the actor is built on mechanics revision {declared_mechanics.describe(expected_mechanics_revision)}")
    # The checkout's derived revision binds the Python replay too (after the runtime's own commit check above).
    from .live_protocol_actor import require_contract_simulator_revision
    require_contract_simulator_revision(original, showdown_root=show['root'], context='websocket_ladder.load_raw_factory')
    v = CategoryVocabulary(tuple(vocabulary['tokens']), vocabulary['oov_buckets'], vocabulary['aliases'])
    if _vocab_sha(v) != original.category_vocab_sha256 or v.size != original.categorical_vocab_size:
        raise ValueError('original categorical row order required')
    if expected_set_source is None:
        source = load_gen3_randbat_source_cached(show['root'])
        if source.metadata.source_hash != original.belief_set_source_hash:
            raise ValueError('original public source differs')
    else:
        source = worker.declared_tables(document, vocabulary).world.source
    with np.load(archive, allow_pickle=False) as opened:   # the label namespace: chosen here, bound by the model digest below
        labels = json.loads(opened['metadata_json'].tobytes())['model']['label_vocabulary_sha256']
    contract = replace(original, checkpoint_sha256=snapshot.checkpoint_sha256, model_config_sha256=snapshot.model_sha256,
                       set_posterior_law=archive_law(archive))
    # The fold replays the contract's own Showdown checkout's protocol stream (load_factory refuses a catalog whose rules
    # are not the contract's revision).
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), load_showdown_dex_cached(show['root']), v,
                                         simulator_revision=contract.showdown_revision,
                                         checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    factory = load_factory(archive, catalog=catalog, contract=contract, expected_archive_sha256=expected_archive_sha256,
                           expected_checkpoint_sha256=expected_checkpoint_sha256,
                           expected_category_vocabulary_sha256=category_binding(v),
                           expected_label_vocabulary_sha256=labels, compute_dtype='float32', learner_seconds=60.,
                           deterministic=True, enable_v5=True,
                           allow_maybe_trapped_switches=allow_maybe_trapped_switches,
                           expected_set_source=expected_set_source,
                           expected_mechanics_revision=expected_mechanics_revision)
    if run._sha(factory.config.metadata()) != snapshot.model_sha256:
        raise ValueError('exact frozen milestone model configuration differs')
    return factory
