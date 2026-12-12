"""Authored fixtures for the reply trainer, export and serving tests.

A tiny digest-bound v5 checkpoint, a fit-capable (prepared-purpose,
calculator-off) store built through the dataset layer's own publisher,
verifier and materializer, and a source archive of this tree in the
launcher's layout. No private data or real replays are used.
"""
import hashlib
from pathlib import Path

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_data as data, v5_reply_store as store
from gpu_engine import v5_reply_prepare as prep

VOCAB = 16
NON_FIT_EXCLUDED = ('excluded', 'retired', 'unused')
_SOURCE_ARCHIVE = []


def config():
    from pokezero import v5_contract as contract
    from pokezero.v5_model import V5ModelConfig
    return V5ModelConfig(VOCAB, 'b' * 64, contract.LabelVocabulary('a' * 64, ('surf',), (('blissey', 3),)),
                         width=8, layers=1, attention_heads=2, expert_width=12, value_hidden=(8, 8))


def checkpoint_payload(seed=19):
    import torch
    from pokezero import v5_contract as contract
    from pokezero.posterior_law_flag import run_declaration, write_declaration
    from pokezero.v5_model import build_v5_model
    from gpu_engine import v5_model
    torch.manual_seed(seed)
    cfg = config()
    base = build_v5_model(cfg, enable_v5=True).eval()
    metadata = dict(schema=v5_model.CHECKPOINT_SCHEMA, training_schema=contract.TRAINING_CONTRACT_SCHEMA,
                    observation_schema=contract.OBSERVATION_SCHEMA_VERSION_V5, model=cfg.metadata(),
                    source_contract=contract.contract_descriptor(),
                    source_contract_sha256=v5_model._sha(contract.contract_descriptor()),
                    category_vocabulary_sha256=cfg.category_vocabulary_sha256,
                    label_vocabulary_sha256=cfg.label_vocabulary.sha256, self_moves=True)
    write_declaration(metadata, 3, run_declaration(3)[1])
    return base, dict(metadata=metadata, metadata_sha256=v5_model._sha(metadata), state_dict=base.state_dict())


def write_checkpoint(directory, seed=19):
    import torch
    base, payload = checkpoint_payload(seed)
    path = Path(directory)/f'base-{seed}.pt'
    torch.save(payload, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), base, payload


# The fixture inventory contains archive games, so its declaration binds a replay environment (B5: a new
# fit-capable manifest for archive games requires one). Shape-valid placeholder values.
REPLAY_ENVIRONMENT = dict(bridge={name: '1'*64 for name in c.BRIDGE_MODULES}, showdown_compiled_tree_sha256='2'*64,
                          showdown_compiled_files=500, dependency_set_sha256='4'*64, dependency_files=12,
                          python_set_source_sha256='6'*64, python_set_source_files=2, set_universe_sha256='8'*64,
                          dex_sha256='9'*64, node_version='v22.22.2')


def binding(checkpoint_sha256):
    from pokezero.posterior_law_flag import run_declaration
    cfg = config()
    return dict(schema=c.VIEW_SCHEMA, view='b', source_archive_sha256='3'*64,
        resources=dict(source_sha256='a'*64, dex_sha256='b'*64, encoder_binding='d'*64, adapter_binding='e'*64,
                       reconstruction_sha256='c'*64, replay_environment=REPLAY_ENVIRONMENT),
        checkpoint_sha256=checkpoint_sha256, category_vocabulary_sha256=cfg.category_vocabulary_sha256,
        category_vocab_size=VOCAB, label_vocabulary_sha256=cfg.label_vocabulary.sha256, self_moves=True,
        set_posterior_law=3, law_sha256=run_declaration(3)[1], law_prior_sha256='7'*64,
        law_evidence='protocol-root-peer', gender_blind=True, bench_order='reconstructed-request',
        calculator=None, preparation=None, fitting_population=c.FITTING_POPULATION, censors=list(c.CENSORS))


# (origin, role, rows, rating). The retired game is declared but never materialized,
# as in a registered store; a hold-out game makes a mixed inventory a fit refuses.
DEFAULT_GAMES = (('human', 'train', 12, 1300.), ('human', 'train', 10, 0.), ('fp', 'train', 9, 0.),
                 ('human', 'validation', 8, 1600.), ('fp', 'validation', 7, 0.), ('human', 'retired', 0, 900.))
HOLDOUT_GAME = ('human', 'holdout', 6, 900.)


def declaration(view, games=DEFAULT_GAMES):
    entries, clusters = [], []
    for i, (origin, role, _, _) in enumerate(games):
        native = f'game-{i}'
        name = c.game_identity(origin, native)
        entry = dict(ordinal=i, origin=origin, native_id=native, game_id=name, source_index=100 + i,
                     source_sha256=hashlib.sha256(b'source-%d' % i).hexdigest(),
                     input_sha256=hashlib.sha256(b'input-%d' % i).hexdigest(), imputations=1, role=role,
                     canonical_sha256=None, trajectory_sha256=None, seed=None, split_group=name)
        if origin == 'human':
            entry['canonical_sha256'] = hashlib.sha256(b'canonical-%d' % i).hexdigest()
        else:
            seeds = [[1000 + i, 2000 + i]]; group = 'seed:' + c.sha(seeds)
            entry.update(seed=seeds[0], split_group=group, trajectory_sha256=c.sha(['trajectory', i]))
            clusters.append(dict(id=group, seeds=seeds, members=[name]))
        entries.append(entry)
    doc = dict(schema=c.SCHEMA, binding=view, purpose='prepared', roles=list(c.ROLES), clusters=clusters, games=entries)
    raw = c.canonical(doc)
    return data.Dataset(raw, hashlib.sha256(raw).hexdigest(), view)


def rows(dataset, ordinal, n, rating, *, seed):
    """Legal, internally consistent rows exercising full, forced, locked and all partial classes."""
    from pokezero.v5_model import TOKEN_ROLES
    doc = dataset.read(); view = doc['binding']; game = doc['games'][ordinal]
    rng = np.random.default_rng(seed)
    out = {key: np.zeros((n,) + shape, dtype) for key, (shape, dtype) in c.row_layout(view).items()}
    out['categorical_ids'][:] = rng.integers(1, VOCAB, size=out['categorical_ids'].shape)
    out['categorical_ids'][:, 17:22, 3] = np.arange(1, 6)        # positional switch action ids
    out['numeric_features'][:] = rng.normal(scale=.3, size=out['numeric_features'].shape)
    out['numeric_features'][:, :23, 34:36] = 0
    out['token_type_ids'][:] = TOKEN_ROLES
    out['attention_mask'][:] = True
    out['switch_targets'][:] = np.arange(1, 6)
    fp = game['origin'] == 'fp'
    for i in range(n):
        kind = i % 6
        legal = np.zeros(9, bool)
        if kind == 1:            # forced replacement
            legal[4 + rng.choice(5, size=2, replace=False)] = True
        elif kind == 2:          # locked move, switches available
            legal[0] = True; legal[4:6] = True
        else:
            legal[:4] = rng.random(4) < .8; legal[0] = True; legal[4:] = rng.random(5) < .6
        out['legal_action_mask'][i] = legal
        out['forced'][i] = kind == 1; out['kind'][i] = int(kind == 1)
        out['locked'][i] = kind != 1 and legal[:4].sum() == 1
        choices = np.flatnonzero(legal)
        out['label'][i] = choices[rng.integers(len(choices))]
    if not fp and n >= 6:
        for j, name in zip((3, 4, 5), c.PARTIAL_CENSORS):      # each partial class once
            out['censor'][j] = c.CENSORS.index(name); out['label'][j] = -1
    out['turn'][:] = 1 + np.arange(n) * 3
    out['seat'][:] = np.arange(n) % 2
    out['decision'][:] = np.arange(n)
    out['replay'][:] = game['source_index']
    out['game'][:] = ordinal
    out['rating'][:] = rating
    out['opponent_type'][:] = 5 if fp else (1 if rating <= 0 else 2 if rating < 1200 else 3 if rating < 1500 else 4)
    for i in range(n):
        out['row_id'][i] = np.frombuffer(c.row_id(game['game_id'], out['seat'][i], out['decision'][i], 0), np.uint8)
    return out


def census(values):
    partial = np.isin(values['censor'], [c.CENSORS.index(k) for k in c.PARTIAL_CENSORS])
    n = len(partial)
    return dict(attempted=n, encoded=n, discarded=0, filtered=0, fitting=n, full=n-int(partial.sum()),
                partial=int(partial.sum()), causes={}, count_known=True)


def build_store(directory, checkpoint_sha256, games=DEFAULT_GAMES):
    """A fit-capable calculator-off store; returns its pins and expected binding."""
    directory = Path(directory)
    view = binding(checkpoint_sha256)
    dataset = declaration(view, games)
    build = directory/'build'
    for ordinal, (_, role, n, rating) in enumerate(games):
        values = rows(dataset, ordinal, n, rating, seed=ordinal)
        execution = dict(schema='pokezero.reply.prepared-source.v1', source_archive_sha256=view['source_archive_sha256'],
                         resources_sha256=c.sha(view['resources']), target=None,
                         inputs_sha256=data.array_digest(values), outputs_sha256=data.array_digest(values))
        token = None
        if data.fp_annotated(dataset._declared, dataset._declared['games'][ordinal]):
            # test-only stand-in for prepare_archive_batch's verified child result and its request annotation
            columns = prep.annotation_columns(['ow00000' if label >= 4 else 'om00000' for label in values['label']])
            execution['annotations'] = prep._annotation(columns, values)
            token = object(); prep._VERIFIED_RESULTS[token] = {
                ordinal: prep.result_digest(ordinal, dataset._declared['games'][ordinal]['game_id'], values, columns)}
        try:
            prepared = prep._seal(values, dataset=dataset, ordinal=ordinal, census=census(values),
                                  status='excluded' if role in NON_FIT_EXCLUDED else 'accepted', execution=execution,
                                  verified=token)
        finally:
            prep._VERIFIED_RESULTS.pop(token, None)
        data.save_prepared(build, prepared, dataset=dataset)
    manifest_sha256 = data.publish_manifest(build, dataset=dataset)
    store_sha256 = store.materialize(build/'manifest.json', directory/'store', dataset=dataset,
                                     manifest_sha256=manifest_sha256)
    return dict(store=directory/'store', store_sha256=store_sha256, dataset_sha256=dataset.sha256,
                manifest_sha256=manifest_sha256, expected_binding=view, dataset=dataset)


def source_archive():
    """(path, sha256) of a gzipped tar of this tree's Python sources, paths relative to its root.

    Built once per process, like the launcher's archive of the committed tree.
    """
    if not _SOURCE_ARCHIVE:
        import atexit
        import shutil
        import tarfile
        import tempfile
        from gpu_engine.v5_reply_worker import tree_root
        root = tree_root()
        directory = Path(tempfile.mkdtemp(prefix='reply-source-'))
        atexit.register(shutil.rmtree, directory, True)
        path = directory/'source.tgz'
        with tarfile.open(path, 'w:gz', compresslevel=1) as archive:
            for top in ('gpu_engine', 'src', 'tests'):
                for file in sorted((root/top).rglob('*.py')):
                    if '__pycache__' not in file.parts:
                        archive.add(file, arcname=file.relative_to(root).as_posix(), recursive=False)
        _SOURCE_ARCHIVE.append((path, hashlib.sha256(path.read_bytes()).hexdigest()))
    return _SOURCE_ARCHIVE[0]


def train_kwargs(env, checkpoint, checkpoint_sha256, out, **overrides):
    archive, archive_sha256 = source_archive()
    kw = dict(store=env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
              manifest_sha256=env['manifest_sha256'], expected_binding=env['expected_binding'],
              checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256, arm_name='U-v5', mode='diagnostic',
              out=out, resume=False, expected_target=None, qualification=None, qualification_sha256=None,
              diagnostic_overrides=dict(epochs=3, batch_size=4, validate_every=4), device='cpu', threads=1,
              checkpoint_every=2, stop_after=None, source_archive=archive, source_archive_sha256=archive_sha256)
    kw.update(overrides)
    return kw
