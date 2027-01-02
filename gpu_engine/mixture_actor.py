"""Actor archives of a run declaring a set-source mixture.

gpu_engine/v5_model.py is a frozen source whose export and load refuse a mixture: a served actor plays one set source.
A cross-meta run still has to hand its weights to its own collector, and to its historical opponents, every round. These
archives have their own schema, so every other loader (serving, evaluation, single-source runs) refuses them, and they
are read only against the producing plan's mixture, mechanics revision, pools and team rows. A specialize collector
can also play its explicitly pinned trunk snapshots after verifying both the checkpoint and archive against that trunk.

An archive also states the runs its weights descend from (``trained_from``), nearest first: a specialized checkpoint has
seen its trunk's teams, which its own declaration does not name.
"""
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from pokezero import mixture_layers as layers
from pokezero import mechanics_revision as mechanics, set_source_mixture as mixtures, v5_contract as contract
from . import v5_model

ARCHIVE_SCHEMA = 'pokezero.gpu_actor.mixture_training.v1'
LAW_SCHEMA = 'pokezero.gpu_actor.mixture_training.v2'
REFUSED_LAYERS = tuple(k for k in layers.FORBIDDEN if k != 'v5_calc')
_FIELDS = dict(actor='RAW_POLICY', view='PUBLIC', auxiliary_heads=False, evaluation=True)


def _plan_mixture(plan, context):
    from pokezero.mixture_runtime import check_plan
    from .mechanics_guard import require_engine_mechanics_revision
    return check_plan(plan, context=context), require_engine_mechanics_revision(plan.mechanics_revision, context=context)


def _schema(plan, derived=False):
    if getattr(plan, 'set_posterior_law', None) is not None:
        return WISE_LAW_SCHEMA if derived else LAW_SCHEMA
    return WISE_SCHEMA if derived else ARCHIVE_SCHEMA


def _check_declaration(metadata, producer, context):
    layers.read_layers(metadata, producer, context)


def _validate(params, config, producer, *, checkpoint=False):
    learned = {}
    if layers.calc_fields(producer):
        from pokezero.mixture_v5_calc import split_unbound_archive
        params, learned = split_unbound_archive(params, config.width)
    if checkpoint:
        v5_model.validate_weights(params, config, include_auxiliary=True)
    else:
        v5_model.validate_weights(params, config)
    return {**{name: params[name] for name in v5_model.shapes(config)}, **learned}


def _digests(params):
    return {name: hashlib.sha256(np.ascontiguousarray(value)).hexdigest() for name, value in params.items()}


def export(checkpoint, out, *, plan, expected_checkpoint_sha256=None, off_provenance=None, trained_from=None,
           parent_checkpoint_sha256=None):
    """The training archive of one of ``plan``'s own checkpoints. The checkpoint's declarations are compared with the
    admitted plan's, never trusted. ``trained_from``: the run's ancestors (``mixture_runtime.ancestor_identity``), [] for a
    run that made its own first weights; None is recorded as not stated. A child also pins its immediate parent's
    checkpoint from the committed fork binding. Returns the metadata with
    ``weights_archive_sha256``."""
    from pokezero import mixture_runtime
    context = 'mixture checkpoint export'
    mixture, revision = _plan_mixture(plan, context)
    identity = mixture_runtime.training_identity(plan)
    mixture_runtime.check_lineage(trained_from, context=context)
    if trained_from:
        contract._binding(parent_checkpoint_sha256)
    elif parent_checkpoint_sha256 is not None:
        raise ValueError(f'{context}: parent checkpoint requires ancestor lineage')
    v5_model._sources()
    import torch
    from pokezero.checkpoint_self_moves import checked_checkpoint, resolve_self_moves
    options = {} if expected_checkpoint_sha256 is None else dict(expected_checkpoint_sha256=expected_checkpoint_sha256)
    if layers.roots(plan):
        contract._binding(expected_checkpoint_sha256)
    checked = checked_checkpoint(checkpoint, **options)
    self_moves = resolve_self_moves(checked, expected_self_moves=bool(plan.self_moves), off_provenance=off_provenance)
    payload = checked.payload
    metadata = payload.get('metadata', {})
    if (metadata.get('schema') != v5_model.CHECKPOINT_SCHEMA
            or payload.get('metadata_sha256') != v5_model._sha(metadata)
            or metadata.get('training_schema') != contract.TRAINING_CONTRACT_SCHEMA
            or metadata.get('observation_schema') != contract.OBSERVATION_SCHEMA_VERSION_V5
            or metadata.get('source_contract_sha256') != v5_model._sha(contract.contract_descriptor())):
        raise ValueError(f'{context}: explicit intact same-source v5 checkpoint required')
    _check_declaration(metadata, plan, context)
    from pokezero.mixture_v5_calc import checkpoint_bundle
    checkpoint_bundle(payload, plan)
    config = v5_model._config(metadata['model'])
    if config != plan.model:
        raise ValueError(f'{context}: the checkpoint model differs from the plan')
    state = payload['state_dict']
    if any(not torch.is_tensor(value) or value.dtype != torch.float32 for value in state.values()):
        raise ValueError(f'{context}: original float32 v5 state_dict required')
    arrays = {name: value.detach().cpu().numpy() for name, value in state.items()}
    params = _validate(arrays, config, plan, checkpoint=True)
    edges = torch.linspace(-1, 1, config.value_bins + 1)
    if not torch.equal(state['value_centers'].cpu(), (edges[:-1] + edges[1:]) / 2):
        raise ValueError(f'{context}: exact original Torch v5 value-bin centers required')
    result = dict(schema=_schema(plan), model=config.metadata(), checkpoint_sha256=checked.sha256,
                  checkpoint_metadata_sha256=payload['metadata_sha256'],
                  source_contract_sha256=metadata['source_contract_sha256'],
                  torch_source_sha256=v5_model.TORCH_SOURCE_SHA256,
                  contract_source_sha256=v5_model.CONTRACT_SOURCE_SHA256, **_FIELDS,
                  training_identity=identity, trained_from=trained_from,
                  parameter_count=sum(value.size for value in params.values()), tensor_sha256=_digests(params))
    if trained_from:
        result['parent_checkpoint_sha256'] = parent_checkpoint_sha256
    if self_moves:
        result['self_moves'] = True
    mixtures.write_declaration(result, mixture)
    mechanics.write_declaration(result, revision)
    result.update(layers.fields(mixture, revision, getattr(plan, 'set_posterior_law', None)))
    result.update(layers.calc_fields(plan))
    return _write(out, result, params)


def _write(out, result, params):
    buffer = io.BytesIO()
    # Training actors are immediately verified and loaded by every rank.
    # Store their float32 arrays directly. Keep derived exports compressed.
    save = np.savez if result['schema'] == LAW_SCHEMA and 'mixture_calc' in result else np.savez_compressed
    save(buffer, metadata_json=np.frombuffer(
        json.dumps(result, sort_keys=True, allow_nan=False).encode(), np.uint8), **params)
    blob = buffer.getvalue()
    with Path(out).open('xb') as stream:
        stream.write(blob)
    return dict(result, weights_archive_sha256=hashlib.sha256(blob).hexdigest())


def load(path, *, plan, expected_archive_sha256, expected_checkpoint_sha256, inherited=()):
    """(JAX parameters, model config, metadata) of an archive of this plan's own run, or a refusal. ``inherited``: the
    ancestors (``mixture_runtime.ancestor_identity``) whose archives a cooldown child also plays; no other reader states
    any."""
    from pokezero import mixture_runtime
    context = 'mixture actor archive'
    mixture, revision = _plan_mixture(plan, context)
    mixture_runtime.check_lineage(list(inherited), context=context)
    admitted = [mixture_runtime.training_identity(plan),
                *({key: value for key, value in item.items() if key != 'declaration_identity'} for item in inherited)]
    return _load(path, plan, mixture, revision, admitted, expected_archive_sha256, expected_checkpoint_sha256)


def _load(path, plan, mixture, revision, admitted, expected_archive_sha256, expected_checkpoint_sha256,
          *, derived=False, numpy_only=False):
    from pokezero import mixture_runtime
    context = 'mixture actor archive'
    for value in (expected_archive_sha256, expected_checkpoint_sha256):
        contract._binding(value)
    v5_model._sources()
    blob, digest = v5_model._snapshot(path)
    if digest != expected_archive_sha256:
        raise ValueError(f'{context}: caller-trusted archive SHA256 differs')
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        if len(set(archive.files)) != len(archive.files) or 'metadata_json' not in archive.files:
            raise ValueError(f'{context}: duplicate entries or missing metadata')
        raw = archive['metadata_json'].tobytes()
        metadata = layers.loads(raw)
        params = {name: archive[name] for name in archive.files if name != 'metadata_json'}
    schema = _schema(plan, derived)
    mixtures.require_equal(plan.set_source_mixture, mixture, context=context)
    mechanics.require_equal(plan.mechanics_revision, revision, context=context)
    if (type(metadata) is not dict or metadata.get('schema') != schema
            or ('wise_ft' in metadata) != derived
            or any(metadata.get(key) != value for key, value in _FIELDS.items())
            or metadata.get('checkpoint_sha256') != expected_checkpoint_sha256
            or metadata.get('torch_source_sha256') != v5_model.TORCH_SOURCE_SHA256
            or metadata.get('contract_source_sha256') != v5_model.CONTRACT_SOURCE_SHA256
            or metadata.get('source_contract_sha256') != v5_model._sha(contract.contract_descriptor())):
        raise ValueError(f'{context}: explicit mixture training archive required')
    _check_declaration(metadata, plan, context)
    if schema in (LAW_SCHEMA, WISE_LAW_SCHEMA):
        if raw != json.dumps(metadata, sort_keys=True, allow_nan=False).encode():
            raise ValueError('noncanonical mixture actor metadata')
        required = {'schema', 'model', 'checkpoint_sha256', 'checkpoint_metadata_sha256', 'source_contract_sha256',
                    'torch_source_sha256', 'contract_source_sha256', *_FIELDS, 'training_identity', 'trained_from',
                    'parameter_count', 'tensor_sha256', 'self_moves', mixtures.KEY, mixtures.SHA_KEY, mechanics.KEY,
                    *layers.FIELDS, *layers.calc_fields(plan)}
        if metadata.get('trained_from'):
            required.add('parent_checkpoint_sha256')
            contract._binding(metadata.get('parent_checkpoint_sha256'))
        if derived:
            required.add('wise_ft')
        contract._binding(metadata.get('checkpoint_metadata_sha256'))
        if set(metadata) != required or not layers._same({k: metadata[k] for k in _FIELDS}, _FIELDS):
            raise ValueError('unexpected mixture archive fields')
        if type(metadata['trained_from']) is not list:
            raise ValueError(f'{context}: v2 mixture archive requires explicit list lineage')
        if type(metadata.get('parameter_count')) is not int:
            raise ValueError(f'{context}: v2 mixture archive requires integer parameter_count')
    if not any(layers._same(metadata.get('training_identity'), item) for item in admitted):
        raise ValueError(f'{context}: the weights were trained by a run with another id, pool identity or team rows than '
                         f'the supplied declaration')
    if 'trained_from' not in metadata:
        raise ValueError(f'{context}: the archive has no training lineage field')
    mixture_runtime.check_lineage(metadata['trained_from'], context=context)
    if metadata.get('self_moves', False) is not bool(plan.self_moves):
        raise ValueError(f'{context}: self_moves differs from the plan')
    config = v5_model._config(metadata['model'])
    if config != plan.model:
        raise ValueError(f'{context}: the archive model differs from the plan')
    _validate(params, config, plan)
    if (metadata.get('parameter_count') != sum(value.size for value in params.values())
            or metadata.get('tensor_sha256') != _digests(params)):
        raise ValueError(f'{context}: tensor digest or count differs')
    if numpy_only:
        return params, config, metadata
    import jax.numpy as j
    return ({name: j.asarray(value) for name, value in params.items()}, config,
            dict(metadata, weights_archive_sha256=digest))


def parent_artifacts(root, snapshot):
    """The writer's paired paths, with no aliases through the directory, symlinks or hard links."""
    match = re.fullmatch(rf'artifacts/actor-{snapshot.iteration}(-[0-9a-f]{{32}})?\.npz', snapshot.archive)
    if snapshot.iteration == -1:
        match = re.fullmatch(r'artifacts/specialized-[0-9a-f]{32}\.npz', snapshot.archive)
        paired = snapshot.archive[:-4] + '.pt'
    else:
        paired = f"artifacts/train-{snapshot.iteration}{match[1] or ''}.pt" if match else None
    if not match or snapshot.checkpoint != paired:
        raise ValueError('frozen ancestor requires the original paired artifact paths')
    paths = root / snapshot.checkpoint, root / snapshot.archive
    for path in paths:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError('missing or aliased frozen ancestor artifact')
    return paths


def verify_parent_checkpoint(root, snapshot, mixture, revision, self_moves, proof, window, *, version=None, declaration=None, startup=None):
    """Check once on the coordinator. Bind each exported tensor to the pinned checkpoint."""
    from pokezero.checkpoint_self_moves import checked_checkpoint, off_from_receipt, resolve_self_moves
    from pokezero.v2_trainer import V2_SCHEMA, _v2_digest
    path, _ = parent_artifacts(root, snapshot)
    checked = checked_checkpoint(path, expected_checkpoint_sha256=snapshot.checkpoint_sha256)
    section = checked.payload.get('v2')
    if (type(section) is not dict or section.get('schema') != V2_SCHEMA or section.get('window') != window
            or checked.payload.get('v2_sha256') != _v2_digest(section)
            or type(section.get('cursor')) is not dict or section['cursor'].get('complete') is not True):
        raise ValueError('frozen parent checkpoint progress differs from the committed round')
    resolve_self_moves(checked, expected_self_moves=self_moves,
                       off_provenance=None if self_moves else off_from_receipt(proof))
    from types import SimpleNamespace
    producer = SimpleNamespace(set_source_mixture=mixture, mechanics_revision=revision,
                               set_posterior_law=version, self_moves=self_moves, **layers.calc_options(declaration or {}))
    _check_declaration(checked.metadata, producer, 'frozen parent checkpoint')
    from pokezero.mixture_v5_calc import checkpoint_bundle
    checkpoint_bundle(checked.payload, producer)
    if layers.calc_fields(producer):
        from pokezero.v2_trainer import _read_checkpoint_config
        config, anchor = _read_checkpoint_config(section['config'], checked.metadata)
        if (not startup or anchor != startup or section['world_size'] != 4 or len(section['rng_by_rank']) != 4
                or not config.native_embedding_backward or not config.distributed_rows or config.mode == 'reference'
                or config.order != 'ordered' or checked.metadata['training']['precision'] != 'float32'):
            raise ValueError('parent fixed startup differs')
    config = v5_model._config(checked.metadata['model'])
    if v5_model._sha(config.metadata()) != snapshot.model_sha256:
        raise ValueError('frozen parent checkpoint model differs')
    arrays = {key: tensor.cpu().numpy() for key, tensor in checked.payload['state_dict'].items()}
    params = _validate(arrays, config, producer, checkpoint=True)
    return checked.payload['metadata_sha256'], _digests(params)


def load_frozen_ancestors(plan, parent):
    """Only the ordered ledger entries verified by specialize_parent. No inherited or initializer roles."""
    from .mechanics_guard import refuse_regression_fixture_world
    context = 'frozen parent archive'
    child, revision = _plan_mixture(plan, context)
    from types import SimpleNamespace
    producer = SimpleNamespace(**parent['declaration'], self_moves=parent['frozen_self_moves'],
                               model=v5_model._config(parent['frozen_model']))
    if producer.self_moves is not plan.self_moves or producer.model != plan.model:
        raise ValueError('frozen parent architecture differs')
    layers.compatible(producer, plan)
    mixture = producer.set_source_mixture
    mechanics.require_equal(parent['declaration']['mechanics_revision'], revision, context=context)
    mixture.check_model(plan.model, context=context)
    if not set(child.conditioning_ids) <= set(mixture.conditioning_ids):
        raise ValueError('child uses format rows outside the parent vocabulary')
    pool = plan.opponent_pool
    pins = pool.frozen_ancestors
    identity = dict(parent['frozen_identity'])
    if (identity.pop('declaration_identity') != pins.parent_identity or parent['parent_games'] != pins.parent_games
            or parent['snapshot'].checkpoint_sha256 != pins.parent_checkpoint_sha256):
        raise ValueError('frozen parent binding differs')
    result = {}
    for number, pin, (snapshot, checkpoint) in zip(pins.completed_rounds, pool.frozen, parent['frozen'], strict=True):
        if (snapshot.iteration != number - 1 or snapshot.iteration > parent['snapshot'].iteration
                or snapshot.archive_sha256 != pin.archive_sha256 or snapshot.checkpoint_sha256 != pin.checkpoint_sha256
                or snapshot.model_sha256 != pin.model_sha256):
            raise ValueError('frozen parent snapshot differs from the declared slot')
        refuse_regression_fixture_world(plan, snapshot, context=context)
        _, path = parent_artifacts(parent['frozen_root'], snapshot)
        params, _, meta = _load(path, producer, mixture, revision, [identity],
                                pin.archive_sha256, pin.checkpoint_sha256)
        if meta['trained_from'] != [] or (meta.get('checkpoint_metadata_sha256'), meta['tensor_sha256']) != checkpoint:
            raise ValueError('frozen parent archive lineage or checkpoint differs')
        result[pin.archive_sha256] = params
    return result


WISE_SCHEMA = 'pokezero.gpu_actor.wise_ft_blend.v1'
WISE_LAW_SCHEMA = 'pokezero.gpu_actor.wise_ft_blend.v2'
SOURCE_KEYS = {'declaration', 'runtime', 'plan_arm', 'archive_sha256', 'checkpoint_sha256'}


def _alpha(alpha):
    if type(alpha) is not float or not 0 < alpha < 1:
        raise ValueError('WiSE-FT alpha must be strictly between zero and one')
    return alpha


def interpolate(parent, child, alpha):
    """CPU float32 arithmetic. The v5 value support is a fixed buffer."""
    if type(alpha) is not float or not 0 <= alpha <= 1:
        raise ValueError('interpolation alpha must be in [0, 1]')
    if any(key.startswith('v5_calc_table.') for key in parent):
        raise ValueError('WiSE-FT refuses fixed calculator tables')
    if parent.keys() != child.keys():
        raise ValueError('WiSE-FT parameter keys differ')
    result = {}
    for name, left in parent.items():
        right = child[name]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError(f'WiSE-FT tensor shape or dtype differs for {name}')
        if name == 'value_centers' or left.dtype.kind not in 'fc':
            if left.tobytes() != right.tobytes():
                raise ValueError(f'WiSE-FT buffer differs for {name}')
            result[name] = left.copy()
        elif left.dtype == np.float32:
            if alpha in (0., 1.):
                result[name] = (right if alpha else left).copy()
            else:
                result[name] = np.float32(1 - alpha) * left + np.float32(alpha) * right
        else:
            raise ValueError(f'WiSE-FT requires float32 parameters for {name}')
    return result


def _source(spec):
    from pokezero import mixture_runtime, v5_worker as worker
    if type(spec) is not dict or set(spec) != SOURCE_KEYS:
        raise ValueError('WiSE-FT requires a pinned declaration, runtime, plan arm, checkpoint and archive')
    for key in ('archive_sha256', 'checkpoint_sha256'):
        contract._binding(spec[key])
    declaration = worker._record(spec['declaration'])
    inputs = worker._load_mixture_inputs(declaration, worker._record(spec['runtime']), spec['plan_arm'],
                                         spec['declaration']['sha256'], material=None, verify_pool_files=False)
    plan = inputs.plan
    mixture, revision = _plan_mixture(plan, 'WiSE-FT')
    pin = dict(archive_sha256=spec['archive_sha256'], checkpoint_sha256=spec['checkpoint_sha256'],
               declaration_sha256=spec['declaration']['sha256'], runtime_sha256=spec['runtime']['sha256'],
               plan_arm=spec['plan_arm'], identity=mixture_runtime.ancestor_identity(declaration),
               mixture=mixture.document(), **layers.roots(plan))
    options = dict(plan=plan, mixture=mixture, revision=revision, admitted=[mixture_runtime.training_identity(plan)],
                   expected_archive_sha256=spec['archive_sha256'], expected_checkpoint_sha256=spec['checkpoint_sha256'])
    return inputs, pin, options


def _check_cut(plan, parent, child, launch, metadata):
    """Require an authenticated cut even for declarations with launch-only fork pins."""
    if metadata['trained_from'] != [parent['identity']]:
        raise ValueError('WiSE-FT lineage differs from the parent declaration')
    cut = _fork_cut(plan, parent['identity'], child, launch, metadata)
    if cut != parent['checkpoint_sha256']:
        raise ValueError('WiSE-FT parent checkpoint differs from the declared fork cut or cut is missing')
    child['parent_checkpoint_sha256'] = cut


def _fork_cut(plan, identity, child, launch, metadata):
    """Check every independent fork pin against the digest in the verified archive."""
    from pokezero import v5_worker as worker
    bound = metadata.get('parent_checkpoint_sha256')
    if bound is None:
        raise ValueError('child archive is missing its parent checkpoint')
    contract._binding(bound)
    cuts = []
    frozen = getattr(getattr(plan, 'opponent_pool', None), 'frozen_ancestors', None)
    if frozen is not None:
        if frozen.parent_identity != identity['declaration_identity']:
            raise ValueError('frozen parent identity differs')
        cuts.append(frozen.parent_checkpoint_sha256)
    if hasattr(plan, 'parent_checkpoint_sha256'):
        cuts.append(plan.parent_checkpoint_sha256)
    if launch is not None:
        record = worker._record(launch)['specialize']
        cut = record['parent']
        argv = record['argv']
        flags = {'--declaration-sha256': child['declaration_sha256'], '--runtime-sha256': child['runtime_sha256'],
                 '--plan-arm': child['plan_arm'], '--fork-parent-identity': identity['declaration_identity'],
                 '--cooldown-parent-sha256': cut['checkpoint_sha256'], '--fork-parent-games': str(cut['games'])}
        if (record['unresolved'] or not argv or record['declaration']['sha256'] != child['declaration_sha256']
                or record['runtime']['sha256'] != child['runtime_sha256']
                or cut['declaration_identity'] != identity['declaration_identity']
                or any(argv.count(k) != 1 or argv[argv.index(k)+1:argv.index(k)+2] != [v] for k, v in flags.items())):
            raise ValueError('child launch binding differs')
        child['launch_sha256'] = launch['sha256']
        cuts.append(cut['checkpoint_sha256'])
    if not cuts:
        return None
    if any(cut != bound for cut in cuts):
        raise ValueError('parent checkpoint differs from child archive')
    return bound


def _sources(parent, child, alpha):
    provenance = dict(kind='wise_ft_blend', alpha=_alpha(alpha))
    trunk, provenance['parent'], left = _source(parent)
    child = dict(child)
    child.pop('launch', None)
    fork, provenance['child'], right = _source(child)
    layers.compatible(trunk.plan, fork.plan)
    parent_formats = {item.format_id: item.set_source for item in left['mixture'].formats}
    if (any(item.format_id in parent_formats and parent_formats[item.format_id] != item.set_source
            for item in right['mixture'].formats)
            or left['revision'] != right['revision'] or trunk.plan.model != fork.plan.model
            or trunk.plan.self_moves != fork.plan.self_moves or trunk.vocabulary != fork.vocabulary
            or len(left['mixture'].formats) < 2 or not left['mixture'].condition or not right['mixture'].condition
            or not set(right['mixture'].conditioning_ids) <= set(left['mixture'].conditioning_ids)):
        raise ValueError('incompatible WiSE-FT mechanics, model, self_moves, vocabulary or conditioning')
    return provenance, trunk, fork, left, right


def export_wise_ft(parent_path, child_path, out, *, parent, child, alpha):
    """Return the external archive digest alongside the embedded, path-free provenance."""
    provenance, _, fork, left, right = _sources(parent, child, alpha)
    a, _, base = _load(parent_path, **left, numpy_only=True)
    b, config, metadata = _load(child_path, **right, numpy_only=True)
    _check_cut(fork.plan, provenance['parent'], provenance['child'], child.get('launch'), metadata)
    if base['trained_from'] != []:
        raise ValueError('WiSE-FT requires a root parent and its direct child')
    params = interpolate(a, b, alpha)
    _validate(params, config, fork.plan)
    return _write(out, dict(metadata, schema=_schema(fork.plan, derived=True), wise_ft=provenance, tensor_sha256=_digests(params)), params)


def load_wise_ft(path, *, expected_archive_sha256, parent, child, alpha):
    """Read without either original weight file. Pins and both plans are supplied independently."""
    provenance, trunk, fork, _, right = _sources(parent, child, alpha)
    right['expected_archive_sha256'] = expected_archive_sha256
    params, _, metadata = _load(path, **right, derived=True)
    _check_cut(fork.plan, provenance['parent'], provenance['child'], child.get('launch'), metadata)
    if not layers._same(metadata['wise_ft'], provenance):
        raise ValueError('WiSE-FT provenance differs from the supplied pins')
    return params, metadata, trunk, fork
