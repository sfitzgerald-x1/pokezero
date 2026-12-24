"""Actor archives of a run declaring a set-source mixture, for that run's own collector only.

gpu_engine/v5_model.py is a frozen source whose export and load refuse a mixture: a served actor plays one set source.
A cross-meta run still has to hand its weights to its own collector, and to its historical opponents, every round. These
archives have their own schema, so every other loader (serving, evaluation, single-source runs) refuses them, and they
are read only against the admitted plan's mixture, mechanics revision, pools and team rows. The weights, shapes and digests
are checked by the frozen module's own functions.

An archive also states the runs its weights descend from (``trained_from``), nearest first: a specialized checkpoint has
seen its trunk's teams, which its own declaration does not name.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from pokezero import mechanics_revision as mechanics, set_source_mixture as mixtures, v5_contract as contract
from . import v5_model

ARCHIVE_SCHEMA = 'pokezero.gpu_actor.mixture_training.v1'
# Layers built on one set source's tables. A mixture plan refuses them (mixture_runtime.check_plan); so do its archives.
REFUSED_LAYERS = ('damage_calc', 'v5_calc', 'set_posterior_law', 'set_source')
_FIELDS = dict(actor='RAW_POLICY', view='PUBLIC', auxiliary_heads=False, evaluation=True)


def _plan_mixture(plan, context):
    from pokezero.mixture_runtime import check_plan
    from .mechanics_guard import require_engine_mechanics_revision
    return check_plan(plan, context=context), require_engine_mechanics_revision(plan.mechanics_revision, context=context)


def _check_declaration(metadata, mixture, revision, context):
    layers = [name for name in REFUSED_LAYERS if metadata.get(name) is not None]
    if layers:
        raise ValueError(f'{context}: {", ".join(layers)} is not part of a mixture run')
    mixtures.require_equal(mixtures.read_declaration(metadata, context=context), mixture, context=context)
    mechanics.require_equal(mechanics.read_declaration(metadata, context=context), revision, context=context)


def _digests(params):
    return {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in params.items()}


def export(checkpoint, out, *, plan, expected_checkpoint_sha256=None, off_provenance=None, trained_from=None):
    """The training archive of one of ``plan``'s own checkpoints. The checkpoint's declarations are compared with the
    admitted plan's, never trusted. ``trained_from``: the run's ancestors (``mixture_runtime.ancestor_identity``), [] for a
    run that made its own first weights; None is recorded as not stated. Returns the metadata with
    ``weights_archive_sha256``."""
    from pokezero import mixture_runtime
    context = 'mixture checkpoint export'
    mixture, revision = _plan_mixture(plan, context)
    identity = mixture_runtime.training_identity(plan)
    mixture_runtime.check_lineage(trained_from, context=context)
    v5_model._sources()
    import torch
    from pokezero.checkpoint_self_moves import checked_checkpoint, resolve_self_moves
    options = {} if expected_checkpoint_sha256 is None else dict(expected_checkpoint_sha256=expected_checkpoint_sha256)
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
    _check_declaration(metadata, mixture, revision, context)
    config = v5_model._config(metadata['model'])
    if config != plan.model:
        raise ValueError(f'{context}: the checkpoint model differs from the plan')
    state = payload['state_dict']
    if any(not torch.is_tensor(value) or value.dtype != torch.float32 for value in state.values()):
        raise ValueError(f'{context}: original float32 v5 state_dict required')
    arrays = {name: value.detach().cpu().numpy() for name, value in state.items()}
    v5_model.validate_weights(arrays, config, include_auxiliary=True)
    edges = torch.linspace(-1, 1, config.value_bins + 1)
    if not torch.equal(state['value_centers'].cpu(), (edges[:-1] + edges[1:]) / 2):
        raise ValueError(f'{context}: exact original Torch v5 value-bin centers required')
    params = {name: arrays[name] for name in v5_model.shapes(config)}
    result = dict(schema=ARCHIVE_SCHEMA, model=config.metadata(), checkpoint_sha256=checked.sha256,
                  checkpoint_metadata_sha256=payload['metadata_sha256'],
                  source_contract_sha256=metadata['source_contract_sha256'],
                  torch_source_sha256=v5_model.TORCH_SOURCE_SHA256,
                  contract_source_sha256=v5_model.CONTRACT_SOURCE_SHA256, **_FIELDS,
                  training_identity=identity, trained_from=trained_from,
                  parameter_count=sum(value.size for value in params.values()), tensor_sha256=_digests(params))
    if self_moves:
        result['self_moves'] = True
    mixtures.write_declaration(result, mixture)
    mechanics.write_declaration(result, revision)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, metadata_json=np.frombuffer(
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
    for value in (expected_archive_sha256, expected_checkpoint_sha256):
        contract._binding(value)
    v5_model._sources()
    blob, digest = v5_model._snapshot(path)
    if digest != expected_archive_sha256:
        raise ValueError(f'{context}: caller-trusted archive SHA256 differs')
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].tobytes())
        params = {name: archive[name] for name in archive.files if name != 'metadata_json'}
    if (type(metadata) is not dict or metadata.get('schema') != ARCHIVE_SCHEMA
            or any(metadata.get(key) != value for key, value in _FIELDS.items())
            or metadata.get('checkpoint_sha256') != expected_checkpoint_sha256
            or metadata.get('torch_source_sha256') != v5_model.TORCH_SOURCE_SHA256
            or metadata.get('contract_source_sha256') != v5_model.CONTRACT_SOURCE_SHA256
            or metadata.get('source_contract_sha256') != v5_model._sha(contract.contract_descriptor())):
        raise ValueError(f'{context}: explicit mixture training archive required')
    _check_declaration(metadata, mixture, revision, context)
    if metadata.get('training_identity') not in admitted:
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
    v5_model.validate_weights(params, config)
    if (metadata.get('parameter_count') != sum(value.size for value in params.values())
            or metadata.get('tensor_sha256') != _digests(params)):
        raise ValueError(f'{context}: tensor digest or count differs')
    import jax.numpy as j
    return ({name: j.asarray(value) for name, value in params.items()}, config,
            dict(metadata, weights_archive_sha256=digest))
