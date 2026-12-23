"""Explicit public v5 actor export and functional inference; no legacy dispatch.

This mirrors the frozen Torch actor in evaluation mode. Auxiliary/private heads
are never exported or evaluated. Host preparation validates public inputs;
device inference also returns a row validity mask (invalid rows contain NaNs).
It does not construct observations, load a champion, or qualify a game pipeline.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pokezero import v5_contract as contract
from pokezero.v5_model import EXPERT_ROLES, MODEL_INPUTS, TOKEN_ROLES, V5ModelConfig


ARCHIVE_SCHEMA = 'pokezero.gpu_actor.v5'
CHECKPOINT_SCHEMA = 'pokezero.checkpoint.v5'
TORCH_SOURCE_SHA256 = 'eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b'
CONTRACT_SOURCE_SHA256 = '92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f'
# The class-family cache changed construction identity, preserving initialized
# state, schema and inference math. Only these two archive producers share that
# contract. This compatibility set never admits a different installed source.
LEGACY_ARCHIVE_TORCH_SOURCE_SHA256 = 'f593bc5f41fa72d12d78fa57c8ff94b9cadff824f3a3a52cc026743fbd6e3d9b'
ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256 = frozenset((
    TORCH_SOURCE_SHA256, LEGACY_ARCHIVE_TORCH_SOURCE_SHA256))
# Contract sources an archive may record (K3, 2026-12-03): the installed one and the source before workstream P's law
# added its optional PublicPosterior fields (law off: every lane and descriptor unchanged), so earlier archives (E, its
# forks, the champion) still load. Never admit a contract source whose law-off lanes differ.
PRE_LAW_CONTRACT_SOURCE_SHA256 = 'b6a823195350ff3fed68699ea70bd925c4e9df1ff4f65e222928098d75080170'
ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256 = frozenset((CONTRACT_SOURCE_SHA256, PRE_LAW_CONTRACT_SOURCE_SHA256))


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _snapshot(path):
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno()); blob = stream.read(); after = os.fstat(stream.fileno())
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if identity(before) != identity(after) or len(blob) != after.st_size:
        raise ValueError('v5 weight file changed while reading')
    return blob, hashlib.sha256(blob).hexdigest()


def _sources():
    import pokezero.v5_model as original
    actual = (hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest(),
        hashlib.sha256(Path(contract.__file__).read_bytes()).hexdigest())
    if actual != (TORCH_SOURCE_SHA256, CONTRACT_SOURCE_SHA256):
        raise ValueError('frozen v5 Torch/contract source differs')


def shapes(config, *, include_auxiliary=False):
    """Exact original Torch names, including its persisted value-center buffer."""
    if type(config) is not V5ModelConfig:
        raise ValueError('explicit v5 model configuration required')
    c = config; d = c.width
    result = {'category_embedding.weight': (c.category_vocab_size, d),
        'token_type_embedding.weight': (16, d), 'history_position_embedding.weight': (1, d),
        'numeric_projection.weight': (d, 132), 'numeric_projection.bias': (d,),
        'final_norm.weight': (d,), 'policy_head.weight': (1, d), 'policy_head.bias': (1,),
        'value_centers': (c.value_bins,)}
    if c.treatment:
        result['value_query'] = (d,)
        for i, (n, m) in enumerate(((d, c.value_hidden[0]), (c.value_hidden[0], c.value_hidden[1]),
                (c.value_hidden[1], c.value_bins))):
            result[f'value_head.{i * 2}.weight'] = (m, n)
            result[f'value_head.{i * 2}.bias'] = (m,)
        if include_auxiliary:
            for name, count in (('opponent_semantic_head', len(c.label_vocabulary.opponent_classes)),
                    ('hidden_species_head', len(c.label_vocabulary.species)), ('hidden_variant_head', 64),
                    ('survival_head', 1), ('final_hp_head', 1)):
                result[name + '.weight'] = (count, d); result[name + '.bias'] = (count,)
    else:
        result.update({'value_head.weight': (1, d), 'value_head.bias': (1,)})
    for i in range(c.layers):
        p = f'encoder.layers.{i}.'
        result.update({p + 'norm1.weight': (d,), p + 'norm2.weight': (d,),
            p + 'self_attn.in_proj_weight': (3 * d, d), p + 'self_attn.in_proj_bias': (3 * d,),
            p + 'self_attn.out_proj.weight': (d, d), p + 'self_attn.out_proj.bias': (d,)})
        for expert in range(3):
            q = p + f'role_experts.experts.{expert}.'
            result.update({q + '0.weight': (c.expert_width, d), q + '0.bias': (c.expert_width,),
                q + '2.weight': (d, c.expert_width), q + '2.bias': (d,)})
    return result


def validate_weights(params, config, *, include_auxiliary=False):
    expected = shapes(config, include_auxiliary=include_auxiliary)
    if set(params) != set(expected):
        raise ValueError('v5 tensor keys differ from declared architecture')
    for name, shape in expected.items():
        a = np.asarray(params[name])
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError('finite float32 v5 tensor shape required: ' + name)
    # The buffer is part of the literal original HL-Gauss expected-value head.
    edges = np.linspace(-1, 1, config.value_bins + 1, dtype=np.float32)
    centers = (edges[:-1] + edges[1:]) / 2
    if not np.allclose(params['value_centers'], centers, rtol=0, atol=2e-7):
        raise ValueError('original v5 value-bin centers required')


UNSTATED = object()   # a law expectation the caller did not state: allowed only for an undeclared artifact


def _law_expectation(metadata, expected_set_posterior_law, expected_set_source, *, context, pre_law_ok=False):
    """An artifact's set-posterior law against the RUN's: the expected (version, law hash) is recomputed here from the
    run's own law version and set source (posterior_law_flag.run_declaration), never read from the artifact; presence
    is compared both ways. An artifact declaring a set source or a mechanics revision refuses an unstated expectation;
    an undeclared artifact with none stated is not compared (exactly as before). ``pre_law_ok``: the archive is proven
    to predate the law (gpu_engine.layer_provenance) and may carry none."""
    from pokezero import set_source as declared_source, mechanics_revision as declared_mechanics
    from pokezero.posterior_law_flag import read_declaration, require_equal_declaration, run_declaration
    if expected_set_posterior_law is UNSTATED:
        if (declared_source.read_declaration(metadata, context=context)[0] is None
                and declared_mechanics.read_declaration(metadata, context=context) is None):
            return
        raise ValueError(f"{context}: a declared artifact is read only against the run's set-posterior law; "
                         f'none was stated')
    expected = run_declaration(expected_set_posterior_law, expected_set_source)
    recorded = read_declaration(metadata, context=context)
    if not (pre_law_ok and recorded == (None, None)):   # a proven pre-law archive need not carry the run's law...
        require_equal_declaration(recorded, expected, context=context)
    # ...but a calculator it DOES carry, on a declared artifact, was built under the run's law and inputs, always.
    from pokezero import v5_calc_model as v5_layer
    layer = metadata.get(v5_layer.METADATA_KEY)
    revision = declared_mechanics.read_declaration(metadata, context=context)
    if layer is not None and (declared_source.read_declaration(metadata, context=context)[0] is not None
                              or revision is not None):
        # (the artifact's set source and mechanics already equal the caller's: _declared_expectations)
        from pokezero.declared_binding import check_calculator_inputs
        check_calculator_inputs(layer, set_posterior_law=expected_set_posterior_law, set_source=expected_set_source,
                                mechanics_revision=revision, context=context)


def _proven(pre_layer, digest, layer, *, kind='archive', context='v5 actor archive'):
    """Whether a proof from gpu_engine.layer_provenance proves the archive (or checkpoint) with this digest, computed
    from the bytes read here, predates ``layer``."""
    if pre_layer is None:
        return False
    from gpu_engine import layer_provenance
    return layer_provenance.admits(pre_layer, digest, layer, kind=kind, context=context)


def _calc_export(metadata, payload, arrays, config):
    """(declaration, archive arrays) of a checkpoint's damage-calculator layer, popping its state; None when off."""
    from pokezero import damage_calc_model as calc_model
    declared = metadata.get(calc_model.METADATA_KEY)
    present = [name for name in calc_model.PARAM_KEYS if name in arrays]
    if declared is None:
        if present or calc_model.TABLES_KEY in payload:
            raise ValueError('undeclared damage-calc state in checkpoint')
        return None
    if len(present) != len(calc_model.PARAM_KEYS):
        raise ValueError('declared damage-calc checkpoint lacks its projection')
    tables = calc_model.tables_from_payload(payload)
    calc_model.check_declaration(declared, tables)
    weight, bias = (arrays.pop(name) for name in calc_model.PARAM_KEYS)
    calc = calc_model.archive_arrays(tables, weight, bias)
    calc_model.check_archive_arrays(calc, config.width, declared)
    return dict(declared), calc


def _v5_calc_export(metadata, payload, arrays, config):
    """(declaration, archive arrays, tables) of a checkpoint's v5 calculator layer, popping its state; None when off."""
    from pokezero import v5_calc_model as v5_layer
    declared = metadata.get(v5_layer.METADATA_KEY)
    keys = v5_layer.layer_keys(config.width)
    present = [k for k in keys if k in arrays]
    if declared is None:
        if present or v5_layer.TABLES_KEY in payload:
            raise ValueError('undeclared v5 calculator state in checkpoint')
        return None
    if len(present) != len(keys):
        raise ValueError('declared v5 calculator checkpoint lacks its layer')
    tables = v5_layer.tables_from_payload(payload)
    v5_layer.check_declaration(declared, tables)
    layer = {k: arrays.pop(k) for k in keys}
    return dict(declared), v5_layer.archive_arrays(tables, layer), tables   # the tables: for the run's commitment


def _config(metadata):
    config = V5ModelConfig.from_metadata(metadata)
    if _sha(config.metadata()) != _sha(metadata):
        raise ValueError('exact original v5 model metadata required')
    return config


def _refuse_declared_legacy_calc(metadata, *, context):
    """A declared artifact (any set source, lineage digest or mechanics revision key) carrying the legacy damage-calc
    layer is refused by name before that layer is read: the legacy calculator is not bound to a declaration."""
    from pokezero import set_source as declared_source, mechanics_revision as declared_mechanics
    from pokezero import damage_calc_model as calc_model
    if type(metadata) is not dict:
        raise ValueError(f'{context}: metadata is a JSON object')
    declared = [key for key in (declared_source.KEY, declared_source.SHA_KEY, declared_mechanics.KEY) if key in metadata]
    if declared and calc_model.METADATA_KEY in metadata:
        raise ValueError(f"{context}: an artifact declaring {', '.join(declared)} carries the legacy damage-calc layer "
                         f"({calc_model.METADATA_KEY}), which is refused on declared paths")


def _declared_expectations(metadata, *, expected_set_source, expected_mechanics_revision, expected_v5_calc_sha256,
                           config, tables, context, calculator_absent_ok=False):
    """A DECLARED checkpoint or archive against the RUN's expectations (never its own declaration): its set source and
    mechanics revision equal the expected ones (omission compared too: absent on one side and present on the other
    refuses, naming both); a declared set source's model binds that lineage's category binding, size and label
    vocabulary (the registry by name); and a declared calculator equals the run's commitment
    (pokezero.declared_binding.check_calculator) -- without an expected commitment, calculator use is refused. An
    undeclared artifact with no expectations passes unchanged."""
    from pokezero import set_source as declared_source, mechanics_revision as declared_mechanics
    from pokezero import v5_calc_model as v5_layer
    from pokezero.set_source_mixture import KEY as MIXTURE_KEY, SHA_KEY as MIXTURE_SHA_KEY
    if MIXTURE_KEY in metadata or MIXTURE_SHA_KEY in metadata:
        raise ValueError(f'{context}: the artifact declares a set-source mixture; an actor plays one set source, so '
                         f'specialize the checkpoint onto one first')
    name = declared_source.read_declaration(metadata, context=context)[0]
    revision = declared_mechanics.read_declaration(metadata, context=context)
    declared_source.require_equal(name, expected_set_source, context=context)
    declared_mechanics.require_equal(revision, expected_mechanics_revision, context=context)
    declared = name is not None or revision is not None
    if not declared and expected_v5_calc_sha256 is not None:
        raise ValueError(f'{context}: a calculator commitment was given for an undeclared artifact')
    if name is None:
        # the absent direction, whenever the set source is absent (mechanics-only included): a model whose labels or
        # category binding are a registered lineage's was trained on that set source, and an artifact with its source
        # declaration removed is refused rather than served without it
        for what, found in (('label vocabulary', declared_source.name_of_label_vocabulary(config.label_vocabulary.sha256)),
                            ('category vocabulary binding',
                             declared_source.name_of_category_binding(config.category_vocabulary_sha256))):
            if found is not None:
                raise ValueError(f"{context}: the model's {what} is set source '{found}''s, which the artifact does not "
                                 f'declare')
    declared_mechanics.require_supported(name, revision, context=context)   # the default source on other mechanics
    if not declared:
        return
    if name is not None:
        record = declared_source.lineage(name)
        if (config.category_vocabulary_sha256, config.category_vocab_size, config.label_vocabulary.sha256) != (
                record.category_vocabulary_binding, record.category_vocab_size, record.label_vocabulary_sha256):
            raise ValueError(f"{context}: the model's vocabularies are not set source '{name}''s lineage's")
    layer = metadata.get(v5_layer.METADATA_KEY)
    if layer is not None:
        from pokezero.declared_binding import check_calculator
        check_calculator(tables, layer, expected_v5_calc_sha256, context=context)
    elif expected_v5_calc_sha256 is not None and not calculator_absent_ok:
        # (calculator_absent_ok: the fused actor's pre-layer archives, padded with a ZERO layer over the RUN's own
        # admitted tables, never the archive's)
        raise ValueError(f'{context}: the run commits a calculator but the artifact carries none')


def export(checkpoint, out, *, expected_checkpoint_sha256, enable_v5=False, self_moves=None, off_provenance=None,
           expected_set_source=None, expected_mechanics_revision=None, expected_v5_calc_sha256=None,
           expected_set_posterior_law=UNSTATED, pre_layer=None):
    """Export an explicit v5 checkpoint snapshot; Torch is imported only here.

    ``pre_layer``: a proof from gpu_engine.layer_provenance (a run's own verified untrained iteration -1 initializer,
    ``of_initializer_checkpoint``): only a checkpoint whose bytes hash to one it proves may lack the committed
    calculator layer, or the stated law. The archive carries the checkpoint's own content: nothing is padded.

    ``expected_set_posterior_law``: the run's law version (None = off). A checkpoint declaring a set source or a
    mechanics revision is exported only with it stated: its (version, law hash) must be the one recomputed from it
    and ``expected_set_source``, both ways. Unstated, an undeclared checkpoint is exported exactly as before.

    ``self_moves`` is an optional expectation of the digest-bound checkpoint
    declaration. Legacy OFF requires retained checkpoint-bound provenance;
    callers cannot relabel weights. OFF archive bytes remain unchanged."""
    if self_moves is not None and type(self_moves) is not bool:
        raise ValueError('explicit bool self_moves required')
    if enable_v5 is not True:
        raise ValueError('explicit v5 actor enablement required')
    contract._binding(expected_checkpoint_sha256); _sources()
    if pre_layer is not None:
        from gpu_engine import layer_provenance
        layer_provenance.check(pre_layer, context='v5 checkpoint export')
    from pokezero.checkpoint_self_moves import checked_checkpoint, resolve_self_moves
    checked = checked_checkpoint(checkpoint, expected_checkpoint_sha256=expected_checkpoint_sha256)
    self_moves = resolve_self_moves(checked, expected_self_moves=self_moves, off_provenance=off_provenance)
    digest = checked.sha256
    import torch
    payload = checked.payload
    metadata = payload.get('metadata', {})
    if (metadata.get('schema') != CHECKPOINT_SCHEMA
            or payload.get('metadata_sha256') != _sha(metadata)
            or metadata.get('training_schema') != contract.TRAINING_CONTRACT_SCHEMA
            or metadata.get('observation_schema') != contract.OBSERVATION_SCHEMA_VERSION_V5
            or metadata.get('source_contract_sha256') != _sha(metadata.get('source_contract'))
            or metadata.get('source_contract_sha256') != _sha(contract.contract_descriptor())):
        raise ValueError('explicit intact same-source v5 checkpoint required')
    config = _config(metadata['model'])
    if (metadata.get('category_vocabulary_sha256') != config.category_vocabulary_sha256
            or metadata.get('label_vocabulary_sha256') != config.label_vocabulary.sha256):
        raise ValueError('v5 checkpoint category/label namespace differs')
    state = payload['state_dict']
    if any(not torch.is_tensor(value) or value.dtype != torch.float32 for value in state.values()):
        raise ValueError('original float32 v5 state_dict required')
    arrays = {name: value.detach().cpu().numpy() for name, value in state.items()}
    # Damage-calculator layer (absent = off: no key, no array, archive bytes unchanged); never on a declared checkpoint.
    _refuse_declared_legacy_calc(metadata, context='v5 checkpoint export')
    calc = _calc_export(metadata, payload, arrays, config)
    v5calc = _v5_calc_export(metadata, payload, arrays, config)
    validate_weights(arrays, config, include_auxiliary=True)
    edges = torch.linspace(-1, 1, config.value_bins + 1)
    if not torch.equal(state['value_centers'], (edges[:-1] + edges[1:]) / 2):
        raise ValueError('exact original Torch v5 value-bin centers required')
    params = {name: arrays[name] for name in shapes(config)}
    if calc is not None:
        params.update(calc[1])
    if v5calc is not None:
        params.update(v5calc[1])
    # A declared checkpoint is exported only against the run's expectations (the admitted run's declaration), never
    # its own: set source, mechanics revision, the lineage's vocabularies and the run's calculator commitment.
    _declared_expectations(metadata, expected_set_source=expected_set_source,
                           expected_mechanics_revision=expected_mechanics_revision,
                           expected_v5_calc_sha256=expected_v5_calc_sha256, config=config,
                           tables=None if v5calc is None else v5calc[2], context='v5 checkpoint export',
                           calculator_absent_ok=_proven(pre_layer, digest, 'calculator', kind='checkpoint',
                                                        context='v5 checkpoint export'))
    _law_expectation(metadata, expected_set_posterior_law, expected_set_source, context='v5 checkpoint export',
                     pre_law_ok=_proven(pre_layer, digest, 'law', kind='checkpoint', context='v5 checkpoint export'))
    result = dict(schema=ARCHIVE_SCHEMA, model=config.metadata(), checkpoint_sha256=digest,
        checkpoint_metadata_sha256=payload['metadata_sha256'],
        source_contract_sha256=metadata['source_contract_sha256'],
        torch_source_sha256=TORCH_SOURCE_SHA256, contract_source_sha256=CONTRACT_SOURCE_SHA256,
        actor='RAW_POLICY', view='PUBLIC', auxiliary_heads=False, evaluation=True,
        parameter_count=sum(a.size for a in params.values()),
        tensor_sha256={name: hashlib.sha256(a.tobytes()).hexdigest() for name, a in params.items()})
    if self_moves:
        result['self_moves'] = True
    if calc is not None:
        result['damage_calc'] = calc[0]
    if v5calc is not None:
        result['v5_calc'] = v5calc[0]
    # Workstream P's law: the checkpoint's declaration, copied only when present (law-off archive bytes are unchanged).
    from pokezero.posterior_law_flag import read_declaration, write_declaration
    write_declaration(result, *read_declaration(metadata, context='checkpoint'))
    # A declared set source: copied from the checkpoint only when present (undeclared archive bytes are unchanged).
    from pokezero import set_source as declared_source
    declared_source.write_declaration(result, declared_source.read_declaration(metadata, context='checkpoint')[0])
    from pokezero import mechanics_revision as declared_mechanics   # likewise a declared mechanics revision
    declared_mechanics.write_declaration(result, declared_mechanics.read_declaration(metadata, context='checkpoint'))
    encoded = np.frombuffer(json.dumps(result, sort_keys=True, allow_nan=False).encode(), np.uint8)
    archive = io.BytesIO()
    np.savez_compressed(archive, metadata_json=encoded, **params)
    blob = archive.getvalue()
    with Path(out).open('xb') as stream:
        stream.write(blob)
    # This digest belongs to the export receipt, not self-declared NPZ content.
    return dict(result, weights_archive_sha256=hashlib.sha256(blob).hexdigest())


def load(path, *, expected_archive_sha256, expected_checkpoint_sha256, expected_category_vocabulary_sha256,
        expected_label_vocabulary_sha256, enable_v5=False, expected_set_source=None, expected_mechanics_revision=None,
        expected_v5_calc_sha256=None, pre_layer=None, expected_set_posterior_law=UNSTATED):
    """Load an opt-in actor archive with explicit caller-selected namespaces.

    ``expected_set_source``: the set source (pokezero.set_source) the caller's tables are built from, None = the
    default. An archive whose declared set source differs is refused, naming both: every loader not adapted to a
    declared set source passes nothing and so refuses a declared archive by name. ``expected_mechanics_revision``
    (pokezero.mechanics_revision) likewise, None = the champion's.

    ``expected_set_posterior_law``: the run's law version (None = off), when stated: the archive's (version, law hash)
    must be the one recomputed from it and ``expected_set_source``. ``pre_layer``: a proof of pre-layer provenance built
    by gpu_engine.layer_provenance from run declarations (never a caller's list): only an archive whose bytes hash to
    one it proves may lack the committed calculator layer, or the stated law. None (the default) admits none."""
    if enable_v5 is not True:
        raise ValueError('explicit v5 actor enablement required')
    for value in (expected_archive_sha256, expected_checkpoint_sha256,
            expected_category_vocabulary_sha256, expected_label_vocabulary_sha256):
        contract._binding(value)
    if pre_layer is not None:
        from gpu_engine import layer_provenance
        layer_provenance.check(pre_layer, context='v5 actor archive')
    _sources(); blob, digest = _snapshot(path)
    if digest != expected_archive_sha256:
        raise ValueError('caller-trusted v5 actor archive SHA256 differs')
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].tobytes())
        from pokezero.checkpoint_self_moves import archive_self_moves
        archive_self_moves(metadata)
        from pokezero.posterior_law_flag import read_declaration
        read_declaration(metadata, context='actor archive')
        from pokezero import set_source as declared_source
        declared_source.require_equal(declared_source.read_declaration(metadata, context='actor archive')[0],
                                      expected_set_source, context='v5 actor archive')
        from pokezero import mechanics_revision as declared_mechanics
        declared_mechanics.require_equal(declared_mechanics.read_declaration(metadata, context='actor archive'),
                                         expected_mechanics_revision, context='v5 actor archive')
        _refuse_declared_legacy_calc(metadata, context='v5 actor archive')
        params = {name: archive[name] for name in archive.files if name != 'metadata_json'}
    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer
    params, calc = calc_model.split_params(params)
    if (calc is None) != ('damage_calc' not in metadata):
        raise ValueError('damage-calc archive arrays and declaration disagree')
    params, v5_params, v5_tables = v5_layer.split_archive(params)
    if (v5_params is None) != (v5_layer.METADATA_KEY not in metadata):
        raise ValueError('v5 calculator archive arrays and declaration disagree')
    if (metadata.get('schema') != ARCHIVE_SCHEMA or metadata.get('actor') != 'RAW_POLICY'
            or metadata.get('view') != 'PUBLIC' or metadata.get('auxiliary_heads') is not False
            or metadata.get('evaluation') is not True
            or metadata.get('checkpoint_sha256') != expected_checkpoint_sha256
            or type(metadata.get('torch_source_sha256')) is not str
            or metadata.get('torch_source_sha256') not in ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256
            or metadata.get('contract_source_sha256') not in ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256
            or metadata.get('source_contract_sha256') != _sha(contract.contract_descriptor())):
        raise ValueError('explicit original public v5 actor archive required')
    config = _config(metadata['model'])
    if (config.category_vocabulary_sha256 != expected_category_vocabulary_sha256
            or config.label_vocabulary.sha256 != expected_label_vocabulary_sha256):
        raise ValueError('v5 actor category/label namespace differs')
    validate_weights(params, config)
    # A declared archive: the caller's expectations (its own admitted run), never the archive's own declaration.
    _declared_expectations(metadata, expected_set_source=expected_set_source,
                           expected_mechanics_revision=expected_mechanics_revision,
                           expected_v5_calc_sha256=expected_v5_calc_sha256, config=config, tables=v5_tables,
                           context='v5 actor archive', calculator_absent_ok=_proven(pre_layer, digest, 'calculator'))
    _law_expectation(metadata, expected_set_posterior_law, expected_set_source, context='v5 actor archive',
                     pre_law_ok=_proven(pre_layer, digest, 'law'))
    if calc is not None:
        calc_model.check_archive_arrays(calc, config.width, metadata['damage_calc'])
        params = dict(params, **calc)
    if v5_params is not None:
        v5_layer.check_declaration(metadata[v5_layer.METADATA_KEY], v5_tables)
        if {k: tuple(v.shape) for k, v in v5_params.items()} != v5_layer.parameter_shapes(config.width):
            raise ValueError('v5 calculator layer shapes differ')
        params = dict(params, **v5_layer.archive_arrays(v5_tables, v5_params))
    if (metadata.get('parameter_count') != sum(a.size for a in params.values())
            or metadata.get('tensor_sha256') != {name: hashlib.sha256(a.tobytes()).hexdigest()
                for name, a in params.items()}):
        raise ValueError('v5 actor tensor digest/count differs')
    import jax.numpy as j
    return {name: j.asarray(value) for name, value in params.items()}, config, dict(metadata,
        weights_archive_sha256=digest, loader_torch_source_sha256=TORCH_SOURCE_SHA256,
        loader_contract_source_sha256=CONTRACT_SOURCE_SHA256)


def prepare_inputs(columns, config):
    """Validate host public columns, then select only the five actor inputs.

    Labels and optional training-only sidecars never become model arguments.
    This uses the same Bx1x29 layout and valid frame rules as original Torch.
    """
    from pokezero.v5_model import require_v5_bindings
    require_v5_bindings(columns, config)
    if columns.get('view', 'PUBLIC') != 'PUBLIC':
        raise ValueError('v5 actor requires the public view')
    arrays = {name: np.asarray(columns[name]) for name in MODEL_INPUTS}
    b = arrays['categorical_ids'].shape[0]
    _input_shapes(arrays, b)
    cats, numbers, roles, mask, history = (arrays[name] for name in MODEL_INPUTS)
    if (not np.isfinite(numbers).all() or (cats < 0).any() or (cats >= config.category_vocab_size).any()
            or not history.all() or not mask[:, :, 23:29].all() or not (roles == np.asarray(TOKEN_ROLES)).all()):
        raise ValueError('original finite public categories/roles and six attended beliefs required')
    import jax.numpy as j
    # JAX defaults to 32-bit indices. No clipping or category remapping occurs.
    return {name: j.asarray(value, dtype=j.int32 if name in ('categorical_ids', 'token_type_ids') else None)
        for name, value in arrays.items()}


def _input_shapes(inputs, batch):
    if set(inputs) != set(MODEL_INPUTS) or batch <= 0:
        raise ValueError('five typed public v5 actor tensors required')
    expected = ((batch, 1, 29, 41), (batch, 1, 29, 132), (batch, 1, 29), (batch, 1, 29), (batch, 1))
    for name, shape in zip(MODEL_INPUTS, expected):
        a = inputs[name]
        valid_dtype = (np.dtype(a.dtype) in (np.dtype('int32'), np.dtype('int64'))
            if name in ('categorical_ids', 'token_type_ids') else np.dtype(a.dtype) ==
            (np.dtype('float32') if name == 'numeric_features' else np.dtype('bool')))
        if a.shape != shape or not valid_dtype:
            raise ValueError('v5 public tensor shape/dtype differs: ' + name)


class Output(NamedTuple):
    policy_logits: object
    value: object
    value_logits: object  # None for A; raw HL-Gauss logits for B/D.
    valid: object


def calc_features(params, inputs, config, *, ops=None):
    """The damage-calculator features forward() would compute for these inputs, or None without the layer.

    Callers that run several actors on the same rows (the collector) compute them once and pass them to each
    forward (``calc_features=``); the tables are the run's, identical for every actor that carries the layer.
    ``ops``: the v5 layer's JaxOps (e.g. carrying the A3 overflow counter); a fresh one by default."""
    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer
    _, v5_params, v5_tables = v5_layer.split_archive(params)
    if v5_params is not None:
        import jax.numpy as j
        cats, numeric = inputs['categorical_ids'], inputs['numeric_features']
        safe_cats = j.clip(cats[:, 0], 0, config.category_vocab_size - 1)
        safe_numeric = j.where(j.isfinite(numeric[:, 0]), numeric[:, 0], 0)
        from pokezero import damage_calc as dc
        return v5_layer.features_of(safe_cats, safe_numeric, v5_tables, dc.JaxOps() if ops is None else ops)
    _, calc = calc_model.split_params(params)
    if calc is None:
        return None
    import jax.numpy as j
    from pokezero import damage_calc as dc
    cats, numeric = inputs['categorical_ids'], inputs['numeric_features']
    safe_cats = j.clip(cats[:, 0], 0, config.category_vocab_size - 1)
    safe_numeric = j.where(j.isfinite(numeric[:, 0]), numeric[:, 0], 0)
    return dc.features(safe_cats, safe_numeric, calc_model.tables_of(calc), dc.JaxOps())


def forward(params, inputs, config, *, compute_dtype='float32', calc_features=None):
    """Jittable evaluation-only actor; precision is explicit and static.

    FP32 embeddings/residuals/RMS/softmax mirror Torch eval. BF16 rounds linear
    outputs and attention operands/results as Torch autocast does; neither path
    executes dropout or auxiliary heads. Dynamic invalid rows remain invalid
    under JIT instead of being silently clipped into another observation.
    """
    if compute_dtype not in ('float32', 'bfloat16') or type(config) is not V5ModelConfig:
        raise ValueError('explicit v5 config and float32/bfloat16 precision required')
    import jax
    import jax.numpy as j
    b = inputs['categorical_ids'].shape[0]; _input_shapes(inputs, b)
    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer
    params, calc = calc_model.split_params(params)
    params, v5_params, v5_tables = v5_layer.split_archive(params)
    if set(params) != set(shapes(config)):
        raise ValueError('inference-only v5 tensor keys required')
    for name, shape in shapes(config).items():
        if params[name].shape != shape or params[name].dtype != j.float32:
            raise ValueError('v5 actor parameter shape/dtype differs: ' + name)
    c = config; dtype = j.bfloat16 if compute_dtype == 'bfloat16' else j.float32
    cats, numeric, roles, attention, history = (inputs[name] for name in MODEL_INPUTS)
    valid = (j.all(j.isfinite(numeric), axis=(1, 2, 3))
        & j.all((cats >= 0) & (cats < c.category_vocab_size), axis=(1, 2, 3))
        & j.all(roles == j.asarray(TOKEN_ROLES), axis=(1, 2)) & history[:, 0]
        & j.all(attention[:, :, 23:29], axis=(1, 2)))
    mask = attention[:, 0]
    # Safe local indexing for invalid rows; outputs are poisoned below.
    safe_cats = j.clip(cats[:, 0], 0, c.category_vocab_size - 1)
    safe_roles = j.clip(roles[:, 0], 0, 15)
    safe_numeric = j.where(j.isfinite(numeric[:, 0]), numeric[:, 0], 0)
    safe_mask = mask.at[:, 23:29].set(True)

    def dot(a, w):
        return j.matmul(a.astype(dtype), w.astype(dtype), precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=j.float32)

    def linear(a, name):
        return (dot(a, params[name + '.weight'].T) + params[name + '.bias'].astype(dtype).astype(j.float32)).astype(dtype)

    def norm(a, name):
        full = a.astype(j.float32)
        return (full * jax.lax.rsqrt(j.mean(full * full, axis=-1, keepdims=True) + c.norm_epsilon)).astype(a.dtype) * params[name + '.weight'].astype(a.dtype)

    x = (j.sum(params['category_embedding.weight'][safe_cats], axis=-2)
        + linear(safe_numeric, 'numeric_projection').astype(j.float32)
        + params['token_type_embedding.weight'][safe_roles] + params['history_position_embedding.weight'][0])
    if calc is not None:
        from pokezero import damage_calc as dc
        features = (dc.features(safe_cats, safe_numeric, calc_model.tables_of(calc), dc.JaxOps())
                    if calc_features is None else calc_features)
        x = x + (dot(features, calc['calc_projection.weight'].T)
                 + calc['calc_projection.bias'].astype(dtype).astype(j.float32)).astype(dtype).astype(j.float32)
    if v5_params is not None:
        if calc_features is None:
            from pokezero import damage_calc as dc
            calc_features = v5_layer.features_of(safe_cats, safe_numeric, v5_tables, dc.JaxOps())
        feats = dict(calc_features)
        index = feats.pop('index')
        feats, index = v5_layer.jax_inputs(feats, index)
        x = x + v5_layer.jax_apply(v5_params, feats, index, dtype=compute_dtype)
    x = j.where(safe_mask[..., None], x, 0)
    for layer in range(c.layers):
        p = f'encoder.layers.{layer}.'; a = norm(x, p + 'norm1')
        packed = (dot(a, params[p + 'self_attn.in_proj_weight'].T)
            + params[p + 'self_attn.in_proj_bias'].astype(dtype).astype(j.float32)).astype(dtype)
        q, k, v = [part.reshape((b, 29, c.attention_heads, c.width // c.attention_heads)).transpose((0, 2, 1, 3))
            for part in j.split(packed, 3, axis=-1)]
        scores = dot(q, k.swapaxes(-1, -2)) / j.sqrt(j.asarray(c.width // c.attention_heads, j.float32))
        weights = jax.nn.softmax(j.where(safe_mask[:, None, None, :], scores, -j.inf), axis=-1)
        attended = dot(weights, v).astype(dtype).transpose((0, 2, 1, 3)).reshape((b, 29, c.width))
        x = x + linear(attended, p + 'self_attn.out_proj').astype(j.float32)
        a = norm(x, p + 'norm2'); update = j.zeros_like(x)
        for expert in range(3):
            indices = np.asarray([i for i, role in enumerate(EXPERT_ROLES) if role == expert], np.int32)
            prefix = p + f'role_experts.experts.{expert}.'
            z = jax.nn.gelu(linear(a[:, indices], prefix + '0'), approximate=False)
            update = update.at[:, indices].set(linear(z, prefix + '2').astype(j.float32))
        x = j.where(safe_mask[..., None], x + update, 0)
    encoded = j.where(safe_mask[..., None], norm(x, 'final_norm'), 0)
    mean = j.sum(encoded * (safe_mask.astype(j.float32) / j.sum(safe_mask, axis=-1, keepdims=True))[..., None], axis=1)
    policy = linear(encoded[:, 13:22], 'policy_head')[..., 0]
    if c.treatment:
        attention_scores = dot(encoded, params['value_query']).astype(dtype).astype(j.float32) / j.sqrt(j.asarray(c.width, j.float32))
        attention_weights = jax.nn.softmax(j.where(safe_mask, attention_scores, -j.finfo(j.float32).max), axis=-1)
        pooled = j.sum(encoded * attention_weights[..., None].astype(encoded.dtype), axis=1)
        logits = linear(jax.nn.gelu(linear(jax.nn.gelu(linear(pooled, 'value_head.0'), approximate=False),
            'value_head.2'), approximate=False), 'value_head.4')
        value = j.sum(jax.nn.softmax(logits.astype(j.float32), axis=-1) * params['value_centers'], axis=-1)
        logits = j.where(valid[:, None], logits.astype(j.float32), j.nan)
    else:
        logits = None
        value = j.tanh(linear(mean, 'value_head')[..., 0]).astype(j.float32)
    return Output(j.where(valid[:, None], policy.astype(j.float32), j.nan),
        j.where(valid, value, j.nan), logits, valid)
