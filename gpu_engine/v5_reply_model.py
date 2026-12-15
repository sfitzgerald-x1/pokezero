"""Supervised, policy-only v5 reply models with foldable opponent types.

The acting model and the legacy reply trainers are unchanged. Calculator inputs
are prepared alongside the observations, not replaced with a cheaper feature set.
A folded export is an ordinary v5 archive with an explicit reply declaration.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np

TYPES = ('unknown', 'unrated', 'below_1200', '1200_1499', '1500_plus', 'foulplay')
GENDER_COLUMNS = (34, 35)
REPLY_SCHEMA = 'pokezero.reply.v5'


def build(base, *, typed=True):
    """Zero-initialized type conditioning; gender is excluded at every boundary."""
    import torch

    class Reply(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.typed = bool(typed)
            self.type_embedding = torch.nn.Parameter(torch.zeros(len(TYPES), 16, base.config.width), requires_grad=typed)
            for name, parameter in base.named_parameters():
                if name.startswith(('value_', 'opponent_semantic_head', 'hidden_species_head',
                                    'hidden_variant_head', 'survival_head', 'final_hp_head')):
                    parameter.requires_grad_(False)

        def forward(self, tensors, opponent_type):
            from pokezero import v5_calc_model
            b = self.base
            cat, num, roles, mask = (tensors[k][:, 0] for k in
                                    ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'))
            num = num.clone()
            num[:, :23, list(GENDER_COLUMNS)] = 0
            x = (b.category_embedding(cat).sum(-2) + b.numeric_projection(num)
                 + b.token_type_embedding(roles) + b.history_position_embedding.weight[0])
            if self.typed:
                x = x + self.type_embedding[opponent_type[:, None], roles]
            if hasattr(b, 'v5_calc'):
                features = v5_calc_model.batch_inputs(tensors)
                if features is None:
                    raise ValueError('reply training requires prepared full calculator inputs')
                calculated = b.v5_calc(*features).to(x.dtype)
                from .v5_reply_augmentation import CALC_TOKEN_ORDER
                if CALC_TOKEN_ORDER in tensors:
                    order = tensors[CALC_TOKEN_ORDER]
                    calculated = calculated.gather(1, order[:, :, None].expand_as(calculated))
                x = x + calculated
            x = x.masked_fill(~mask[..., None], 0)
            encoded = b.final_norm(b.encoder(x, mask)).masked_fill(~mask[..., None], 0)
            return b.policy_head(encoded[:, 13:22]).squeeze(-1)

    return Reply()


def load_base(checkpoint, *, expected_sha256, layers=None, expert_width=None, off_provenance=None):
    """Load a digest-bound v5 base without its optimizer or private trainer state."""
    from pokezero.checkpoint_self_moves import checked_checkpoint, resolve_self_moves
    from pokezero.v5_model import V5ModelConfig, build_v5_model
    from pokezero import v5_calc_model
    from . import v5_model
    from dataclasses import replace
    import torch

    checked = checked_checkpoint(checkpoint, expected_checkpoint_sha256=expected_sha256)
    payload = checked.payload
    metadata = payload.get('metadata', {})
    if (metadata.get('schema') != v5_model.CHECKPOINT_SCHEMA
            or payload.get('metadata_sha256') != v5_model._sha(metadata)
            or metadata.get('source_contract_sha256') != v5_model._sha(v5_model.contract.contract_descriptor())):
        raise ValueError('intact same-contract v5 checkpoint required')
    resolve_self_moves(checked, off_provenance=off_provenance)
    old = V5ModelConfig.from_metadata(metadata['model'])
    config = replace(old, layers=layers or old.layers, expert_width=expert_width or old.expert_width)
    if config.layers < old.layers or config.expert_width < old.expert_width:
        raise ValueError('capacity warm start can only expand layers and experts')
    base = build_v5_model(config, enable_v5=True)
    if 'damage_calc' in metadata:
        raise ValueError('legacy calculator not supported by the v5 reply trainer')
    if v5_calc_model.METADATA_KEY in metadata:
        declared = metadata[v5_calc_model.METADATA_KEY]
        v5_calc_model.check_declaration(declared, v5_calc_model.tables_from_payload(payload))
        v5_calc_model.attach(base, declared)
    state = base.state_dict()
    source = payload['state_dict']
    if set(source) != set(v5_model.shapes(old, include_auxiliary=True)) | (
            set(v5_calc_model.layer_keys(old.width)) if hasattr(base, 'v5_calc') else set()):
        raise ValueError('base checkpoint tensor keys differ')
    for name, value in source.items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('finite fp32 base weights required')
        if state[name].shape == value.shape:
            state[name] = value.clone()
        elif '.role_experts.experts.' in name:
            # Keep new input units live, but zero their outgoing weights so the
            # initial function is unchanged and those units can receive gradients.
            target = state[name].clone() if name.endswith(('.0.weight', '.0.bias')) else torch.zeros_like(state[name])
            target[tuple(slice(0, n) for n in value.shape)] = value
            state[name] = target
        else:
            raise ValueError('unsupported capacity expansion: ' + name)
    for layer in range(old.layers, config.layers):
        prefix = f'encoder.layers.{layer}.'
        for name in state:
            if name.startswith(prefix) and ('.self_attn.out_proj.' in name or
                    '.role_experts.experts.' in name and name.endswith(('.2.weight', '.2.bias'))):
                state[name].zero_()
    base.load_state_dict(state, strict=True)
    return base, payload


def fold_state(reply, opponent_type):
    """Fold one opponent type into token-role embeddings, without mutating training."""
    if type(opponent_type) is not int or not 0 <= opponent_type < len(TYPES):
        raise ValueError('explicit known opponent type required')
    state = {k: v.detach().cpu().clone() for k, v in reply.base.state_dict().items()}
    if reply.typed:
        state['token_type_embedding.weight'] += reply.type_embedding[opponent_type].detach().cpu()
    return state


def inference_payload(base_payload):
    from pokezero import v5_calc_model, posterior_law_flag
    allowed = ('schema', 'training_schema', 'observation_schema', 'source_contract',
               'source_contract_sha256', 'category_vocabulary_sha256', 'label_vocabulary_sha256',
               'self_moves', posterior_law_flag.KEY, posterior_law_flag.SHA_KEY, v5_calc_model.METADATA_KEY)
    metadata = {key: copy.deepcopy(base_payload['metadata'][key]) for key in allowed if key in base_payload['metadata']}
    tables = {key: copy.deepcopy(base_payload[key]) for key in (v5_calc_model.TABLES_KEY,) if key in base_payload}
    return metadata, tables


def export(reply, base_payload, out, *, opponent_type=0, training_receipt=None):
    """Publish an atomic export; diagnostics never claim completed augmentation."""
    from .v5_reply_augmentation import POLICY
    bench_shuffled = training_receipt is not None
    if bench_shuffled and (training_receipt.get('signature', {}).get('bench_augmentation') != POLICY
            or type(training_receipt.get('steps')) is not int or training_receipt['steps'] <= 0
            or training_receipt.get('bench_shuffle_updates') != training_receipt['steps']):
        raise ValueError('completed bench-augmentation training receipt required')
    import tempfile
    target = Path(out)
    fingerprint = hashlib.sha256()
    fingerprint.update(json.dumps(dict(bench_shuffled=bench_shuffled), sort_keys=True).encode())
    fingerprint.update(json.dumps(reply.base.config.metadata(), sort_keys=True).encode())
    metadata, tables = inference_payload(base_payload)
    fingerprint.update(json.dumps(metadata, sort_keys=True).encode())
    def bind(value):
        if isinstance(value, dict):
            for key, child in sorted(value.items()):
                fingerprint.update(str(key).encode()); bind(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                bind(child)
        else:
            array = value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
            fingerprint.update(str(array.dtype).encode()); fingerprint.update(str(array.shape).encode())
            fingerprint.update(array.tobytes())
    bind(tables)
    for name, tensor in sorted(fold_state(reply, opponent_type).items()):
        fingerprint.update(name.encode()); fingerprint.update(tensor.numpy().tobytes())
    identity = fingerprint.hexdigest()
    if target.exists():
        receipt = json.loads((target / 'export.json').read_text())
        if (receipt.get('reply_state_sha256') != identity
                or receipt.get('extra', {}).get('opponent_type') != TYPES[opponent_type]
                or hashlib.sha256((target / 'reply.pt').read_bytes()).hexdigest() != receipt['checkpoint_sha256']
                or hashlib.sha256((target / 'reply.npz').read_bytes()).hexdigest() != receipt['weights_archive_sha256']):
            raise ValueError('existing reply export differs or is incomplete')
        return receipt
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.reply-export-', dir=target.parent) as temporary:
        staged = Path(temporary) / 'complete'
        receipt = _export(reply, base_payload, staged, opponent_type=opponent_type, bench_shuffled=bench_shuffled)
        receipt['reply_state_sha256'] = identity
        (staged / 'export.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
        staged.rename(target)
    return json.loads((target / 'export.json').read_text())


def _export(reply, base_payload, out, *, opponent_type=0, bench_shuffled=False):
    """Build a standalone inference checkpoint, without unrelated trainer state."""
    import torch
    from pokezero.checkpoint_self_moves import _writer_receipt, off_from_receipt
    from . import v5_model
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, archive = out / 'reply.pt', out / 'reply.npz'
    metadata, payload = inference_payload(base_payload)
    metadata['model'] = reply.base.config.metadata()
    metadata['model_training'] = False
    declaration = dict(schema=REPLY_SCHEMA, policy_only=True, view='b', gender_blind=True,
                       bench_shuffled=bench_shuffled, opponent_type=TYPES[opponent_type])
    metadata['reply'] = declaration
    payload.update(metadata=metadata, metadata_sha256=v5_model._sha(metadata), state_dict=fold_state(reply, opponent_type))
    with checkpoint.open('xb') as stream:
        torch.save(payload, stream)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    encoding = _writer_receipt(checkpoint, checkpoint_sha256=digest, metadata_sha256=payload['metadata_sha256'],
                               self_moves=metadata.get('self_moves', False))
    # The ordinary exporter validates every architecture, namespace and calculator
    # declaration. Only a reply marker is added; no parameter is rewritten here.
    receipt = v5_model.export(checkpoint, archive, expected_checkpoint_sha256=digest, enable_v5=True,
                              off_provenance=None if metadata.get('self_moves') else off_from_receipt(encoding))
    with np.load(archive, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(arrays['metadata_json'].tobytes())
    meta['extra'] = declaration
    arrays['metadata_json'] = np.frombuffer(json.dumps(meta, sort_keys=True, allow_nan=False).encode(), np.uint8)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    temp = archive.with_suffix('.npz.partial')
    temp.write_bytes(buffer.getvalue())
    temp.replace(archive)
    receipt.update(extra=declaration, weights_archive_sha256=hashlib.sha256(buffer.getvalue()).hexdigest())
    (out / 'export.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    return receipt


def load_served(path, *, expected_archive_sha256, expected_checkpoint_sha256, catalog,
                expected_label_vocabulary_sha256, set_posterior_law=None, k1=None, precision='float32'):
    """Load a v5 reply through the actor loader and check its served input contract.

    Root and tree scopes use an independent evaluator, so widths/layers can differ
    from the player. The old actor-bank route still requires equal configurations.
    """
    from . import champion_evaluator as ev
    from pokezero.v5_phasec import category_binding
    model = ev.load_v2(path, expected_archive_sha256=expected_archive_sha256,
                      expected_checkpoint_sha256=expected_checkpoint_sha256,
                      expected_category_vocabulary_sha256=category_binding(catalog.vocabulary),
                      expected_label_vocabulary_sha256=expected_label_vocabulary_sha256, precision=precision)
    declaration = model.meta.get('extra', {})
    if (declaration.get('schema') != REPLY_SCHEMA or declaration.get('policy_only') is not True
            or declaration.get('view') != 'b' or declaration.get('gender_blind') is not True
            or declaration.get('bench_shuffled') is not True or declaration.get('opponent_type') not in TYPES):
        raise ValueError('explicit gender-blind, bench-shuffled v5 reply archive required')
    ev.check_v2_binding(model, catalog)
    ev.check_v2_declarations(model, catalog, set_posterior_law=set_posterior_law, k1=k1)
    return ServedReply(model)


class ServedReply:
    """Gender-blind input boundary, shared by root and below-root calls.

    The belief tail reuses numeric columns, so zeroing the shared projection's
    gender columns would also erase posterior probabilities. Mask only the
    prefix's gender cells, before both the calculator and the trunk read them.
    """
    kind = 'v5-reply'

    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.params, self.config, self.meta = evaluator.params, evaluator.config, evaluator.meta
        self.precision = evaluator.precision

    @property
    def identity(self):
        return ('v5-reply',) + tuple(self.evaluator.identity)

    def view(self, inputs):
        numeric = inputs['numeric_features']
        return dict(inputs, numeric_features=numeric.at[..., :23, 34:36].set(0))

    def __call__(self, params, inputs):
        return self.evaluator(params, self.view(inputs))
