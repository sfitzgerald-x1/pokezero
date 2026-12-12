"""Registered policy-only v5 reply models: arms, base loading and type folding.

The acting model and the legacy reply trainers are unchanged. A reply model is a
digest-bound v5 base plus an additive, zero-initialized opponent-type table
indexed by (type, token role). Value and auxiliary heads are frozen; only the
policy objective trains. A selected type is exported by folding its table row
into the ordinary token-role embedding, so serving needs no added input.

Calculator handling is explicit. A registered fit carries the base's complete
calculator layer, and the dataset must declare the identical calculator. Only a
diagnostic fit may detach a calculator-on base's layer to read a calculator-off
dataset; such a model is never registered or serveable as a candidate.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

TYPES = ('unknown', 'unrated', 'below_1200', '1200_1499', '1500_plus', 'foulplay')
FOULPLAY = TYPES.index('foulplay')
GENDER_COLUMNS = (34, 35)
PREFIX_TOKENS = 23
REPLY_SCHEMA = 'pokezero.reply.v5.2'
FROZEN_PREFIXES = ('value_', 'opponent_semantic_head', 'hidden_species_head', 'hidden_variant_head',
                   'survival_head', 'final_hp_head')
MODES = ('registered', 'diagnostic')


class ReplyError(ValueError):
    """A reply model, recipe or artifact violates its registered contract."""


def require(ok, message):
    if not ok:
        raise ReplyError(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_sha256(path):
    return sha_bytes(Path(path).read_bytes())


@dataclass(frozen=True)
class Arm:
    """One registered arm recipe. Seed, precision and schedule are shared (RECIPE)."""
    name: str
    domain: str              # rows the arm fits on: human, foulplay or unified
    lr: float                # AdamW trunk rate
    type_lr: float | None    # None: no type table (the arm fits one opponent population)
    type_dropout: float      # probability a row's type is replaced by unknown during fitting
    epochs: int = 8
    batch_size: int = 512
    weight_decay: float = 0.01
    layers: int | None = None        # None keeps the base's dimension
    expert_width: int | None = None
    width: int | None = None

    def document(self):
        return dict(name=self.name, domain=self.domain, lr=self.lr, type_lr=self.type_lr,
                    type_dropout=self.type_dropout, epochs=self.epochs, batch_size=self.batch_size,
                    weight_decay=self.weight_decay, layers=self.layers, expert_width=self.expert_width,
                    width=self.width)


# Registered recipes. FP-v5 declares no type table, so its served function is the
# same in every mode. H-v5 shares U-v5's rates and type dropout, so its unknown
# (generic) mode is learned rather than left at the zero-initialized row.
ARMS = MappingProxyType({
    'FP-v5': Arm('FP-v5', 'foulplay', 2e-5, None, 0.0),
    'H-v5': Arm('H-v5', 'human', 6e-5, 3e-4, 0.15),
    'U-v5': Arm('U-v5', 'unified', 6e-5, 3e-4, 0.15),
    'U6-v5': Arm('U6-v5', 'unified', 6e-5, 3e-4, 0.15, layers=6, expert_width=2048, width=512),
})

RECIPE = MappingProxyType(dict(
    seed=0, optimizer='AdamW', betas=(0.9, 0.999), eps=1e-8, clip_grad_norm=1.0, dtype='float32',
    tf32=False, warmup_fraction=0.05, final_scale=0.1, validate_every=300,
    schedule='linear-warmup-ceil-5pct-updates-then-cosine-to-0.1-at-last-applied-update',
    selection='full-label-validation-nll-equal-domain-mean-strict-earlier-tie',
    objective='masked-legal-nll-full-plus-any-legal-move-partial'))


def arm(name):
    require(type(name) is str and name in ARMS, 'registered arm name required')
    return ARMS[name]


def build(base, *, typed):
    """Zero-initialized type conditioning; prefix gender cells are zero at every boundary."""
    import torch
    require(type(typed) is bool, 'explicit typed declaration required')

    class Reply(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.typed = typed
            self.type_embedding = torch.nn.Parameter(
                torch.zeros(len(TYPES), 16, base.config.width), requires_grad=typed)
            for name, parameter in base.named_parameters():
                if name.startswith(FROZEN_PREFIXES):
                    parameter.requires_grad_(False)

        def forward(self, tensors, opponent_type):
            from pokezero import v5_calc_model
            from .v5_reply_augmentation import CALC_TOKEN_ORDER
            b = self.base
            cat, num, roles, mask = (tensors[k][:, 0] for k in
                                    ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'))
            num = num.clone()
            num[:, :PREFIX_TOKENS, list(GENDER_COLUMNS)] = 0
            x = (b.category_embedding(cat).sum(-2) + b.numeric_projection(num)
                 + b.token_type_embedding(roles) + b.history_position_embedding.weight[0])
            if self.typed:
                x = x + self.type_embedding[opponent_type[:, None], roles]
            features = v5_calc_model.batch_inputs(tensors)
            if hasattr(b, v5_calc_model.MODULE):
                if features is None:
                    raise ReplyError('calculator-on reply requires prepared calculator inputs')
                calculated = b.v5_calc(*features).to(x.dtype)
                if CALC_TOKEN_ORDER in tensors:
                    order = tensors[CALC_TOKEN_ORDER]
                    calculated = calculated.gather(1, order[:, :, None].expand_as(calculated))
                x = x + calculated
            elif features is not None:
                raise ReplyError('calculator inputs supplied to a calculator-off reply')
            x = x.masked_fill(~mask[..., None], 0)
            encoded = b.final_norm(b.encoder(x, mask)).masked_fill(~mask[..., None], 0)
            return b.policy_head(encoded[:, 13:22]).squeeze(-1)

    return Reply()


def _dimension(value, name):
    require(type(value) is int and value > 0, 'positive integer ' + name + ' required')
    return value


def load_base(checkpoint, *, expected_sha256, arm_name, calculator, mode):
    """Validate the complete original checkpoint first; only then expand or detach.

    ``calculator`` is the dataset's declared calculator (None when off). A
    registered fit requires it to equal the base's declaration. A diagnostic
    fit may read a calculator-off dataset with a calculator-on base by detaching
    the layer; the returned description says so and the export inherits it.
    """
    import torch
    from dataclasses import replace
    from pokezero import v5_calc_model as layer
    from pokezero.checkpoint_self_moves import checked_checkpoint, resolve_self_moves
    from pokezero.posterior_law_flag import read_declaration
    from pokezero.v5_model import V5ModelConfig, build_v5_model
    from . import v5_model
    require(mode in MODES, 'explicit fit mode required')
    recipe = arm(arm_name)
    require(type(expected_sha256) is str and len(expected_sha256) == 64, 'base checkpoint digest required')
    checked = checked_checkpoint(checkpoint, expected_checkpoint_sha256=expected_sha256)
    payload = checked.payload; metadata = payload['metadata']
    self_moves = resolve_self_moves(checked)
    require('damage_calc' not in metadata, 'legacy calculator is not a v5 reply base')
    old = V5ModelConfig.from_metadata(metadata['model'])
    require(v5_model._sha(old.metadata()) == v5_model._sha(metadata['model']), 'exact original model metadata required')
    declared = metadata.get(layer.METADATA_KEY)
    # 1. The complete original parameter contract, before any expansion.
    expected = dict(v5_model.shapes(old, include_auxiliary=True))
    if declared is not None:
        layer.check_declaration(declared, layer.tables_from_payload(payload))
        expected.update(layer.parameter_shapes(old.width))
    else:
        require(layer.TABLES_KEY not in payload, 'undeclared calculator tables in base')
    source = payload['state_dict']
    require(isinstance(source, dict) and set(source) == set(expected), 'base checkpoint tensor inventory differs')
    for name, shape in expected.items():
        value = source[name]
        require(torch.is_tensor(value) and value.dtype == torch.float32 and tuple(value.shape) == tuple(shape)
                and bool(torch.isfinite(value).all()), 'finite float32 original tensor required: ' + name)
    edges = torch.linspace(-1, 1, old.value_bins + 1)
    require(torch.equal(source['value_centers'], (edges[:-1] + edges[1:]) / 2), 'original value centers required')
    # 2. Only the arm's authorized expansion axes.
    width = old.width if recipe.width is None else _dimension(recipe.width, 'width')
    require(width == old.width, 'capacity arm requires the base width; width expansion is not authorized')
    layers = old.layers if recipe.layers is None else _dimension(recipe.layers, 'layers')
    experts = old.expert_width if recipe.expert_width is None else _dimension(recipe.expert_width, 'expert width')
    require(layers >= old.layers and experts >= old.expert_width, 'capacity arm may only add layers and expert units')
    # 3. Calculator agreement.
    if calculator is not None:
        require(declared is not None and calculator == declared, 'dataset calculator differs from the base declaration')
        attached = True
    elif declared is not None:
        require(mode == 'diagnostic', 'a registered fit cannot detach the base calculator')
        attached = False
    else:
        attached = False
    config = replace(old, layers=layers, expert_width=experts)
    base = build_v5_model(config, enable_v5=True)
    if attached:
        layer.attach(base, declared)
    state = base.state_dict()
    for name, value in source.items():
        if name.startswith(layer.PARAM_PREFIX) and not attached:
            continue
        target = state[name]
        if tuple(target.shape) == tuple(value.shape):
            state[name] = value.clone()
        elif '.role_experts.experts.' in name:
            # New hidden units keep their fresh incoming weights; their outgoing
            # weights start at zero, so the initial function is unchanged.
            widened = target.clone() if name.endswith(('.0.weight', '.0.bias')) else torch.zeros_like(target)
            widened[tuple(slice(0, n) for n in value.shape)] = value
            state[name] = widened
        else:
            raise ReplyError('unsupported capacity expansion: ' + name)
    for index in range(old.layers, layers):
        prefix = f'encoder.layers.{index}.'
        for name in state:
            if name.startswith(prefix) and ('.self_attn.out_proj.' in name or (
                    '.role_experts.experts.' in name and name.endswith(('.2.weight', '.2.bias')))):
                state[name].zero_()
    base.load_state_dict(state, strict=True)
    law = read_declaration(metadata, context='reply base')
    description = dict(checkpoint_sha256=checked.sha256, metadata_sha256=payload['metadata_sha256'],
        original=dict(width=old.width, layers=old.layers, expert_width=old.expert_width),
        architecture=dict(width=width, layers=layers, expert_width=experts),
        self_moves=self_moves, set_posterior_law=law[0], set_posterior_law_sha256=law[1],
        category_vocabulary_sha256=old.category_vocabulary_sha256, category_vocab_size=old.category_vocab_size,
        label_vocabulary_sha256=old.label_vocabulary.sha256,
        base_calculator=copy.deepcopy(declared), calculator_attached=attached)
    return base, payload, description


def fold_state(reply, opponent_type):
    """Fold one opponent type into token-role embeddings, without mutating training."""
    require(type(opponent_type) is int and 0 <= opponent_type < len(TYPES), 'explicit known opponent type required')
    state = {k: v.detach().cpu().clone() for k, v in reply.base.state_dict().items()}
    if reply.typed:
        state['token_type_embedding.weight'] += reply.type_embedding[opponent_type].detach().cpu()
    return state


def inference_payload(base_payload, *, calculator_attached):
    """Public inference metadata only; a detached calculator leaves nothing behind."""
    from pokezero import v5_calc_model, posterior_law_flag
    allowed = ['schema', 'training_schema', 'observation_schema', 'source_contract',
               'source_contract_sha256', 'category_vocabulary_sha256', 'label_vocabulary_sha256',
               'self_moves', posterior_law_flag.KEY, posterior_law_flag.SHA_KEY]
    if calculator_attached:
        allowed.append(v5_calc_model.METADATA_KEY)
    metadata = {key: copy.deepcopy(base_payload['metadata'][key]) for key in allowed if key in base_payload['metadata']}
    tables = {}
    if calculator_attached:
        tables[v5_calc_model.TABLES_KEY] = copy.deepcopy(base_payload[v5_calc_model.TABLES_KEY])
    return metadata, tables


def write_inference(reply, base_payload, out, *, opponent_type, declaration, calculator_attached):
    """Standalone inference checkpoint plus the ordinary v5 archive with a reply marker.

    The ordinary exporter validates the architecture, namespaces and calculator
    declaration; only the reply declaration is added to the archive metadata.
    Returns the archive metadata receipt. Callers stage ``out`` and publish it.
    """
    import io
    import torch
    from . import v5_model
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    checkpoint, archive = out/'reply.pt', out/'reply.npz'
    metadata, payload = inference_payload(base_payload, calculator_attached=calculator_attached)
    metadata['model'] = reply.base.config.metadata()
    metadata['reply'] = copy.deepcopy(declaration)
    payload.update(metadata=metadata, metadata_sha256=v5_model._sha(metadata),
                   state_dict=fold_state(reply, opponent_type))
    buffer = io.BytesIO(); torch.save(payload, buffer)
    with checkpoint.open('xb') as stream:
        stream.write(buffer.getvalue())
    digest = sha_bytes(buffer.getvalue())
    require(metadata.get('self_moves') is True, 'reply base must carry an ON self-moves declaration')
    v5_model.export(checkpoint, archive, expected_checkpoint_sha256=digest, enable_v5=True)
    with np.load(archive, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(arrays['metadata_json'].tobytes())
    meta['extra'] = copy.deepcopy(declaration)
    arrays['metadata_json'] = np.frombuffer(canonical(meta), np.uint8)
    blob = io.BytesIO(); np.savez_compressed(blob, **arrays)
    staged = archive.with_suffix('.npz.partial'); staged.write_bytes(blob.getvalue()); staged.replace(archive)
    return dict(checkpoint_sha256=digest, archive_sha256=sha_bytes(blob.getvalue()))
