"""The v6 training and evaluation entry points: one optimizer step, one evaluation pass, and the v6 checkpoint.

Each takes a model built under an admission (``v6_model.build_v6_model``) and runs the gate again for its own purpose.
A batch is a ``V6Batch`` written under exactly the model's declaration; its category and label vocabularies and its row
count are compared with the caller's, which the store reader cannot do. There is no v6 trainer loop here: collection
rounds, opponent pools, schedules and run records remain v5's.

With ``labels.appended.v1`` declared, a batch comes with one ``OpponentLabels``: the opponent action of every decision of
the batch, named by decision address and bound to the declaration and to the complete ordered class list. It is joined to
the batch's rows by address, never by position. The v5 target column of the batch cannot hold an appended class, so it is
used only to check the record: see ``_joined_targets``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import v6_admission as gate
from .v5_contract import DecisionAddress
from .v5_loss import v5_batch_to_torch, v5_loss
from .v5_model import MODEL_INPUTS
from .v6_data import V6Batch
from .v6_labels import opponent_targets
from .v6_model import TABLE_REFUSAL, V6ModelConfig, build_v6_model, plain_output

CHECKPOINT_SCHEMA = 'pokezero.checkpoint.v6'
BATCH_REFUSAL = 'a v6 batch is read only by a model of its own declaration, vocabularies and row count'
LABEL_REFUSAL = 'opponent labels name every decision of the batch once, by address, under the model\'s own classes'
CONTRADICTION = 'the opponent label of a decision contradicts its plain v5 label'


@dataclass(frozen=True)
class OpponentLabels:
    """The opponent action of each of a set of decisions. Built by ``opponent_labels``; every field is an immutable tuple
    of plain values, checked here."""
    declaration_sha256: str
    classes: tuple      # the complete class list in order: every plain class, then the appended ones
    addresses: tuple    # ((stream, frame, owner), ...), each once
    labelled: tuple     # (bool, ...): whether the action of that decision is known
    targets: tuple      # (int, ...): its class index; -1 exactly where it is not known

    def __post_init__(self):
        if any(type(value) is not tuple for value in (self.classes, self.addresses, self.labelled, self.targets)):
            raise ValueError(f'{LABEL_REFUSAL}: every column is a tuple')
        if type(self.declaration_sha256) is not str or any(type(name) is not str for name in self.classes) or (
                len(set(self.classes)) != len(self.classes)):
            raise ValueError(f'{LABEL_REFUSAL}: a declaration digest and distinct class names are required')
        if not len(self.addresses) == len(self.labelled) == len(self.targets):
            raise ValueError(f'{LABEL_REFUSAL}: one address, availability and target per decision')
        for address in self.addresses:
            if type(address) is not tuple or len(address) != 3:
                raise ValueError(f'{LABEL_REFUSAL}: an address is (stream, frame, owner)')
            DecisionAddress(*address)   # its exact types and domain
        if len(set(self.addresses)) != len(self.addresses):
            raise ValueError(f'{LABEL_REFUSAL}: a decision address repeats')
        for known, target in zip(self.labelled, self.targets):
            if type(known) is not bool or type(target) is not int or not (
                    0 <= target < len(self.classes) if known else target == -1):
                raise ValueError(f'{LABEL_REFUSAL}: a known action has a class index, an unknown one has -1')


def opponent_labels(config, addresses, actions):
    """The ``OpponentLabels`` of decisions under a model configuration: one ``DecisionAddress`` and one class name
    (``'MOVE:<id>'``, ``'SWITCH:<species>'``, or None when the action is not known) each. A name without a class is
    refused."""
    if type(config) is not V6ModelConfig:
        raise ValueError('a v6 model configuration is required')
    addresses, actions = tuple(addresses), tuple(actions)
    if any(type(address) is not DecisionAddress for address in addresses):
        raise ValueError(f'{LABEL_REFUSAL}: typed decision addresses are required')
    classes = config.opponent_classes
    return OpponentLabels(config.admission.declaration_sha256, classes,
                          tuple((a.stream, a.frame, a.owner) for a in addresses),
                          tuple(action is not None for action in actions),
                          tuple(opponent_targets(classes, actions).tolist()))


def _joined_targets(labels, batch, config):
    """int64 ``[rows]`` class indices in the batch's row order, -1 for no label; None when the declaration has no appended
    class. Refused: a record of another declaration or class order, a decision of the batch without an entry, an entry
    for no decision of the batch, and a disagreement with the batch's plain label. The two agree when both are unknown,
    when both name the same plain class, or when the record names an appended class and the plain label is absent."""
    if 'labels.appended.v1' not in config.declaration.v6_keys:
        if labels is not None:
            raise ValueError('separate opponent labels are read only with labels.appended.v1')
        return None
    if type(labels) is not OpponentLabels:
        raise ValueError(f'{LABEL_REFUSAL}: an OpponentLabels record is required')
    if labels.declaration_sha256 != config.admission.declaration_sha256:
        raise ValueError(f'{LABEL_REFUSAL}: the record was made under another declaration')
    if labels.classes != config.opponent_classes:
        raise ValueError(f'{LABEL_REFUSAL}: the record has another class order')
    columns = batch.v6_base.v5_columns
    rows = [(a['stream'], a['frame'], a['owner']) for a in columns['addresses']]
    if len(set(rows)) != len(rows):
        raise ValueError(f'{LABEL_REFUSAL}: two rows of the batch share an address')
    held = dict(zip(labels.addresses, labels.targets))
    missing, extra = sorted(set(rows) - set(held)), sorted(set(held) - set(rows))
    if missing or extra:
        raise ValueError(f'{LABEL_REFUSAL}: decisions without a label entry {missing[:3]}, entries for no decision '
                         f'{extra[:3]}')
    joined = np.array([held[row] for row in rows], np.int64)
    known = np.asarray(columns['opponent_semantic_action_target_mask'])
    stated = np.where(known, np.asarray(columns['opponent_semantic_action_targets']), -1)
    plain = np.where(joined < len(config.base.label_vocabulary.opponent_classes), joined, -1)   # an appended class: -1
    wrong = np.flatnonzero(plain != stated)
    if len(wrong):
        raise ValueError(f'{CONTRADICTION}: {[rows[row] for row in wrong[:3]]}')
    return joined


def _checked_model(model, *purposes):
    config = getattr(model, 'config', None)
    if type(config) is not V6ModelConfig:
        raise ValueError('a v6 model is required')
    gate.require(config.admission, *purposes)
    return config


def batch_tensors(batch, config, *, expected_rows, device='cpu'):
    """(v5 tensors, block tensors) of a ``V6Batch``, after comparing it with the model and the caller's row count."""
    import torch
    if type(batch) is not V6Batch:
        raise ValueError('a V6Batch is required')
    batch._verified()
    stated = (config.admission.declaration_sha256, config.base.category_vocabulary_sha256,
              config.base.label_vocabulary.sha256, expected_rows)
    held = (batch.v6_declaration.v6_digest, batch.v6_category_vocabulary_sha256, batch.v6_label_vocabulary_sha256,
            batch.v6_rows)
    if type(expected_rows) is not int or held != stated:
        raise ValueError(f'{BATCH_REFUSAL}: batch {held}, expected {stated}')
    tensors = v5_batch_to_torch(batch.v6_base, config.base, device=device, training=True)
    blocks = {key: torch.from_numpy(batch.v6_block(key).copy()).to(device) for key in batch.v6_keys}
    return tensors, blocks


def _loss(output, tensors, config, loss_config, targets):
    """The v5 loss of the output. With ``labels.appended.v1`` the opponent-move term is taken over every class, plain
    and appended, from ``targets``: what ``_joined_targets`` returned for this batch, as a tensor. Private, because a
    bare target array says nothing about whose decisions it labels."""
    import torch
    if targets is None:
        return v5_loss(output, tensors, config.base, loss_config)
    plain_mask = tensors['opponent_semantic_action_target_mask']
    weights = tensors['training_weights'].detach()
    rows = (targets >= 0) & (weights > 0)
    without = dict(tensors, opponent_semantic_action_target_mask=torch.zeros_like(plain_mask))
    total, metrics = v5_loss(plain_output(output, config), without, config.base, loss_config)
    logits = output.opponent_semantic_logits
    if rows.any():
        terms = torch.nn.functional.cross_entropy(logits[rows].float(), targets[rows], reduction='none')
        if not torch.isfinite(terms).all():
            raise ValueError('nonfinite active loss term: opponent_action_loss')
        opponent = (terms * weights[rows]).sum() / weights[rows].sum()
    else:
        opponent = logits.reshape(-1)[:0].sum()
    total = total + loss_config.auxiliary_weight * opponent
    metrics.update(opponent_action_loss=float(opponent.detach()), opponent_action_loss_count=int(rows.sum()),
                   loss=float(total.detach()))
    return total, metrics


def _run(model, config, batch, loss_config, expected_rows, labels):
    import torch
    device = next(model.parameters()).device
    tensors, blocks = batch_tensors(batch, config, expected_rows=expected_rows, device=device)
    targets = _joined_targets(labels, batch, config)
    output = model(blocks=blocks, include_auxiliary=config.base.treatment, **{name: tensors[name] for name in MODEL_INPUTS})
    return _loss(output, tensors, config, loss_config, None if targets is None else torch.from_numpy(targets).to(device))


def train_step(model, batch, optimizer, loss_config, *, expected_rows, labels=None):
    """One optimizer step on one batch; returns the loss metrics. Admitted for training only. ``labels`` is the batch's
    ``OpponentLabels``, required exactly when ``labels.appended.v1`` is declared."""
    config = _checked_model(model, 'training')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total, metrics = _run(model, config, batch, loss_config, expected_rows, labels)
    total.backward()
    optimizer.step()
    return metrics


def evaluate(model, batch, loss_config, *, expected_rows, labels=None):
    """The loss metrics of one batch without a gradient. Admitted for training or evaluation."""
    import torch
    config = _checked_model(model, 'training', 'evaluation')
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return _run(model, config, batch, loss_config, expected_rows, labels)[1]
    finally:
        model.train(was_training)


def _metadata_bytes(config):
    return json.dumps(config.metadata(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def save_checkpoint(path, model):
    """Write a v6 checkpoint (``path`` must not exist) and return its SHA-256. No v5 loader accepts its schema."""
    import torch
    config = _checked_model(model, 'training')
    stream = io.BytesIO()
    torch.save(dict(schema=CHECKPOINT_SCHEMA, metadata=_metadata_bytes(config).decode(),
                    state_dict={name: value.detach().cpu() for name, value in model.state_dict().items()}), stream)
    data = stream.getvalue()
    with Path(path).open('xb') as file:
        file.write(data)
    return hashlib.sha256(data).hexdigest()


def _check_state(held, model):
    """A checkpoint's state against the freshly built model's, complete and before any of it is loaded: the same names,
    each a finite float32 tensor of the same shape, and the model's own fixed tables (property table, value centers).
    ``load_state_dict`` alone would convert a dtype silently and load a NaN."""
    import torch
    expected = model.state_dict()
    if type(held) is not dict or set(held) != set(expected):
        raise ValueError('v6 tensor keys differ from the declared architecture')
    for name, wanted in expected.items():
        value = held[name]
        if (type(value) is not torch.Tensor or value.layout != torch.strided or value.dtype != torch.float32
                or value.shape != wanted.shape or not torch.isfinite(value).all()):
            raise ValueError('finite float32 checkpoint tensor shape required: ' + name)
    if 'property_table' in expected and not torch.equal(held['property_table'], expected['property_table']):
        raise ValueError(TABLE_REFUSAL)
    if not torch.equal(held['v5.value_centers'], expected['v5.value_centers']):
        raise ValueError('original v5 value-bin centers required')


def load_checkpoint(path, config, *, expected_checkpoint_sha256):
    """A v6 model from a checkpoint whose bytes the caller names, built from the CALLER's configuration (and so its
    admission and vocabulary) and refused unless the checkpoint was written under exactly that configuration."""
    import torch
    if type(config) is not V6ModelConfig:
        raise ValueError('a v6 model configuration is required')
    gate.require(config.admission, *gate.PURPOSES)
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_checkpoint_sha256:
        raise ValueError('the v6 checkpoint is not the one the caller expects')
    payload = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if type(payload) is not dict or payload.get('schema') != CHECKPOINT_SCHEMA:
        raise ValueError('a v6 checkpoint is required')
    if payload.get('metadata') != _metadata_bytes(config).decode():
        raise ValueError('the v6 checkpoint was written under another configuration or declaration')
    model = build_v6_model(config, enable_v6=True)
    _check_state(payload.get('state_dict'), model)
    model.load_state_dict(payload['state_dict'], strict=True)
    return model
