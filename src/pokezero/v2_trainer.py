"""V2-c device-resident v5 trainer: the v5 update math without per-batch host work.

The original cache trainer (``v5_training._update``) is unchanged. This module
trains the same model with the same loss and optimizer recipe from a row store
that already lives on the device, and removes the host work that dominated each
update there: per-batch ``validate_batch``, numpy-to-torch copies, the
per-parameter ``isfinite`` host syncs and single-tensor AdamW.

Public API
----------
``V2Config``            Order, execution mode, optimizer kernel and check interval.
``RowStore`` / ``row_store``  Device-resident row store (DESIGN.md interface), validated once.
``validate_store``      The batch checks of ``forward_v5``/``v5_loss``, vectorized over all rows.
``load_cache_store``    Row store from v5 caches via ``VerifiedCache`` + ``v5_batch_to_torch``.
``BatchOrder``          Deterministic ``ordered``/``shuffled`` batches with an (epoch, step) cursor.
``create``              Scratch runtime with the exact ``v5_training.create`` initialization.
``Trainer``             ``train(store, window=..., max_updates=...)`` -> per-update metrics.
``save_checkpoint`` / ``load_checkpoint``  v5 checkpoint format plus a ``v2`` resume section.
``export_actor``        ``gpu_engine.v5_model.export`` applied to a V2 checkpoint.
``NonFiniteUpdate``     Raised when the device-side finiteness flag trips.

Math. ``mode='reference'`` calls the original ``forward_v5`` and ``v5_loss``.
The other modes call ``forward_unchecked`` and ``static_v5_loss``. Those apply the
same modules and terms in the same order, with fixed shapes. Boolean row
selection becomes masked reductions, and data checks move to ``validate_store``.
Rows with ``training_weight == 0`` take part in no loss term. That lets the
compiled modes pad a short final batch to a static shape without changing the
update. The only changes are reduction order and the optimizer kernel; see
``tests/test_v2_trainer.py`` for the measured sizes.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from . import v5_contract as contract, v5_data, v5_training as v5
from .v2_lr_start import LRStart
from .v2_fused_state import FIXED_ROLE_FP32, token_backward
from .v2_campaign_schedule import CAMPAIGN_TYPES, CampaignSchedule, CampaignStart, CheckpointAnchor, campaign_from_dict
from .v5_contract import MAX_VARIANTS, OBSERVATION_SCHEMA_VERSION_V5, TRAINING_CONTRACT_SCHEMA
from .v5_loss import (BASE_PPO_FIELDS, FLOAT_FIELDS, INTEGER_FIELDS, MASK_FIELDS,
                      SEARCH_FIELDS, V5LossConfig, v5_loss)
from .v5_model import MODEL_INPUTS, TOKEN_ROLES, V5ModelConfig, V5Output, forward_v5, require_v5_bindings

V2_SCHEMA = 'pokezero.v2_trainer.v1'
BINDINGS = ('schema', 'observation_schema', 'category_vocabulary_sha256', 'label_vocabulary_sha256')
ORDERS = ('ordered', 'shuffled')
MODES = ('reference', 'eager', 'compiled', 'cudagraphs')
OPTIMIZERS = ('fused', 'foreach', 'single')
AUXILIARY_TERMS = ('opponent_action_loss', 'hidden_species_loss', 'hidden_variant_loss', 'survival_loss', 'final_hp_loss')
_STABILITY_SUMS = ('_ppo_weight', '_kl_sum', '_clip_sum', '_value_weight', '_target_sum', '_target_square_sum',
                   '_residual_sum', '_residual_square_sum')
_FALLBACK = dict(cudagraphs='compiled', compiled='eager')
_V5_GROUP_FLAGS = dict(foreach=False, fused=None, capturable=False, differentiable=False)
_OUTPUT_FIELDS = tuple(item.name for item in fields(V5Output))


def _torch():
    return v5._torch()


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class NonFiniteUpdate(RuntimeError):
    """A loss, gradient or parameter became non-finite inside a check window."""

    def __init__(self, message, *, first_step, window):
        super().__init__(message)
        self.first_step = first_step
        self.window = window


@dataclass(frozen=True)
class V2Config:
    """V2 execution and learning-rate start choices.

    order: ``ordered`` reproduces the original cache reader: per-segment
        sequential slices with each segment's short last batch. ``shuffled``
        draws one seeded permutation of all rows per epoch.
    order_seed: permutation seed; ``None`` uses ``TrainConfig.seed``.
    mode: ``reference`` (original forward_v5/v5_loss, eager), ``eager``,
        ``compiled`` (torch.compile) or ``cudagraphs`` (torch.compile with
        reduce-overhead). CPU compilation uses ATen kernels for eager numerics.
        A failing compile falls back one level, then to eager.
    optimizer: AdamW kernel: ``fused``, ``foreach`` or ``single`` (the v5 kernel).
    check_interval: updates between host reads of the device finiteness flag.
    pad_partial: pad a short batch to ``batch_size`` with zero-weight rows.
        ``None`` pads only in the compiled modes.
    emulate_precision_casts: have Inductor round fused bf16 intermediates as
        eager autocast does on the fused path.
    distributed_rows: use DistributedTrainer's canonical rank-local rows and
        globally normalized loss, never the legacy replicated-store DDP math.
    role_routing: ``indexed`` retains the original expert routing; ``sliced``
        opts into fixed disjoint slices for the validated 29-token role layout.
    native_embedding_backward: keep the category embedding's native dense
        first-order backward opaque to compiler decomposition (explicit opt-in).
    fallback_random: request compiler native random/dropout behavior; this
        alone is not a guarantee of eager RNG/statistic parity.
    lr_start: optional global update warmup and scaled peak. The declared
        game windows account for inputs but do not drive the warmup.
    campaign: opt-in absolute-game annealing using that same LR-start policy.
    """
    order: str = 'ordered'
    order_seed: int | None = None
    mode: str = 'eager'
    optimizer: str = 'fused'
    check_interval: int = 64
    pad_partial: bool | None = None
    emulate_precision_casts: bool = True
    distributed_rows: bool = False
    role_routing: str = 'indexed'
    native_embedding_backward: bool = False
    fallback_random: bool = False
    lr_start: LRStart | None = None
    campaign: CampaignSchedule | None = None

    def __post_init__(self):
        if type(self.lr_start) is dict:
            try:
                object.__setattr__(self, 'lr_start', LRStart(**self.lr_start))
            except TypeError as error:
                raise ValueError('invalid LR-start declaration') from error
        if self.lr_start is not None and type(self.lr_start) is not LRStart:
            raise ValueError('explicit LR-start declaration required')
        if type(self.campaign) is dict:
            try:
                object.__setattr__(self, 'campaign', campaign_from_dict(self.campaign))
            except TypeError as error:
                raise ValueError('invalid campaign declaration') from error
        if self.campaign is not None and (type(self.campaign) not in CAMPAIGN_TYPES
                or self.lr_start is None or self.lr_start.warmup_updates <= 0):
            raise ValueError('campaign anneal requires a typed schedule and positive LR-start warmup')
        if (self.order not in ORDERS or self.mode not in MODES or self.optimizer not in OPTIMIZERS
                or type(self.check_interval) is not int or self.check_interval <= 0
                or self.order_seed is not None and (type(self.order_seed) is not int or not 0 <= self.order_seed < 2**63)
                or self.pad_partial not in (None, True, False) or type(self.emulate_precision_casts) is not bool
                or type(self.distributed_rows) is not bool or self.role_routing not in ('indexed', 'sliced')
                or type(self.native_embedding_backward) is not bool or type(self.fallback_random) is not bool):
            raise ValueError('explicit V2 order/mode/optimizer/check interval required')
        if self.mode == 'reference' and self.pad_partial:
            raise ValueError('reference mode runs the original unpadded batch')
        if self.mode == 'reference' and self.role_routing != 'indexed':
            raise ValueError('reference mode requires original indexed role routing')
        if self.mode == 'reference' and self.native_embedding_backward:
            raise ValueError('reference mode requires original embedding backward')
        if self.fallback_random and self.mode not in ('compiled', 'cudagraphs'):
            raise ValueError('random fallback requires a compiled execution mode')

    def pads(self, mode):
        return self.pad_partial if self.pad_partial is not None else mode in ('compiled', 'cudagraphs')


# ---------------------------------------------------------------------------
# Row store


@dataclass(eq=False)
class RowStore:
    """One row per trainable learner decision, tensors already on ``device``.

    ``tensors`` holds the names/dtypes/shapes of
    ``v5_batch_to_torch(..., training=True)``. ``segments`` are consecutive row
    counts (one per source cache) that ``ordered`` batching respects. ``store_id``
    names the content for resume checks; the cache loader derives it from the
    cache metadata digests.
    """
    tensors: dict
    bindings: dict
    terminal_status: tuple | None
    rows: int
    segments: tuple
    store_id: str | None
    device: object

    def fingerprint(self):
        return dict(rows=self.rows, segments=list(self.segments), store_id=self.store_id,
            fields={name: [list(value.shape[1:]), str(value.dtype)] for name, value in sorted(self.tensors.items())})


def _tensor_names():
    return set(FLOAT_FIELDS) | set(INTEGER_FIELDS) | set(MASK_FIELDS)


def row_store(store, model_config, loss_config, *, segments=None, store_id=None, validate=True):
    """Wrap a ``v5_batch_to_torch``-shaped dict; validate it once (all rows)."""
    torch = _torch()
    if type(model_config) is not V5ModelConfig or type(loss_config) is not V5LossConfig or model_config.arm != loss_config.arm:
        raise ValueError('same-arm explicit v5 model/loss configuration required')
    require_v5_bindings(store, model_config)
    tensors = {name: value for name, value in store.items() if name in _tensor_names() and torch.is_tensor(value)}
    if 'categorical_ids' not in tensors:
        raise ValueError('row store requires public model inputs')
    rows = int(tensors['categorical_ids'].shape[0])
    device = tensors['categorical_ids'].device
    if rows <= 0 or any(value.shape[0] != rows or value.device != device for value in tensors.values()):
        raise ValueError('one nonempty row axis on one device required')
    status = store.get('terminal_status')
    status = None if status is None else tuple(status)
    if status is not None and len(status) != rows:
        raise ValueError('one literal terminal status per row required')
    segments = (rows,) if segments is None else tuple(segments)
    if not segments or any(type(x) is not int or x <= 0 for x in segments) or sum(segments) != rows:
        raise ValueError('positive segments covering every row required')
    result = RowStore(tensors, {name: store[name] for name in BINDINGS}, status, rows, segments, store_id, device)
    if validate:
        validate_store(result, model_config, loss_config)
    return result


def _roles_match(roles):
    return (roles == roles.new_tensor(TOKEN_ROLES)).all()


def validate_store(store, model_config, loss_config):
    """Every data check made by ``forward_v5`` and ``v5_loss``, once, over all rows.

    Each of those checks is row-wise, so a store that passes here passes them for
    every batch drawn from it. One host sync total.
    """
    torch = _torch()
    t = store.tensors; n = store.rows; mc = model_config; lc = loss_config
    require_v5_bindings(store.bindings, mc)

    def column(name, shape, dtype):
        value = t.get(name)
        if value is None or tuple(value.shape) != (n, *shape) or value.dtype != dtype:
            raise ValueError('missing or wrong-shape v5 row-store column: ' + name)
        return value

    cats = column('categorical_ids', (1, 29, 41), torch.long)
    numeric = column('numeric_features', (1, 29, 132), torch.float32)
    roles = column('token_type_ids', (1, 29), torch.long)
    attention = column('attention_mask', (1, 29), torch.bool)
    history = column('history_mask', (1,), torch.bool)
    legal = column('legal_action_mask', (9,), torch.bool)
    for name in BASE_PPO_FIELDS[:8]:
        column(name, (), torch.long if name == 'action_indices' else torch.bool if name in MASK_FIELDS else torch.float32)
    checks = []

    def require(condition, message):
        checks.append((condition.reshape(()), message))

    require(torch.isfinite(numeric).all() & (cats >= 0).all() & (cats < mc.category_vocab_size).all()
        & history.all() & attention.any(-1).all(), 'finite original public categories and active frame required')
    require(attention[:, :, 23:29].all(), 'all six declared v5 belief tokens must be attended')
    require(_roles_match(roles), 'original v4 roles plus six belief role7 tokens required')
    weights = t['training_weights']
    require(torch.isfinite(weights).all() & (weights >= 0).all(), 'finite nonnegative training weights required')
    active = weights > 0
    require((legal.any(-1) | ~active).all(), 'every active actor row needs a legal action')
    ppo = t['ppo_advantage_mask'] & active
    require(~(ppo & ~t['action_probability_mask']).any(), 'PPO advantage requires an original behavior probability')
    actions = t['action_indices']; behavior = t['action_probabilities']; advantage = t['ppo_advantages']
    in_range = (actions >= 0) & (actions < 9)
    chosen_legal = legal.gather(1, torch.where(in_range, actions, 0)[:, None]).squeeze(1)
    require(~(ppo & ~(in_range & chosen_legal & torch.isfinite(behavior) & (behavior > 0) & (behavior <= 1)
        & torch.isfinite(advantage))).any(), 'original legal action/behavior probability/finite PPO advantage required')
    zeros = torch.zeros_like(active)
    spm = t['search_policy_target_mask'] if 'search_policy_target_mask' in t else zeros
    svm = t['search_value_target_mask'] if 'search_value_target_mask' in t else zeros
    if lc.arm != 'D':
        require(~((spm | svm) & active).any(), 'D labels cannot contaminate control or B arms')
    sm = spm & active
    if 'search_policy_targets' in t:
        target = column('search_policy_targets', (9,), torch.float32)
        bad = (~torch.isfinite(target).all(-1) | (target < 0).any(-1)
            | ((target.sum(-1) - 1).abs() > 1e-6) | ((target != 0) & ~legal).any(-1))
        require(~(sm & bad).any(), 'completed legal teacher probability target required')
    elif lc.arm == 'D':
        require(~sm.any(), 'search policy targets missing')
    vm = (t['ppo_value_target_mask'] | svm) & active
    value_target = torch.where(vm & ~svm, t['ppo_value_targets'], 0.)
    # Other arms already reject every active search label in the batched
    # checks above. Only D needs a host decision about optional columns.
    if lc.arm == 'D' and (svm & active).any().item():
        outcome_mask = column('outcome_target_mask', (), torch.bool)
        require(~(svm & active & ~outcome_mask).any(), 'D outcome/root value target needs a known literal terminal outcome')
        value_target = torch.where(svm & active, column('search_value_targets', (), torch.float32), value_target)
    require(~(vm & ~(torch.isfinite(value_target) & (value_target.abs() <= 1))).any(),
        'finite unclipped value targets in[-1,1] required')
    if not mc.treatment and lc.value_clip is not None:
        require(~(vm & ~column('value_estimate_mask', (), torch.bool)).any(), 'A value clipping requires original old values')
    if mc.treatment:
        vocabulary = mc.label_vocabulary
        om = column('opponent_semantic_action_target_mask', (), torch.bool) & active
        ot = column('opponent_semantic_action_targets', (), torch.long)
        require(~(om & ((ot < 0) | (ot >= len(vocabulary.opponent_classes)))).any(), 'bound semantic opponent-action class required')
        hm = column('hidden_set_target_mask', (6,), torch.bool) & active[:, None]
        species = column('hidden_set_species', (6,), torch.long)
        species_ok = (species >= 0) & (species < len(vocabulary.species))
        require(~(hm & ~species_ok).any(), 'bound hidden-set species required')
        hidden = column('hidden_set_targets', (6, MAX_VARIANTS), torch.float32)
        counts = _variant_counts(mc, store.device)[torch.where(species_ok, species, 0)]
        valid = torch.arange(MAX_VARIANTS, device=store.device) < counts[..., None]
        bad = (~torch.isfinite(hidden).all(-1) | (hidden < 0).any(-1) | ((hidden != 0) & ~valid).any(-1)
            | ((hidden.sum(-1) - 1).abs() > 1e-6))
        require(~(hm & bad).any(), 'full source-axis hidden-set probability target required')
        pm = column('pokemon_end_target_mask', (12,), torch.bool) & active[:, None]
        if store.terminal_status is None:
            require(~(pm.any() | (svm & active).any()), 'actual terminal status required for terminal labels')
        else:
            complete = torch.tensor([status == 'COMPLETE' for status in store.terminal_status], device=store.device)
            require(~((pm & ~complete[:, None]).any() | (svm & active & ~complete).any()),
                'terminal labels require actual complete terminal state')
        survived = column('survival_targets', (12,), torch.float32)
        hp = column('final_hp_targets', (12,), torch.float32)
        consistent = (torch.isfinite(survived) & ((survived == 0) | (survived == 1)) & torch.isfinite(hp)
            & (hp >= 0) & (hp <= 1) & ((hp > 0) == survived.bool()))
        require(~(pm & ~consistent).any(), 'literal consistent terminal survival/final HP targets required')
    results = torch.stack([condition for condition, _ in checks]).cpu().tolist()
    for passed, (_, message) in zip(results, checks):
        if not passed:
            raise ValueError(message)


def _variant_counts(model_config, device):
    torch = _torch()
    return torch.tensor([count for _, count in model_config.label_vocabulary.species_variants], dtype=torch.long, device=device)


def load_cache_store(paths, model_config, loss_config, *, device, validate=True):
    """Concatenate v5 caches, in order, through the original reader.

    Each cache is opened with ``v5_data.VerifiedCache`` (array SHA checks and
    ``validate_batch``), checked with ``validate_bootstraps`` and converted
    with ``v5_batch_to_torch(..., training=True)``. Each cache becomes one segment.
    """
    torch = _torch()
    paths = tuple(Path(path) for path in paths)
    if not paths:
        raise ValueError('at least one v5 cache required')
    counts = []; digests = []
    for path in paths:
        metadata = json.loads((path / 'metadata.json').read_text())
        counts.append(int(metadata['example_count'])); digests.append(metadata['metadata_sha256'])
    total = sum(counts); tensors = None; status = []; bindings = None; offset = 0
    for path, count in zip(paths, counts):
        batch = v5_data.VerifiedCache(path)._batch
        if batch.batch_size != count:
            raise ValueError('v5 cache row count differs from metadata')
        v5.validate_bootstraps(batch)
        part = v5._training_tensors(batch, model_config, device)
        names = sorted(name for name, value in part.items() if torch.is_tensor(value))
        if tensors is None:
            bindings = {name: part[name] for name in BINDINGS}
            tensors = {name: torch.empty((total, *part[name].shape[1:]), dtype=part[name].dtype, device=device)
                for name in names}
        elif names != sorted(tensors) or any(part[name] != bindings[name] for name in BINDINGS):
            raise ValueError('v5 caches differ in columns or namespace')
        for name in names:
            tensors[name][offset:offset + count].copy_(part[name])
        status.extend(part.get('terminal_status', ('UNKNOWN',) * count))
        offset += count
        del part, batch
    store = dict(tensors, **bindings, terminal_status=tuple(status))
    return row_store(store, model_config, loss_config, segments=tuple(counts), store_id=_sha(digests), validate=validate)


# ---------------------------------------------------------------------------
# Batch order


class BatchOrder:
    """Deterministic batch list per epoch; global step ``s`` uses batches ``s*W .. s*W+W-1``.

    ``ordered``: every segment in sequence, ``batch_size`` slices, each
    segment's short last batch included. This is the ``train_caches`` order.
    ``shuffled``: a CPU ``randperm`` of all rows seeded by (seed, epoch), sliced
    into batches with the short last batch included.
    """

    def __init__(self, rows, segments, batch_size, *, order, seed, world_size=1):
        if order not in ORDERS or type(batch_size) is not int or batch_size <= 0 or world_size < 1:
            raise ValueError('explicit batch order required')
        self.rows = rows; self.segments = tuple(segments); self.batch_size = batch_size
        self.order = order; self.seed = seed; self.world_size = world_size
        if order == 'ordered':
            self._slices = []
            start = 0
            for count in self.segments:
                for begin in range(start, start + count, batch_size):
                    self._slices.append((begin, min(begin + batch_size, start + count)))
                start += count
            self.batches_per_epoch = len(self._slices)
        else:
            self._slices = None
            self.batches_per_epoch = (rows + batch_size - 1) // batch_size
        self.steps_per_epoch = (self.batches_per_epoch + world_size - 1) // world_size
        self._epoch = None; self._permutation = None

    def describe(self):
        return dict(order=self.order, seed=self.seed, batch_size=self.batch_size, world_size=self.world_size,
            rows=self.rows, segments=list(self.segments), batches_per_epoch=self.batches_per_epoch)

    def permutation(self, epoch):
        torch = _torch()
        if self._epoch != epoch:
            digest = hashlib.sha256(f'{V2_SCHEMA}:shuffle:{self.seed}:{epoch}'.encode()).digest()
            generator = torch.Generator(device='cpu').manual_seed(int.from_bytes(digest[:8], 'little') & (2**63 - 1))
            self._permutation = torch.randperm(self.rows, generator=generator)
            self._epoch = epoch
        return self._permutation

    def bounds(self, index):
        """Row span of batch ``index``: a row range (ordered) or a permutation range."""
        if self._slices is not None:
            return self._slices[index]
        return index * self.batch_size, min((index + 1) * self.batch_size, self.rows)

    def batch_rows(self, index):
        start, stop = self.bounds(index)
        return stop - start

    def step_rows(self, step):
        return sum(self.batch_rows(i) for i in range(step * self.world_size,
            min((step + 1) * self.world_size, self.batches_per_epoch)))

    def rank_batch(self, step, rank):
        index = step * self.world_size + rank
        return index if index < self.batches_per_epoch else None


# ---------------------------------------------------------------------------
# Fixed-shape forward and loss


def expert_indices(model, device):
    """The token indices that ``RoleExperts`` derives with ``nonzero`` on every call."""
    torch = _torch()
    roles = model.encoder.layers[0].role_experts.roles.to(device)
    return tuple((roles == role).nonzero().flatten() for role in range(3))


def _validate_sliced_roles(model):
    """Validate every layer once, outside the update/compiled callable."""
    expected = (2,) + (0,) * 12 + (1,) * 9 + (2,) * 7
    for block in model.encoder.layers:
        roles = tuple(block.role_experts.roles.detach().cpu().tolist())
        if roles != expected or len(block.role_experts.experts) != 3:
            raise ValueError('sliced routing requires the original 29-token expert role mapping in every layer')


def _sliced_expert_output(block, hidden):
    """Fixed disjoint routes, preserving expert invocation order and layouts."""
    if hidden.ndim != 3 or hidden.shape[1] != 29:
        raise ValueError('sliced routing requires 29 tokens')
    torch = _torch()
    experts = block.role_experts.experts
    role0 = experts[0](hidden[:, 1:13].contiguous()).to(hidden.dtype)
    role1 = experts[1](hidden[:, 13:22].contiguous()).to(hidden.dtype)
    role2 = experts[2](torch.cat((hidden[:, :1], hidden[:, 22:29]), dim=1)).to(hidden.dtype)
    return torch.cat((role2[:, :1], role0, role1, role2[:, 1:]), dim=1)


def forward_unchecked(model, tensors, *, include_auxiliary, experts, role_routing='indexed',
                      native_embedding_backward=False):
    """``Model.forward`` without its input checks (``validate_store`` made them).

    Same modules in the same order, so it consumes dropout RNG identically. The
    Default ``RoleExperts`` replaces per-call ``nonzero`` with precomputed
    indices. Explicit sliced routing uses the validated fixed role layout.
    """
    return _forward_unchecked(model, tensors, include_auxiliary, experts, role_routing, native_embedding_backward, None)


def _forward_unchecked(model, tensors, include_auxiliary, experts, role_routing, native_embedding_backward,
                       learner_token_backward):
    torch = _torch()
    config = model.config
    categorical_ids = tensors['categorical_ids']; numeric_features = tensors['numeric_features']
    token_type_ids = tensors['token_type_ids']; attention_mask = tensors['attention_mask']
    mask = attention_mask[:, 0]
    if native_embedding_backward:
        from .v2_native_embedding import lookup
        category = lookup(model.category_embedding, categorical_ids[:, 0])
    else:
        category = model.category_embedding(categorical_ids[:, 0])
    x = category.sum(-2) + model.numeric_projection(numeric_features[:, 0])
    if learner_token_backward == FIXED_ROLE_FP32:
        from .v2_fixed_token_embedding import FixedTokenLookup
        token = FixedTokenLookup.apply(model.token_type_embedding.weight, token_type_ids[:, 0])
    else:
        token = model.token_type_embedding(token_type_ids[:, 0])
    x = x + token + model.history_position_embedding.weight[0]
    calc = tensors.get('calc_features')
    if calc is not None:
        # Damage-calculator layer (pokezero.damage_calc_model): absent from the batch when the run is off.
        x = x + model.calc_projection(calc[:, 0])
    if hasattr(model, 'v5_calc'):
        # v5 calculator layer (pokezero.v5_calc_model): its inputs ride in the store (absent when the run is off).
        from . import v5_calc_model as v5_layer
        inputs = v5_layer.batch_inputs(tensors)
        if inputs is None:
            raise ValueError('a v5 calculator layer needs its store inputs (add_store_features)')
        x = x + model.v5_calc(*inputs).to(x.dtype)
    x = x.masked_fill(~mask[..., None], 0)
    for block in model.encoder.layers:
        normalized = block.norm1(x)
        value = block.self_attn(normalized, normalized, normalized, key_padding_mask=~mask, need_weights=False)[0]
        x = x + block.dropout(value)
        hidden = block.norm2(x)
        if role_routing == 'sliced':
            result = _sliced_expert_output(block, hidden)
        else:
            result = torch.zeros_like(hidden)
            for indices, expert in zip(experts, block.role_experts.experts):
                values = expert(hidden.index_select(1, indices)).to(result.dtype)
                result = result.index_copy(1, indices, values)
        x = x + block.dropout(result)
        x = x.masked_fill(~mask[..., None], 0)
    encoded = model.final_norm(x).masked_fill(~mask[..., None], 0)
    weights = mask.float() / mask.sum(-1, keepdim=True)
    mean = (encoded * weights[..., None]).sum(1)
    policy = model.policy_head(encoded[:, 13:22]).squeeze(-1)
    if config.treatment:
        attention = (encoded.float() @ model.value_query.float()).float() / math.sqrt(config.width)
        attention = attention.masked_fill(~mask, -torch.finfo(torch.float32).max).softmax(-1)
        pooled = (encoded * attention[..., None].to(encoded.dtype)).sum(1)
        logits = model.value_head(pooled)
        value = (logits.float().softmax(-1) * model.value_centers.float()).sum(-1)
    else:
        logits = None
        value = model.value_head(mean).squeeze(-1).tanh()
    auxiliary = {}
    if config.treatment and include_auxiliary:
        beliefs = encoded[:, 23:29]; pokemon = encoded[:, 1:13]
        auxiliary = dict(opponent_semantic_logits=model.opponent_semantic_head(mean),
            hidden_species_logits=model.hidden_species_head(beliefs),
            hidden_variant_logits=model.hidden_variant_head(beliefs),
            survival_logits=model.survival_head(pokemon).squeeze(-1),
            final_hp=model.final_hp_head(pokemon).squeeze(-1).sigmoid())
    return V5Output(policy, value, logits, **auxiliary)


def _hl_gauss(targets, bins, sigma_ratio):
    """``value_precision_probe.hl_gauss_targets`` without its host-side range check."""
    torch = _torch()
    edges = torch.linspace(-1, 1, bins + 1, dtype=torch.float64, device=targets.device)
    sigma = sigma_ratio * (2 / bins)
    cdf = 0.5 * (1 + torch.erf((edges - targets.double().unsqueeze(-1)) / (sigma * math.sqrt(2))))
    mass = torch.diff(cdf, dim=-1)
    return (mass / mass.sum(dim=-1, keepdim=True)).float()


def metric_names(model_config, loss_config):
    names = ['entropy', 'uniform_kl', 'policy_loss', 'search_policy_loss', 'value_loss']
    if model_config.treatment:
        names += list(AUXILIARY_TERMS)
    return tuple(name for base in names for name in (base, base + '_count')) + ('loss',)


def _stability_sums(log_ratio, clip_epsilon, ppo, values, targets, value_mask, weights):
    """Additive detached statistics so the same metrics work across ranks."""
    torch = _torch()
    log_ratio = log_ratio.detach()
    ppo_weights = torch.where(ppo, weights, 0.)
    value_weights = torch.where(value_mask, weights, 0.)
    clipped = (log_ratio < math.log1p(-clip_epsilon)) | (log_ratio > math.log1p(clip_epsilon))
    residual = torch.where(value_mask, values.detach().float() - targets, 0.)
    return dict(zip(_STABILITY_SUMS, (
        ppo_weights.sum(),
        (ppo_weights * (log_ratio.expm1() - log_ratio)).sum(),
        (ppo_weights * clipped).sum(),
        value_weights.sum(),
        (value_weights * targets).sum(),
        (value_weights * targets.square()).sum(),
        (value_weights * residual).sum(),
        (value_weights * residual.square()).sum(),
    )))


def _stability_metrics(record):
    policy_weight, kl, clipped, value_weight, target, target_square, residual, residual_square = (
        record.pop(name) for name in _STABILITY_SUMS
    )
    if policy_weight > 0:
        record['approx_kl'] = kl / policy_weight if math.isfinite(kl) else None
        record['clip_fraction'] = clipped / policy_weight
    if value_weight > 0:
        target_variance = target_square / value_weight - (target / value_weight)**2
        residual_variance = max(0., residual_square / value_weight - (residual / value_weight)**2)
        record['value_explained_variance'] = 1. - residual_variance / target_variance if target_variance > 0 else None


def summarize_stability(updates):
    """Pool weighted moments before calculating epoch or round statistics."""
    rows = [row['stability_sums'] for row in updates if 'stability_sums' in row]
    pooled = {name: math.fsum(row[name] for row in rows) for name in _STABILITY_SUMS}
    _stability_metrics(pooled)
    return pooled


def static_v5_loss(output, tensors, model_config, config, *, variant_counts):
    """``v5_loss`` with fixed shapes: a masked reduction replaces each boolean selection.

    Returns ``(total, metrics, logits_ok)``. Metrics are device tensors.
    ``logits_ok`` replaces the original's per-batch check that the active policy
    logits are finite. Inactive rows (weight 0) and unselected entries go through
    ``torch.where`` before any log/exp, so they cannot create NaN gradients.
    """
    torch = _torch(); functional = torch.nn.functional
    batch = output.policy_logits.shape[0]
    weights = tensors['training_weights'].detach()
    active = weights > 0
    zero = sum(value.reshape(-1)[:0].sum() for name in _OUTPUT_FIELDS
        if (value := getattr(output, name)) is not None)
    metrics = {}
    global_denominators = tensors.get('_v2_global_denominators')
    reduction_names = metric_names(model_config, config)[:-1:2]

    def average(name, values, mask, row_weights):
        count = mask.sum()
        w = torch.where(mask, row_weights, 0)
        denominator = torch.where(count > 0, w.sum(), 1)
        if global_denominators is not None:
            denominator = global_denominators[reduction_names.index(name)]
        result = (torch.where(mask, values, 0) * w).sum() / denominator
        metrics[name] = result.detach(); metrics[name + '_count'] = count
        return result

    legal = tensors['legal_action_mask'] | ~active[:, None]
    logits = output.policy_logits.float()
    logits_ok = torch.isfinite(torch.where(active[:, None], logits, 0)).all()
    log_probs = logits.masked_fill(~legal, -torch.inf).log_softmax(-1)
    safe_log_probs = log_probs.masked_fill(~legal, 0)
    entropy = average('entropy', -(log_probs.exp() * safe_log_probs).sum(-1), active, weights)
    legal_count = legal.sum(-1)
    uniform_kl = average('uniform_kl', -safe_log_probs.sum(-1) / legal_count - legal_count.float().log(), active, weights)
    ppo = tensors['ppo_advantage_mask'] & active
    actions = torch.where(ppo, tensors['action_indices'], 0)
    behavior = torch.where(ppo, tensors['action_probabilities'].detach(), 1.)
    advantage = torch.where(ppo, tensors['ppo_advantages'].detach(), 0.)
    if config.normalize_advantage:
        count = ppo.sum()
        w = torch.where(ppo, weights, 0)
        total_weight = torch.where(count > 0, w.sum(), 1)
        mean = (advantage * w).sum() / total_weight
        variance = (torch.where(ppo, (advantage - mean).square(), 0) * w).sum() / total_weight
        if '_v2_global_advantage' in tensors:
            count, mean, variance = tensors['_v2_global_advantage'].unbind()
        advantage = torch.where(ppo & (count > 1), (advantage - mean) / (variance.sqrt() + 1e-8), advantage)
    chosen = torch.where(ppo, log_probs.gather(1, actions[:, None]).squeeze(-1), 0.)
    log_ratio = chosen - behavior.log()
    positive = ppo & (advantage > 0); negative = ppo & (advantage < 0)
    positive_branch = (torch.where(positive, log_ratio, 0.).clamp(max=math.log1p(config.clip_epsilon))
        + torch.where(positive, advantage, 1.).log()).exp()
    negative_branch = -(torch.where(negative, log_ratio, 0.).clamp(min=math.log1p(-config.clip_epsilon))
        + torch.where(negative, -advantage, 1.).log()).exp()
    surrogate = torch.where(positive, positive_branch, torch.where(negative, negative_branch, 0.))
    policy = average('policy_loss', -surrogate, ppo, weights)
    zeros = torch.zeros_like(active)
    search_policy_mask = tensors.get('search_policy_target_mask', zeros)
    search_value_mask = tensors.get('search_value_target_mask', zeros)
    sm = search_policy_mask & active
    if 'search_policy_targets' in tensors:
        target = torch.where(sm[:, None], tensors['search_policy_targets'].detach(), 0.)
        teacher = average('search_policy_loss', -(target * safe_log_probs).sum(-1), sm, weights)
    else:
        teacher = average('search_policy_loss', torch.zeros_like(weights), sm, weights)
    vm = (tensors['ppo_value_target_mask'] | search_value_mask) & active
    base_mask = vm & ~search_value_mask
    target = torch.where(base_mask, tensors['ppo_value_targets'].detach().float(), 0.)
    if 'search_value_targets' in tensors:
        searched = search_value_mask & active
        target = torch.where(searched, tensors['search_value_targets'].detach().float(), target)
    target = torch.where(vm, target, 0.)
    if model_config.treatment:
        labels = _hl_gauss(target, model_config.value_bins, model_config.value_sigma_ratio)
        value_terms = -(labels * output.value_logits.float().log_softmax(-1)).sum(-1)
    else:
        value_terms = (output.value - target).square()
        if config.value_clip is not None:
            old = torch.where(vm, tensors['value_estimates'].detach(), 0.)
            clipped = old + (output.value - old).clamp(-config.value_clip, config.value_clip)
            value_terms = torch.maximum(value_terms, (clipped - target).square())
    value = average('value_loss', value_terms, vm, weights)
    auxiliary = zero
    if model_config.treatment:
        om = tensors['opponent_semantic_action_target_mask'] & active
        ot = torch.where(om, tensors['opponent_semantic_action_targets'], 0)
        auxiliary = auxiliary + average('opponent_action_loss', functional.cross_entropy(
            output.opponent_semantic_logits.float(), ot, reduction='none'), om, weights)
        hm = tensors['hidden_set_target_mask'] & active[:, None]
        species = torch.where(hm, tensors['hidden_set_species'], 0)
        hw = weights[:, None].expand(batch, 6)
        species_logits = output.hidden_species_logits.float()
        species_terms = functional.cross_entropy(species_logits.reshape(batch * 6, species_logits.shape[-1]),
            species.reshape(-1), reduction='none').reshape(batch, 6)
        auxiliary = auxiliary + average('hidden_species_loss', species_terms, hm, hw)
        hidden_target = torch.where(hm[..., None], tensors['hidden_set_targets'].detach(), 0.)
        valid = torch.arange(MAX_VARIANTS, device=species.device) < variant_counts[species][..., None]
        valid = valid | ~hm[..., None]
        hlog = output.hidden_variant_logits.float().masked_fill(~valid, -torch.inf).log_softmax(-1).masked_fill(~valid, 0)
        auxiliary = auxiliary + average('hidden_variant_loss', -(hidden_target * hlog).sum(-1), hm, hw)
        pm = tensors['pokemon_end_target_mask'] & active[:, None]
        pw = weights[:, None].expand(batch, 12)
        survived = torch.where(pm, tensors['survival_targets'].detach(), 0.)
        hp = torch.where(pm, tensors['final_hp_targets'].detach(), 0.)
        auxiliary = auxiliary + average('survival_loss', functional.binary_cross_entropy_with_logits(
            output.survival_logits.float(), survived, reduction='none'), pm, pw)
        auxiliary = auxiliary + average('final_hp_loss', (output.final_hp.float() - hp).square(), pm, pw)
    total = (policy + config.value_weight * value - config.entropy_coefficient * entropy
        + config.uniform_kl_coefficient * uniform_kl + (config.auxiliary_weight * auxiliary if model_config.treatment else zero)
        + (config.search_policy_weight * teacher if config.arm == 'D' else zero))
    metrics['loss'] = total.detach()
    metrics.update(_stability_sums(log_ratio, config.clip_epsilon, ppo, output.value, target, vm, weights))
    return total, metrics, logits_ok


def _autocast(torch, device, precision):
    if precision != 'bfloat16':
        return nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16)


def _static_forward_loss(model, tensors, model_config, loss_config, precision, device, experts, variant_counts,
                         role_routing='indexed', native_embedding_backward=False, learner_token_backward=None):
    """Forward + loss under the original autocast scope; returns (loss, metric vector, logits_ok)."""
    torch = _torch()
    with _autocast(torch, device, precision):
        output = _forward_unchecked(model, tensors, model_config.treatment, experts, role_routing,
                                    native_embedding_backward, learner_token_backward)
        loss, metrics, logits_ok = static_v5_loss(output, tensors, model_config, loss_config, variant_counts=variant_counts)
    names = metric_names(model_config, loss_config) + _STABILITY_SUMS
    vector = torch.stack([metrics[name].float() for name in names])
    return loss, vector, logits_ok


# ---------------------------------------------------------------------------
# Runtime


@dataclass(eq=False)
class Runtime:
    model_config: V5ModelConfig
    loss_config: V5LossConfig
    train_config: v5.TrainConfig
    v2_config: V2Config
    model: object
    optimizer: object
    rng: dict
    source_contract: dict
    device: str
    world_size: int = 1
    rank: int = 0
    process_group: object = None
    steps: int = 0
    rows: int = 0
    cursor: dict | None = None
    order: dict | None = None
    window: v5.DeclaredGameWindow | None = None
    failed: str | None = None
    self_moves: bool = False
    lr_start_origin: tuple[int, int] | None = None
    damage_calc: dict | None = None      # the calculator declaration (None = off)
    calc_tables: dict | None = None      # its static numpy tables
    set_posterior_law: int | None = None  # workstream P's law (pokezero.posterior_law_flag), recorded in checkpoints
    mixture_calc: str | None = None
    mixture_bundle: object = None
    v5_calc: dict | None = None           # the v5 calculator layer's declaration (None = off)
    v5_calc_tables: dict | None = None    # its static numpy tables
    set_source: str | None = None         # a declared set source (pokezero.set_source), recorded in checkpoints
    mechanics_revision: str | None = None  # a declared mechanics revision (pokezero.mechanics_revision), likewise
    v5_calc_sha256: str | None = None      # a declared run's calculator commitment (its plan's), checked at every save
    set_source_mixture: object | None = None   # a declared mixture (pokezero.set_source_mixture), exclusive with set_source
    # The declaration a DECLARED runtime was created or restored with, as an init field so that copy, deepcopy and
    # dataclasses.replace carry it: a runtime carrying it is saved only if it is the very object the trainer issued.
    declared_origin: tuple | None = field(default=None, repr=False)
    _token_backward_parent_sha256: str | None = field(default=None, init=False, repr=False)

    @property
    def learner_token_backward(self):
        return FIXED_ROLE_FP32 if self._token_backward_parent_sha256 is not None else None

    def _checkpoint_token_backward(self):
        if self._token_backward_parent_sha256 is None:
            return {}
        return dict(learner_token_backward=FIXED_ROLE_FP32,
                    learner_token_backward_parent_sha256=self._token_backward_parent_sha256)


def _distributed(process_group):
    if process_group is None:
        return 1, 0
    import torch.distributed as dist
    return dist.get_world_size(process_group), dist.get_rank(process_group)


def build_optimizer(parameters, train_config, kind):
    torch = _torch()
    options = dict(lr=train_config.learning_rate, weight_decay=train_config.weight_decay,
        betas=(train_config.beta1, train_config.beta2), eps=train_config.epsilon, amsgrad=False, maximize=False,
        capturable=False, differentiable=False)
    if kind == 'fused':
        return torch.optim.AdamW(parameters, foreach=None, fused=True, **options)
    if kind == 'foreach':
        return torch.optim.AdamW(parameters, foreach=True, fused=None, **options)
    return torch.optim.AdamW(parameters, foreach=False, fused=None, **options)


def create(model_config, loss_config, train_config, v2_config=None, *, enable_v5=False, device=None, process_group=None,
           self_moves=False, damage_calc=None, set_posterior_law=None, v5_calc=None, set_source=None,
           mechanics_revision=None, v5_calc_sha256=None, set_source_mixture=None):
    """Scratch runtime. Model parameters and the RNG state come from ``v5_training.create``.

    ``device`` overrides ``train_config.device`` for placement only (for example,
    one CUDA device per DDP rank). Rank ``r > 0`` derives its own dropout stream
    from (seed, r). All ranks start from the same parameters.
    """
    if isinstance(v2_config, V2Config) and v2_config.campaign is not None and v2_config.campaign.cooldown is not None:
        raise ValueError('campaign cooldown starts from its verified completed parent checkpoint')
    runtime = _create_runtime(model_config, loss_config, train_config, v2_config, enable_v5=enable_v5,
        device=device, process_group=process_group, self_moves=self_moves, damage_calc=damage_calc,
        set_posterior_law=set_posterior_law, v5_calc=v5_calc, set_source=set_source,
        mechanics_revision=mechanics_revision, v5_calc_sha256=v5_calc_sha256, set_source_mixture=set_source_mixture)
    _broadcast_parameters(runtime)
    return runtime


def _create_runtime(model_config, loss_config, train_config, v2_config, *, enable_v5, device, process_group, self_moves,
                    damage_calc=None, set_posterior_law=None, v5_calc=None, set_source=None, mechanics_revision=None,
                    v5_calc_sha256=None, set_source_mixture=None):
    """``damage_calc`` = (tables, declaration) adds the zero calc projection before the optimizer is built.
    ``set_posterior_law`` (2, 3 or None) changes no parameter: the learner reads stored rows; checkpoints record it.
    ``set_source`` (a declared pin, or None) likewise changes no parameter; checkpoints record it.
    ``set_source_mixture`` (exclusive with it) declares a cross-meta run's formats in the same way."""
    if enable_v5 is not True:
        raise ValueError('explicit v5 trainer enablement required')
    if type(self_moves) is not bool:
        raise ValueError('explicit bool self_moves required')
    from .posterior_law_flag import check as check_law
    check_law(set_posterior_law, context='trainer runtime')
    from .set_source import check as check_set_source
    check_set_source(set_source, context='trainer runtime')
    from .mechanics_revision import check as check_mechanics, require_supported
    check_mechanics(mechanics_revision, context='trainer runtime')
    if set_source_mixture is None:
        require_supported(set_source, mechanics_revision, context='trainer runtime')
    else:
        _check_runtime_mixture(set_source_mixture, model_config, set_source, mechanics_revision, set_posterior_law,
                               v5_calc, self_moves=self_moves, context='trainer runtime')
    _refuse_declared_legacy_calculator(damage_calc, set_source, mechanics_revision, v5_calc_sha256,
                                       context='trainer runtime')
    if set_source_mixture is not None:
        from .mixture_v5_calc import check_bundle
        check_bundle(v5_calc, set_source_mixture, mechanics_revision, v5_calc_sha256)
    else:
        _check_run_calculator(v5_calc, set_source, mechanics_revision, v5_calc_sha256, context='trainer runtime')
    _check_model_vocabularies(model_config, set_source, context='trainer runtime')
    if set_source_mixture is None and v5_calc is not None and (set_source is not None or mechanics_revision is not None):
        from .declared_binding import check_calculator_inputs
        check_calculator_inputs(v5_calc[1], set_posterior_law=set_posterior_law, set_source=set_source,
                                mechanics_revision=mechanics_revision, context='trainer runtime')
    v2_config = V2Config() if v2_config is None else v2_config
    if type(v2_config) is not V2Config:
        raise ValueError('explicit V2 configuration required')
    if v2_config.lr_start is not None:
        v2_config.lr_start.validate_training(train_config)
    torch = _torch()
    device = train_config.device if device is None else device
    placed = replace(train_config, device=device)
    base = v5.create(model_config, loss_config, placed, enable_v5=True, self_moves=self_moves)
    calc_tables = calc_declared = None
    if damage_calc is not None:
        from . import damage_calc_model as calc_model
        calc_tables, calc_declared = damage_calc
        calc_model.check_declaration(calc_declared, calc_tables)
        calc_model.attach(base.model)   # zero init, no RNG draw: the rest of the model is unchanged
    v5_tables = v5_declared = bundle = None
    if set_source_mixture is not None and v5_calc is not None:
        from . import v5_calc_model as v5_layer
        bundle = v5_calc
        v5_layer.attach(base.model, bundle.declaration['shared'])
    elif v5_calc is not None:
        if damage_calc is not None:
            raise ValueError('the v1 and v5 calculator layers are exclusive')
        from . import v5_calc_model as v5_layer
        v5_tables, v5_declared = v5_calc
        v5_layer.check_declaration(v5_declared, v5_tables)
        v5_layer.attach(base.model, v5_declared)   # own seeded W1, zero maps: no draw from the model's stream
    world_size, rank = _distributed(process_group)
    rng = base.rng
    if rank:
        digest = hashlib.sha256(f'{V2_SCHEMA}:rank:{train_config.seed}:{rank}'.encode()).digest()
        with v5._rng_scope(torch, device, seed=int.from_bytes(digest[:4], 'little')):
            rng = v5._rng_state(torch, device.startswith('cuda'))
    optimizer = build_optimizer(base.model.parameters(), train_config, v2_config.optimizer)
    runtime = Runtime(model_config, loss_config, train_config, v2_config, base.model, optimizer, rng,
        contract.contract_descriptor(), device, world_size, rank, process_group, self_moves=self_moves,
        damage_calc=calc_declared, calc_tables=calc_tables, set_posterior_law=set_posterior_law,
        mixture_bundle=bundle, mixture_calc=None if bundle is None else bundle.declaration_json,
        v5_calc=v5_declared, v5_calc_tables=v5_tables, set_source=set_source,
        mechanics_revision=mechanics_revision, v5_calc_sha256=v5_calc_sha256, set_source_mixture=set_source_mixture)
    if set_source is not None or mechanics_revision is not None or v5_calc_sha256 is not None:
        from .mixture_layers import origin
        runtime.declared_origin = origin(runtime)
        _issue_declared(runtime, runtime.declared_origin)
    return runtime


# The declarations each DECLARED runtime was created or restored with, held by this module (never by the runtime,
# whose fields a caller can change): keyed by the runtime's id with a weak reference to it, so an id is never read for
# another object, and the entry goes when the runtime does. A declared runtime is saved only against these.
_DECLARED_RUNTIMES = {}
# ...and, by the identity of the MODEL and OPTIMIZER objects such a runtime was issued with (keyed to those objects'
# own lifetimes, so the record outlives the runtime object): a runtime holding either, that is not the issued object
# itself (a copy or replacement with its declaration changed or removed), is never saved.
_DECLARED_PARTS = {}


def _issue_declared(runtime, declaration):
    import weakref
    key = id(runtime)
    config = _issued_config(runtime)   # by value: a later change to the config object is seen
    _DECLARED_RUNTIMES[key] = (weakref.ref(runtime, lambda _, key=key: _DECLARED_RUNTIMES.pop(key, None)),
                               declaration, config)
    for part in (runtime.model, runtime.optimizer):
        part_key = id(part)
        _DECLARED_PARTS[part_key] = (weakref.ref(part, lambda _, k=part_key: _DECLARED_PARTS.pop(k, None)), declaration)


def _issued_config(runtime):
    """The model configuration's digest, with the mixture's when one is declared."""
    model = _sha(runtime.model_config.metadata())
    return model if runtime.set_source_mixture is None else (model, runtime.set_source_mixture.sha256)


def _check_runtime_mixture(mixture, model_config, set_source, mechanics_revision, set_posterior_law, v5_calc, *,
                           self_moves=False, context):
    """Check the complete producer before creating any weights."""
    from .set_source_mixture import check as check_mixture
    check_mixture(mixture, context=context)
    if set_source is not None:
        raise ValueError(f'{context}: a set-source mixture and a set source are exclusive')
    if mechanics_revision is None:
        raise ValueError(f'{context}: a set-source mixture needs its one declared mechanics revision')
    if model_config.arm == 'D' or v5_calc is not None and (
            set_posterior_law != 3 or model_config.width != 512 or model_config.dropout != 0):
        raise ValueError(f'{context}: mixture requires a supported arm and the law-3 width-512 zero-dropout calculator profile')
    if set_posterior_law is not None and self_moves is not True:
        raise ValueError(f'{context}: mixture law requires self_moves')
    from .mixture_layers import fields
    fields(mixture, mechanics_revision, set_posterior_law)
    mixture.check_model(model_config, context=context)


def _issued_entry(runtime):
    """(declaration, model-config digest) this module created or restored ``runtime`` with, or None."""
    entry = _DECLARED_RUNTIMES.get(id(runtime))
    return None if entry is None or entry[0]() is not runtime else entry[1:]


def _issued_declaration(runtime):
    """The declarations this module created or restored ``runtime`` with, or None for a runtime it issued undeclared."""
    entry = _issued_entry(runtime)
    return None if entry is None else entry[0]


def _declared_part(part):
    entry = _DECLARED_PARTS.get(id(part))
    return entry is not None and entry[0]() is part


def _check_model_vocabularies(model_config, set_source, *, context):
    """A declared set source's model binds that lineage's category binding, size and label vocabulary (the registry
    by name)."""
    from . import set_source as declared_source
    labels = getattr(getattr(model_config, 'label_vocabulary', None), 'sha256', None)
    binding = getattr(model_config, 'category_vocabulary_sha256', None)
    size = getattr(model_config, 'category_vocab_size', None)
    if set_source is None:   # an undeclared runtime: unchanged (its artifacts' absent direction is export's and load's)
        return
    record = declared_source.lineage(set_source)
    if (type(binding) is not str or type(size) is not int or type(labels) is not str
            or (binding, size, labels) != (record.category_vocabulary_binding, record.category_vocab_size,
                                           record.label_vocabulary_sha256)):
        raise ValueError(f"{context}: the model's vocabularies are not set source '{set_source}''s lineage's")


def _proven_warm_starts(checkpoint_sha256, calc_warm_start, law_warm_start, pre_layer, set_source, mechanics_revision,
                        *, v5_calc=None, set_posterior_law=None, metadata=None):
    """(calc_warm_start, law_warm_start) for a restore. An undeclared run: the caller's booleans, as before (and no
    proof). A DECLARED run never warm-starts on a caller's boolean: a warm start across a layer needs ``pre_layer``, a
    gpu_engine.layer_provenance proof, restricted to the roles the checkpoint holds, that THIS checkpoint (its digest,
    from the bytes read here) predates that layer; the boolean only narrows what the proof admits."""
    if set_source is None and mechanics_revision is None:
        if pre_layer is not None:
            raise ValueError('checkpoint resume: a layer provenance proof is for a declared run only')
        return calc_warm_start, law_warm_start
    if type(calc_warm_start) is not bool or type(law_warm_start) is not bool:
        raise ValueError('checkpoint resume: calc_warm_start and law_warm_start are bools')
    # only a layer the run actually has, and the checkpoint actually lacks, is warm-started into: otherwise there is
    # nothing to add and no proof is needed (a run without a calculator or law; a checkpoint that already carries it)
    from .posterior_law_flag import read_declaration as read_law
    metadata = metadata if type(metadata) is dict else {}
    calc_warm_start = calc_warm_start and v5_calc is not None and metadata.get('v5_calc') is None
    law_warm_start = (law_warm_start and set_posterior_law is not None
                      and read_law(metadata, context='checkpoint') == (None, None))
    if not (calc_warm_start or law_warm_start):
        return False, False
    if pre_layer is None:
        raise ValueError("checkpoint resume: a declared run's warm start needs a layer provenance proof for this "
                         'checkpoint (pre_layer); a caller\'s boolean is not one')
    from gpu_engine import layer_provenance
    def proven(layer):
        return layer_provenance.admits(pre_layer, checkpoint_sha256, layer, kind=layer_provenance.CHECKPOINT,
                                       context='checkpoint resume')
    return calc_warm_start and proven(layer_provenance.CALCULATOR), law_warm_start and proven(layer_provenance.LAW)


def _refuse_declared_legacy_calculator(damage_calc, set_source, mechanics_revision, v5_calc_sha256, *, context):
    """A declared run (a set source, mechanics revision or calculator commitment) never takes the legacy damage
    calculator, which is not bound to its declaration: refused by name at create and at restore."""
    declared = [name for name, value in (('set_source', set_source), ('mechanics_revision', mechanics_revision),
                                         ('v5_calc_sha256', v5_calc_sha256)) if value is not None]
    if declared and damage_calc is not None:
        raise ValueError(f"{context}: the legacy damage calculator is refused for a run declaring "
                         f"{', '.join(declared)}; a declared run uses the committed v5 calculator")


def _check_run_calculator(v5_calc, set_source, mechanics_revision, v5_calc_sha256, *, context):
    """A DECLARED run's calculator (tables, layer declaration) against the RUN's commitment (its plan's
    ``v5_calc_sha256``), never against its own declaration; a declared run with a calculator and no commitment, a
    commitment without a calculator, and a commitment on an undeclared run all refuse. Undeclared runs: unchanged."""
    declared = set_source is not None or mechanics_revision is not None
    if not declared:
        if v5_calc_sha256 is not None:
            raise ValueError(f'{context}: v5_calc_sha256 is a declared run\'s commitment')
        return
    if v5_calc is None:
        if v5_calc_sha256 is not None:
            raise ValueError(f'{context}: the run commits a calculator but none was given')
        return
    from .declared_binding import check_calculator
    check_calculator(v5_calc[0], v5_calc[1], v5_calc_sha256, context=context)


def _broadcast_parameters(runtime):
    if runtime.world_size > 1:
        import torch.distributed as dist
        with _torch().no_grad():
            for parameter in runtime.model.parameters():
                dist.broadcast(parameter.data, 0, group=runtime.process_group)


def learning_rate(train_config, window, epoch):
    """The rate ``train_caches`` applies during 1-based ``epoch``."""
    if train_config.learning_rate_schedule == 'constant':
        return train_config.learning_rate
    return v5._epoch_learning_rate(train_config, window, epoch)


def _campaign_rate(campaign, start, window, cursor, completed_updates, *, last_applied=False):
    steps_per_epoch = cursor['steps_per_epoch']
    offset = cursor['epoch'] * steps_per_epoch + cursor['step']
    # At a newly bound window with zero updates, LR has already been set for its first update.
    previous = int(last_applied and offset > 0)
    return campaign.window_rate(start, window, completed_updates=completed_updates - previous,
                                offset=offset - previous, window_updates=cursor['epochs'] * steps_per_epoch)


# ---------------------------------------------------------------------------
# Trainer


class Trainer:
    """Owns the per-runtime execution state: compiled function, buffers, order cache."""

    def __init__(self, runtime):
        if type(runtime) is not Runtime:
            raise ValueError('V2 runtime required')
        if runtime.v2_config.distributed_rows and type(self) is Trainer:
            raise ValueError('distributed row checkpoints require DistributedTrainer')
        torch = _torch()
        self.runtime = runtime
        self.requested_mode = runtime.v2_config.mode
        self.mode = self.requested_mode
        self.fallbacks = []
        self._compiled = None; self._warm = False
        self._experts = expert_indices(runtime.model, runtime.device)
        if runtime.v2_config.role_routing == 'sliced':
            _validate_sliced_roles(runtime.model)
        if runtime.v2_config.native_embedding_backward:
            from .v2_native_embedding import validate
            validate(runtime.model.category_embedding)
        if runtime.learner_token_backward is not None:
            from .v2_fixed_token_embedding import validate
            validate(runtime.model.token_type_embedding)
        self._variant_counts = _variant_counts(runtime.model_config, runtime.device)
        self._names = metric_names(runtime.model_config, runtime.loss_config) + _STABILITY_SUMS
        self._parameters = [p for p in runtime.model.parameters()]
        self._buffer = torch.zeros((runtime.v2_config.check_interval, len(self._names) + 3),
            dtype=torch.float32, device=runtime.device)
        self._order = None; self._order_key = None; self._device_permutation = None
        self._build(self.mode)

    # -- execution mode -----------------------------------------------------
    def _build(self, mode):
        torch = _torch()
        self._compiled = None; self._warm = False
        if mode in ('compiled', 'cudagraphs'):
            # 'reduce-overhead' is exactly triton.cudagraphs; options and mode are exclusive.
            options = {'emulate_precision_casts': self.runtime.v2_config.emulate_precision_casts}
            if torch.device(self.runtime.device).type == 'cpu':
                # Compiled CPU reductions can change bf16 gradients even with
                # precision casts enabled. Keep compiled graphs with ATen kernels.
                options.update(fallback_by_default=True, selective_decompose=True)
            if self.runtime.v2_config.fallback_random:
                options['fallback_random'] = True
            if mode == 'cudagraphs':
                options['triton.cudagraphs'] = True
            try:
                self._compiled = torch.compile(_static_forward_loss, dynamic=False, options=options)
            except Exception as error:
                self._fallback(mode, error)

    def _fallback(self, mode, error):
        target = _FALLBACK[mode]
        self.fallbacks.append(dict(mode=mode, fallback=target, error=f'{type(error).__name__}: {error}'[:2000]))
        self.mode = target
        self._build(target)

    def mode_report(self):
        report = dict(requested=self.requested_mode, active=self.mode, fallbacks=list(self.fallbacks),
            optimizer=self.runtime.v2_config.optimizer, pad_partial=self.runtime.v2_config.pads(self.mode),
            role_routing=self.runtime.v2_config.role_routing,
            native_embedding_backward=self.runtime.v2_config.native_embedding_backward,
            fallback_random=self.runtime.v2_config.fallback_random)
        if self.runtime.learner_token_backward is not None:
            report['learner_token_backward'] = self.runtime.learner_token_backward
        return report

    def _call(self, arguments):
        torch = _torch()
        if self._compiled is None:
            return _static_forward_loss(*arguments)
        if self.mode == 'cudagraphs':
            torch.compiler.cudagraph_mark_step_begin()
        return self._compiled(*arguments)

    def _forward_backward(self, batch):
        """Static forward+loss+backward; the first compiled call may fall back.

        Inductor compiles the backward lazily, so the fallback also covers
        ``loss.backward()``. RNG and gradients are reset before the retry.
        """
        rt = self.runtime; torch = _torch()
        arguments = (rt.model, batch, rt.model_config, rt.loss_config, rt.train_config.precision, rt.device,
            self._experts, self._variant_counts, rt.v2_config.role_routing, rt.v2_config.native_embedding_backward)
        if rt.learner_token_backward is not None:
            arguments += (rt.learner_token_backward,)
        while self._compiled is not None and not self._warm:
            rng = v5._rng_state(torch, rt.device.startswith('cuda'))
            try:
                loss, vector, logits_ok = self._call(arguments)
                loss.backward()
                self._warm = True
                return loss, vector, logits_ok
            except Exception as error:
                v5._restore_rng(torch, rng)
                rt.optimizer.zero_grad(set_to_none=True)
                self._fallback(self.mode, error)
        loss, vector, logits_ok = self._call(arguments)
        loss.backward()
        return loss, vector, logits_ok

    # -- data ---------------------------------------------------------------
    def _batch_order(self, store):
        rt = self.runtime
        seed = rt.train_config.seed if rt.v2_config.order_seed is None else rt.v2_config.order_seed
        return BatchOrder(store.rows, store.segments, rt.train_config.batch_size,
            order=rt.v2_config.order, seed=seed, world_size=rt.world_size)

    def _bind(self, store, window):
        rt = self.runtime; config = rt.train_config
        if type(store) is not RowStore or not _same_device(store.device, rt.device):
            raise ValueError('row store on the runtime device required')
        if rt.mixture_bundle is not None:
            from .mixture_v5_calc import bind_mixture_calc
            bind_mixture_calc(store, rt.mixture_bundle, distributed=True)
            if (rt.learner_token_backward != FIXED_ROLE_FP32 or not rt.v2_config.native_embedding_backward
                    or rt.world_size != 4 or rt.train_config.batch_size != 2048 or rt.train_config.precision != 'float32'
                    or _torch().get_float32_matmul_precision() != 'highest' or getattr(store, 'v5_calc_packed', None) is None):
                raise ValueError('mixture calculator requires fixed distributed FP32 and packed features')
        if rt.learner_token_backward is not None:
            # Also covers unchecked stores and zero-weight templates after rank exchange.
            roles = store.tensors.get('token_type_ids')
            if (roles is None or roles.shape != (store.rows, 1, len(TOKEN_ROLES))
                    or roles.dtype != _torch().long or roles.device != store.device or not _roles_match(roles)):
                raise ValueError('fixed token backward requires TOKEN_ROLES in every row, including padding')
        scheduled = config.learning_rate_schedule != 'constant' or rt.v2_config.lr_start is not None
        if scheduled and type(window) is not v5.DeclaredGameWindow:
            raise ValueError('explicit immutable declared-game learning-rate window required')
        if not scheduled and window is not None:
            raise ValueError('constant learning rate does not accept a scheduled window')
        order = self._batch_order(store)
        description = dict(order.describe(), store=_sha(store.fingerprint()))
        if rt.cursor is not None and not rt.cursor['complete']:
            if description != rt.order or window != rt.window:
                raise ValueError('resume requires the original row store, order and declared window')
        elif rt.cursor is not None and description == rt.order and window == rt.window:
            pass  # Completed: the same store and window is a no-op, as in train_caches.
        else:
            campaign = rt.v2_config.campaign
            if scheduled:
                previous = rt.window
                if previous is None:
                    if window.start_game != 0:
                        raise ValueError('fresh schedule must start at declared game zero')
                elif window != previous and (previous.end_game != window.start_game
                        or (campaign is None and previous.total_games != window.total_games)):
                    raise ValueError('scheduled dataset transition requires contiguous declared windows')
                elif window != previous and rt.order is not None and rt.order['store'] == description['store']:
                    raise ValueError('new declared window cannot replay the previous row store')
                elif window == previous and rt.cursor is not None:
                    raise ValueError('a new row store requires its own declared window')
            if campaign is not None:
                start = CampaignStart(rt.v2_config.lr_start, config.learning_rate)
                campaign.validate_next_window(start, window, rt.steps)
                rate = campaign.window_rate(start, window, completed_updates=rt.steps, offset=0,
                                            window_updates=config.epochs * order.steps_per_epoch)
                for group in rt.optimizer.param_groups:
                    group['lr'] = rate
            rt.cursor = dict(epoch=0, step=0, epochs=config.epochs, steps_per_epoch=order.steps_per_epoch, complete=False)
            rt.order = description; rt.window = window
            if rt.v2_config.lr_start is not None:
                rt.lr_start_origin = (rt.steps, rt.rows)
        key = (id(store), _sha(description))
        if self._order_key != key:
            self._order = order; self._order_key = key; self._device_permutation = None
        return self._order

    def _batch(self, store, order, epoch, index, pad):
        """Batch tensors for order batch ``index`` (or None), and its real row count."""
        torch = _torch()
        if index is None:
            return None, 0, None
        start, stop = order.bounds(index); real = stop - start
        width = order.batch_size if pad else real
        if order.order == 'ordered':
            host = None
            if width == real:
                batch = {name: value[start:stop] for name, value in store.tensors.items()}
                host = slice(start, stop)
            else:
                indices = start + torch.arange(width, device=store.device) % real
                batch = {name: value.index_select(0, indices) for name, value in store.tensors.items()}
        else:
            if self._device_permutation is None or self._device_permutation[0] != epoch:
                permutation = order.permutation(epoch)
                self._device_permutation = (epoch, permutation.to(store.device))
            permutation = self._device_permutation[1]
            indices = permutation[start:stop]
            host = order.permutation(epoch)[start:stop].tolist() if self.mode == 'reference' else None
            if width != real:
                indices = indices[torch.arange(width, device=store.device) % real]
            batch = {name: value.index_select(0, indices) for name, value in store.tensors.items()}
        if width != real:
            keep = torch.arange(width, device=store.device) < real
            batch['training_weights'] = torch.where(keep, batch['training_weights'], 0.)
        packed = getattr(store, 'v5_calc_packed', None)
        if packed is not None:
            # v5 calculator layer, packed store: the batch's dense layer inputs rebuilt (bitwise the dense store's)
            from . import v5_calc_model as v5_layer
            batch = v5_layer.unpack_batch(batch, packed)
        return batch, real, host

    # -- one optimizer step -------------------------------------------------
    def _reference_forward_loss(self, batch, store, host):
        torch = _torch(); rt = self.runtime
        tensors = dict(batch, **store.bindings)
        if store.terminal_status is not None:
            tensors['terminal_status'] = (store.terminal_status[host] if isinstance(host, slice)
                else tuple(store.terminal_status[i] for i in host))
        with _autocast(torch, rt.device, rt.train_config.precision):
            output = forward_v5(rt.model, tensors, include_auxiliary=rt.model_config.treatment)
            loss, metrics = v5_loss(output, tensors, rt.model_config, rt.loss_config)
        vector = torch.tensor([float(metrics.get(name, 0.)) for name in self._names], device=rt.device)
        logits_ok = torch.isfinite(output.policy_logits[batch['training_weights'] > 0].float()).all()
        return loss, vector, logits_ok

    def _step(self, batch, store, host):
        torch = _torch(); rt = self.runtime
        rt.optimizer.zero_grad(set_to_none=True)
        if batch is not None:
            if self.mode == 'reference':
                loss, vector, logits_ok = self._reference_forward_loss(batch, store, host)
                loss.backward()
            else:
                loss, vector, logits_ok = self._forward_backward(batch)
            ok = torch.isfinite(loss) & logits_ok
        else:
            vector = torch.zeros(len(self._names), device=rt.device)
            ok = torch.ones((), dtype=torch.bool, device=rt.device)
        if rt.world_size > 1:
            self._all_reduce_gradients(batch is not None)
        gradients = [p.grad for p in self._parameters if p.grad is not None]
        if rt.train_config.max_grad_norm is not None:
            norm = torch.nn.utils.clip_grad_norm_(self._parameters, rt.train_config.max_grad_norm, error_if_nonfinite=False)
        else:
            norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in gradients]))
        rt.optimizer.step()
        finite_parameters = torch.isfinite(torch.stack(torch._foreach_norm(self._parameters))).all()
        ok = ok & torch.isfinite(norm) & finite_parameters
        return torch.cat([vector, norm.detach().float().reshape(1), ok.float().reshape(1),
            torch.ones(1, device=rt.device) if batch is not None else torch.zeros(1, device=rt.device)])

    def _all_reduce_gradients(self, participating):
        """Sum gradients across ranks, then divide by the number of ranks with a batch."""
        torch = _torch(); rt = self.runtime
        import torch.distributed as dist
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad for p in self._parameters]
        flag = torch.full((1,), float(participating), dtype=gradients[0].dtype, device=gradients[0].device)
        flat = torch.cat([g.reshape(-1) for g in gradients] + [flag])
        dist.all_reduce(flat, group=rt.process_group)
        count = flat[-1].clamp(min=1)
        offset = 0
        for parameter, gradient in zip(self._parameters, gradients):
            size = gradient.numel()
            parameter.grad = (flat[offset:offset + size] / count).view_as(gradient)
            offset += size

    # -- loop ---------------------------------------------------------------
    def train(self, store, *, window=None, max_updates=None):
        """Continue the runtime's cursor over ``store``; returns per-update metrics.

        The device finiteness flag is read every ``check_interval`` updates, at
        each epoch end and on return. A failure raises ``NonFiniteUpdate`` naming
        the update window. The runtime is then marked failed; reload the last
        checkpoint.
        """
        rt = self.runtime; torch = _torch(); config = rt.train_config
        if rt.failed:
            raise RuntimeError('runtime failed a finiteness check; reload the last checkpoint: ' + rt.failed)
        if max_updates is not None and (type(max_updates) is not int or max_updates < 0):
            raise ValueError('nonnegative update budget required')
        order = self._bind(store, window)
        cursor = rt.cursor; pad = rt.v2_config.pads(self.mode)
        updates = []; pending = []; current_rate = None
        lr_start = rt.v2_config.lr_start
        campaign = rt.v2_config.campaign
        campaign_start = None if campaign is None else CampaignStart(lr_start, config.learning_rate)
        start_step, start_row = rt.steps, rt.rows
        with v5._rng_scope(torch, rt.device, state=rt.rng):
            rt.model.train()
            while not cursor['complete'] and (max_updates is None or len(updates) + len(pending) < max_updates):
                epoch, step = cursor['epoch'], cursor['step']
                if campaign is not None:
                    rate = _campaign_rate(campaign, campaign_start, rt.window, cursor, rt.steps)
                else:
                    rate = (learning_rate(config, rt.window, epoch + 1) if lr_start is None
                            else lr_start.rate(config.learning_rate, rt.steps))
                if rate != current_rate:
                    for group in rt.optimizer.param_groups:
                        group['lr'] = rate
                    current_rate = rate
                batch, real, host = self._batch(store, order, epoch, order.rank_batch(step, rt.rank), pad and self.mode != 'reference')
                self._buffer[len(pending)].copy_(self._step(batch, store, host))
                rt.steps += 1; rt.rows += order.step_rows(step)
                pending.append(dict(optimizer_step=rt.steps, owner_rows=real, learning_rate=rate,
                    learning_rate_epoch=epoch + 1, epoch=epoch, epoch_step=step))
                cursor['step'] += 1
                epoch_end = cursor['step'] == cursor['steps_per_epoch']
                if epoch_end:
                    cursor['step'] = 0; cursor['epoch'] += 1
                    cursor['complete'] = cursor['epoch'] == cursor['epochs']
                if len(pending) == len(self._buffer) or epoch_end:
                    updates.extend(self._flush(pending)); pending = []
            if pending:
                updates.extend(self._flush(pending))
            rt.rng = v5._rng_state(torch, rt.device.startswith('cuda'))
        report = dict(schema=V2_SCHEMA, steps=rt.steps, rows=rt.rows, complete=cursor['complete'],
            cursor=dict(cursor), updates=updates, mode=self.mode_report())
        if lr_start is not None:
            report['lr_start'] = dict(policy=asdict(lr_start), declared_window=asdict(rt.window),
                start_update=start_step, end_update=rt.steps, start_row=start_row, end_row=rt.rows)
        return report

    def _flush(self, pending):
        torch = _torch(); rt = self.runtime
        values = self._buffer[:len(pending)]
        if rt.world_size > 1:
            import torch.distributed as dist
            flags = values[:, -2].clone()
            dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=rt.process_group)
            values = torch.cat([values[:, :-2], flags[:, None], values[:, -1:]], 1)
        host = values.cpu().tolist()
        results = []
        for record, row in zip(pending, host):
            if row[-2] != 1.0:
                first = record['optimizer_step']; window = (pending[0]['optimizer_step'], pending[-1]['optimizer_step'])
                rt.failed = (f'non-finite loss, gradient or parameter in update window steps {window[0]}..{window[1]} '
                    f'(first failing step {first}, epoch {record["epoch"] + 1}, epoch step {record["epoch_step"]})')
                raise NonFiniteUpdate(rt.failed, first_step=first, window=window)
            metrics = dict(record)
            if row[-1] == 1.0:
                for name, value in zip(self._names, row):
                    metrics[name] = int(value) if name.endswith('_count') else value
                metrics['stability_sums'] = {name: metrics[name] for name in _STABILITY_SUMS}
                _stability_metrics(metrics)
            metrics['gradient_norm'] = row[len(self._names)]
            results.append(metrics)
        return results


def _same_device(actual, requested):
    torch = _torch()
    requested = torch.device(requested)
    return actual.type == requested.type and (requested.index is None or actual.index == requested.index)


# ---------------------------------------------------------------------------
# Checkpoint


def _canonical_optimizer_state(optimizer):
    """The v5 AdamW state_dict form: v5 group flags, CPU float32 step counters."""
    torch = _torch()
    state = optimizer.state_dict()
    groups = []
    for group in state['param_groups']:
        groups.append(dict(group, **_V5_GROUP_FLAGS))
    values = {}
    for key, entry in state['state'].items():
        values[key] = {name: value.detach().to('cpu', torch.float32 if name == 'step' else value.dtype, copy=True)
                       for name, value in entry.items()}
    return dict(state=values, param_groups=groups)


def _load_optimizer_state(optimizer, saved):
    current = optimizer.param_groups[0]
    groups = [dict(group, **{name: current[name] for name in _V5_GROUP_FLAGS}) for group in saved['param_groups']]
    optimizer.load_state_dict(dict(state=saved['state'], param_groups=groups))


def _v5_metadata(runtime):
    shim = v5.Runtime(runtime.model_config, runtime.loss_config, runtime.train_config, runtime.model,
        runtime.optimizer, runtime.rng, runtime.source_contract, steps=runtime.steps, rows=runtime.rows,
        self_moves=runtime.self_moves)
    metadata = v5._metadata(shim)
    metadata.update(runtime._checkpoint_token_backward())
    if runtime.damage_calc is not None:
        metadata['damage_calc'] = dict(runtime.damage_calc)
    if runtime.v5_calc is not None:
        metadata['v5_calc'] = dict(runtime.v5_calc)
    from .posterior_law_flag import run_declaration, write_declaration
    # the version and its law hash, only when declared: law-off metadata is unchanged
    if runtime.set_source_mixture is None:
        write_declaration(metadata, *run_declaration(runtime.set_posterior_law, runtime.set_source))
    else:
        from .mixture_layers import fields, calc_fields
        metadata.update(calc_fields(runtime))
        metadata.update(fields(runtime.set_source_mixture, runtime.mechanics_revision, runtime.set_posterior_law))
    from . import set_source as declared_source
    declared_source.write_declaration(metadata, runtime.set_source)   # only when declared: undeclared metadata is unchanged
    from . import mechanics_revision as declared_mechanics
    declared_mechanics.write_declaration(metadata, runtime.mechanics_revision)   # likewise
    if runtime.set_source_mixture is not None:   # likewise
        from . import set_source_mixture as declared_mixture
        declared_mixture.write_declaration(metadata, runtime.set_source_mixture)
    return metadata


def _v2_section(runtime, rng_by_rank):
    config = asdict(runtime.v2_config)
    config.update(runtime._checkpoint_token_backward())
    if runtime.v2_config.lr_start is None:
        config.pop('lr_start')
    if runtime.v2_config.campaign is None:
        config.pop('campaign')
    section = dict(schema=V2_SCHEMA, config=config, world_size=runtime.world_size,
        steps=runtime.steps, rows=runtime.rows, cursor=runtime.cursor, order=runtime.order,
        window=None if runtime.window is None else asdict(runtime.window),
        optimizer_flags={name: runtime.optimizer.param_groups[0][name] for name in _V5_GROUP_FLAGS},
        rng_by_rank=rng_by_rank)
    if runtime.v2_config.lr_start is not None:
        section['lr_start_origin'] = runtime.lr_start_origin
    return section


def _v2_digest(section):
    return _sha({key: value for key, value in section.items() if key != 'rng_by_rank'})


def _validate_lr_start_checkpoint(section, metadata, optimizer, config, lr_start, campaign=None):
    """Verify the saved update clock against its bound input and last applied LR."""
    if lr_start is None:
        if 'lr_start_origin' in section or 'lr_start' in section['config']:
            raise ValueError('incomplete LR-start declaration in checkpoint')
        return None
    lr_start.validate_training(config)
    if 'lr_start_origin' not in section:
        raise ValueError('LR-start checkpoint missing its window origin')
    steps, rows = section['steps'], section['rows']
    if any(type(value) is not int or value < 0 or type(metadata.get(key)) is not int or metadata[key] != value
           for key, value in (('steps', steps), ('rows', rows))):
        raise ValueError('LR-start checkpoint counters differ')
    groups = optimizer.get('param_groups')
    last_rate = config.learning_rate if steps == 0 else lr_start.rate(config.learning_rate, steps - 1)
    origin, cursor, order, raw_window = (section[key] for key in
        ('lr_start_origin', 'cursor', 'order', 'window'))
    if cursor is None:
        if steps or rows or any(value is not None for value in (origin, order, raw_window)):
            raise ValueError('unbound LR-start checkpoint has progress')
        _require_optimizer_rate(groups, last_rate)
        return None
    if type(origin) is not tuple or len(origin) != 2 or any(type(x) is not int or x < 0 for x in origin):
        raise ValueError('invalid LR-start window origin')
    if type(raw_window) is not dict or type(order) is not dict or type(cursor) is not dict:
        raise ValueError('LR-start checkpoint missing window or batch accounting')
    window = v5.DeclaredGameWindow(**raw_window)
    if window.start_game == 0 and origin != (0, 0):
        raise ValueError('the first LR-start window must begin at the initial counters')
    if section['config'].get('distributed_rows'):
        counts = order.get('global_counts')
        ranks = section['world_size']
        if (type(counts) is not list or type(ranks) is not int or ranks < 1
                or config.batch_size % ranks or order.get('rank_count') != ranks
                or order.get('batch_size') != config.batch_size // ranks
                or order.get('rows') != len(counts) * order['batch_size']
                or any(type(count) is not int or not 0 < count <= config.batch_size for count in counts)):
            raise ValueError('invalid canonical LR-start batch counts')
    else:
        segments = order.get('segments')
        if (type(segments) is not list or any(type(count) is not int or count < 0 for count in segments)
                or order.get('rows') != sum(segments) or order.get('batch_size') != config.batch_size
                or order.get('world_size') != section['world_size']):
            raise ValueError('invalid LR-start batch order')
        geometry = BatchOrder(order['rows'], segments, config.batch_size,
            order=order['order'], seed=order['seed'], world_size=section['world_size'])
        counts = [geometry.step_rows(i) for i in range(geometry.steps_per_epoch)]
    epoch, step = cursor.get('epoch'), cursor.get('step')
    complete = cursor.get('complete')
    if (not counts or type(epoch) is not int or type(step) is not int or type(complete) is not bool
            or not 0 <= epoch <= config.epochs or not 0 <= step < len(counts)
            or cursor.get('epochs') != config.epochs or cursor.get('steps_per_epoch') != len(counts)
            or complete != (epoch == config.epochs) or complete and step != 0
            or steps != origin[0] + epoch * len(counts) + step
            or rows != origin[1] + epoch * sum(counts) + sum(counts[:step])):
        raise ValueError('LR-start checkpoint cursor and counters differ')
    if campaign is not None:
        start = CampaignStart(lr_start, config.learning_rate)
        # The first child save can carry the original completed parent window.
        child_parent = campaign.cooldown.parent if campaign.cooldown is not None else None
        last_rate = _campaign_rate(campaign, start, window, cursor, steps, last_applied=True)
        if (child_parent is not None and window.end_game == child_parent.declared_games and complete
                and steps == child_parent.completed_updates):
            if campaign.cooldown.hold_rate is not None:
                # A re-warmed fork may branch from a decayed parent; its origin keeps the parent's applied rate.
                last_rate = child_parent.applied_lr
            elif last_rate != child_parent.applied_lr:
                raise ValueError('cooldown origin must match the parent applied rate')
        else:
            campaign.validate_next_window(start, window, origin[0])
    _require_optimizer_rate(groups, last_rate)
    return origin


def _require_optimizer_rate(groups, expected):
    if not isinstance(groups, list) or not groups or any(
            type(group) is not dict or type(group.get('lr')) is not float or group['lr'] != expected
            for group in groups):
        raise ValueError('LR-start optimizer rate differs from the saved update clock')


class CheckpointWriteError(RuntimeError):
    """The rank-zero checkpoint writer reported a common terminal failure."""


def save_checkpoint(path, runtime, *, run_declaration=None):
    """Write a v5-format checkpoint with a ``v2`` resume section; never overwrite.

    ``gpu_engine.v5_model.export`` reads it directly. ``metadata.progress`` is
    None because the V2 cursor lives in ``v2``. Under DDP every rank calls this;
    rank 0 writes the file, with each rank's RNG state.

    ``run_declaration``: a declared run's (set source, mechanics revision, law version, calculator commitment) from
    its ADMITTED PLAN, never from the runtime: what is written is compared with it (``_check_saved_declaration``).
    Absent: exactly as before.
    """
    if type(runtime) is not Runtime:
        raise ValueError('V2 runtime required')
    if type(runtime.self_moves) is not bool:
        raise ValueError('explicit bool runtime self_moves required')
    if runtime.failed:
        raise RuntimeError('refusing to checkpoint a runtime that failed a finiteness check')
    rng_by_rank = [runtime.rng]
    if runtime.world_size > 1:
        import torch.distributed as dist
        rng_by_rank = [None] * runtime.world_size
        dist.all_gather_object(rng_by_rank, runtime.rng, group=runtime.process_group)
    path = Path(path)
    if runtime.world_size == 1:
        return _write_checkpoint(path, runtime, rng_by_rank, run_declaration)
    receipt = None
    error = None
    if runtime.rank == 0:
        try:
            receipt = _write_checkpoint(path, runtime, rng_by_rank, run_declaration)
        except Exception as exc:
            error = exc
    outcome = [None if error is None else f'{type(error).__name__}: {error}']
    dist.broadcast_object_list(outcome, src=0, group=runtime.process_group)
    if outcome[0] is not None:
        message = f'rank 0 checkpoint write failed: {outcome[0]}'
        raise CheckpointWriteError(message) from error
    dist.barrier(group=runtime.process_group)
    return receipt


def _check_saved_declaration(payload, runtime, run_declaration, *, context='checkpoint save'):
    """What a declared run's checkpoint actually holds against its ADMITTED PLAN's declarations (passed in by the run,
    never read back from the runtime): the metadata's set source, mechanics revision and set-posterior law (version and
    hash, recomputed from the plan's law and set source), and, presence and equality, the calculator: the layer
    declaration and tables written hash to the plan's ``v5_calc_sha256``, and the runtime's own commitment is the
    plan's. A plan without a calculator: none written."""
    from . import set_source as declared_source, mechanics_revision as declared_mechanics, v5_calc_model as v5_layer
    from .posterior_law_flag import read_declaration, require_equal_declaration, run_declaration as law_of
    if runtime.set_source_mixture is not None:
        from .mixture_layers import origin, read_layers
        expected = origin(runtime)
        if (type(run_declaration) is not tuple or tuple(map(type, run_declaration)) != tuple(map(type, expected))
                or run_declaration != expected or runtime.v5_calc is not None or runtime.v5_calc_tables is not None):
            raise ValueError(f'{context}: mixture run declaration differs')
        read_layers(payload['metadata'], runtime, context)
        from .mixture_v5_calc import checkpoint_bundle
        checkpoint_bundle(payload, runtime)
        return
    if type(run_declaration) is not tuple or len(run_declaration) != 4:
        raise ValueError(f'{context}: the run declaration is (set source, mechanics revision, law, v5_calc_sha256)')
    set_source, revision, law, commitment = run_declaration
    if declared_source.check(set_source, context=context) is None and declared_mechanics.check(revision, context=context) is None:
        raise ValueError(f'{context}: a run declaration names a set source or a mechanics revision')
    metadata = payload['metadata']
    declared_source.require_equal(declared_source.read_declaration(metadata, context=context)[0], set_source,
                                  context=context)
    declared_mechanics.require_equal(declared_mechanics.read_declaration(metadata, context=context), revision,
                                     context=context)
    require_equal_declaration(read_declaration(metadata, context=context), law_of(law, set_source), context=context)
    layer = metadata.get(v5_layer.METADATA_KEY)
    held = runtime.v5_calc_sha256
    if commitment is None:
        if layer is not None or v5_layer.TABLES_KEY in payload or held is not None:
            raise ValueError(f'{context}: the run commits no calculator, but the checkpoint carries one')
        return
    if layer is None or v5_layer.TABLES_KEY not in payload:
        raise ValueError(f'{context}: the run commits calculator {commitment}, but the checkpoint carries none')
    from .declared_binding import check_calculator, check_calculator_inputs
    check_calculator(v5_layer.tables_from_payload(payload), layer, commitment, context=context)
    check_calculator_inputs(layer, set_posterior_law=law, set_source=set_source, mechanics_revision=revision,
                            context=context)
    if type(held) is not str or held != commitment:
        raise ValueError(f"{context}: the runtime's calculator commitment {held!r} is not the run's {commitment}")


def _write_checkpoint(path, runtime, rng_by_rank, run_declaration=None):
    if path.exists():
        raise FileExistsError(path)
    torch = _torch()
    metadata = _v5_metadata(runtime)
    section = _v2_section(runtime, rng_by_rank)
    payload = dict(metadata=metadata, metadata_sha256=_sha(metadata),
        state_dict={name: value.detach().to('cpu', copy=True) for name, value in runtime.model.state_dict().items()},
        optimizer_state=_canonical_optimizer_state(runtime.optimizer), rng=rng_by_rank[0],
        v2=section, v2_sha256=_v2_digest(section))
    if runtime.damage_calc is not None:
        from . import damage_calc_model as calc_model
        payload[calc_model.TABLES_KEY] = calc_model.payload_tables(runtime.calc_tables)
    if runtime.v5_calc is not None:
        from . import v5_calc_model as v5_layer
        payload[v5_layer.TABLES_KEY] = v5_layer.payload_tables(runtime.v5_calc_tables)
    if runtime.mixture_bundle is not None:
        from . import mixture_v5_calc as mc
        mc.check_bundle(runtime.mixture_bundle, runtime.set_source_mixture, runtime.mechanics_revision, runtime.v5_calc_sha256)
        payload[mc.PAYLOAD_KEY] = {m.format_id: mc.cm.payload_tables(m.tables) for m in runtime.mixture_bundle.members}
    entry = _issued_entry(runtime)
    issued = None if entry is None else entry[0]
    if issued is None:
        if runtime.declared_origin is not None:
            raise ValueError('checkpoint save: a declared runtime is saved only as the object the trainer issued; this '
                             'is a copy or replacement of one')
        if _declared_part(runtime.model) or _declared_part(runtime.optimizer):
            raise ValueError("checkpoint save: the runtime holds a declared runtime's model or optimizer but is not "
                             'that runtime (a copy with its declaration changed or removed)')
        if runtime.set_source is not None or runtime.mechanics_revision is not None or runtime.v5_calc_sha256 is not None:
            raise ValueError('checkpoint save: the runtime carries declarations it was not created or restored with')
    if issued is not None:
        origin = runtime.declared_origin
        if (type(origin) is not tuple or len(origin) != len(issued)
                or tuple(map(type, origin)) != tuple(map(type, issued)) or origin != issued):
            raise ValueError('checkpoint save: the runtime\'s declared origin is not the one it was issued with')
        if _issued_config(runtime) != entry[1]:
            raise ValueError('checkpoint save: the runtime\'s model configuration is not the one it was created or '
                             'restored with')
        _check_model_vocabularies(runtime.model_config, issued[0], context='checkpoint save')
        # A runtime created or restored declared is saved only against its admitted plan's declaration, which must be
        # the one it was created or restored with (so changing or removing the runtime's fields, together or apart,
        # never reaches the file).
        if run_declaration is None:
            raise ValueError("checkpoint save: a declared runtime is saved only against its admitted plan's declaration "
                             "(run_declaration); none was given")
        if type(run_declaration) is not tuple or len(run_declaration) != len(issued) or any(
                value is not None and type(value) not in (str, int) for value in run_declaration) \
                or tuple(map(type, run_declaration)) != tuple(map(type, issued)) or run_declaration != issued:
            raise ValueError(f'checkpoint save: the run declaration {run_declaration!r} is not the one this runtime was '
                             f'created or restored with')
    if run_declaration is not None:   # first: what is written, against the admitted plan's declarations
        _check_saved_declaration(payload, runtime, run_declaration)
    # A declared run saves only the tables it actually retains, re-hashed against the run's commitment.
    if runtime.set_source_mixture is None:
        _check_run_calculator(None if runtime.v5_calc is None else (runtime.v5_calc_tables, runtime.v5_calc),
                          runtime.set_source, runtime.mechanics_revision, runtime.v5_calc_sha256, context='checkpoint save')
    _validate_lr_start_checkpoint(section, metadata, payload['optimizer_state'],
        runtime.train_config, runtime.v2_config.lr_start, runtime.v2_config.campaign)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', suffix='.tmp',
                                     buffering=1024 * 1024, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink()
    receipt = dict(path=str(path), sha256=v5_data._file_sha(path), steps=runtime.steps, rows=runtime.rows,
        schema=v5.CHECKPOINT_SCHEMA, v2_schema=V2_SCHEMA)
    from .checkpoint_self_moves import _writer_receipt
    receipt['encoding_receipt'] = _writer_receipt(path, checkpoint_sha256=receipt['sha256'],
        metadata_sha256=payload['metadata_sha256'], self_moves=runtime.self_moves)
    return receipt


def load_checkpoint(path, *, enable_v5=False, v2_config=None, expected_model_config=None, expected_loss_config=None,
                    expected_train_config=None, device=None, process_group=None, expected_self_moves=None,
                    off_provenance=None, expected_checkpoint_sha256=None, damage_calc=None, calc_warm_start=False,
                    allow_world_size_change=False, set_posterior_law=None, law_warm_start=False, v5_calc=None,
                    learner_token_backward=None, committed_report=None, set_source=None, mechanics_revision=None,
                    v5_calc_sha256=None, pre_layer=None, set_source_mixture=None):
    """Resume a V2 checkpoint exactly: model, optimizer, RNG, cursor and counters.

    ``v2_config`` may change execution-only choices (mode, check interval,
    optimizer kernel). Fixed calculator mixtures require the saved execution mode.
    ``order``/``order_seed`` must match an unfinished cursor.
    ``allow_world_size_change`` (2026-12-02, branch forks at a smaller world size): a checkpoint saved at a completed round
    boundary (complete cursor) may load at another world size; the next window binds a new batch order. Counters, optimizer state and
    the global batch are world-size independent; rank r takes the saved rank r % saved_world_size RNG stream.

    Pass ``learner_token_backward=(FIXED_ROLE_FP32, original_parent_sha256)`` on adoption and every subsequent
    restore. Adoption requires the four-rank committed round report naming these checkpoint bytes. A later
    checkpoint carries the original parent binding and can also resume a partially completed round.
    """
    world_size, _ = _distributed(process_group)
    error = None
    try:
        runtime, digest, parent = _restore_checkpoint(path, enable_v5=enable_v5, v2_config=v2_config,
            expected_model_config=expected_model_config, expected_loss_config=expected_loss_config,
            expected_train_config=expected_train_config, device=device, process_group=process_group,
            expected_self_moves=expected_self_moves, off_provenance=off_provenance,
            expected_checkpoint_sha256=expected_checkpoint_sha256, world_size=world_size, damage_calc=damage_calc,
            calc_warm_start=calc_warm_start, allow_world_size_change=allow_world_size_change,
            set_posterior_law=set_posterior_law, law_warm_start=law_warm_start, v5_calc=v5_calc,
            learner_token_backward=learner_token_backward, committed_report=committed_report, set_source=set_source,
            mechanics_revision=mechanics_revision, v5_calc_sha256=v5_calc_sha256, pre_layer=pre_layer,
            set_source_mixture=set_source_mixture)
    except Exception as exc:
        if world_size == 1:
            raise
        error = exc
        digest = parent = None
    if world_size > 1:
        import torch.distributed as dist
        inputs = [None] * world_size
        dist.all_gather_object(inputs, (digest, parent, None if error is None else str(error)), group=process_group)
        for rank, (_, _, failure) in enumerate(inputs):
            if failure is not None:
                raise ValueError(f'rank {rank} checkpoint resume failed: {failure}') from error
        if any((other, anchor) != (digest, parent) for other, anchor, _ in inputs):
            raise ValueError('ranks must resume the same immutable checkpoint bytes and token backward binding')
        _broadcast_parameters(runtime)
    runtime._token_backward_parent_sha256 = parent
    return runtime


def _restore_checkpoint(path, *, enable_v5, v2_config, expected_model_config, expected_loss_config,
                        expected_train_config, device, process_group, expected_self_moves,
                        off_provenance, expected_checkpoint_sha256, world_size, damage_calc=None,
                        calc_warm_start=False, allow_world_size_change=False, set_posterior_law=None,
                        law_warm_start=False, v5_calc=None, learner_token_backward=None, committed_report=None,
                        set_source=None, mechanics_revision=None, v5_calc_sha256=None, pre_layer=None,
                        set_source_mixture=None):
    """``damage_calc`` = (tables, declaration) or None must equal the checkpoint's own declaration, except that a
    ``calc_warm_start`` (a branch from a parent without the layer) adds a zero projection with fresh AdamW state.
    ``allow_world_size_change`` (branches only) restores a parent saved at another rank count; ranks beyond the
    parent's keep their derived RNG stream."""
    if enable_v5 is not True:
        raise ValueError('explicit v5 trainer enablement required')
    # before the checkpoint is read (a declared run's checkpoint with the legacy layer then refuses below, as the run
    # cannot supply the matching declaration)
    _refuse_declared_legacy_calculator(damage_calc, set_source, mechanics_revision, v5_calc_sha256,
                                       context='checkpoint resume')
    from .checkpoint_self_moves import checked_checkpoint, resolve_self_moves
    checked = checked_checkpoint(path, expected_checkpoint_sha256=expected_checkpoint_sha256)
    if set_source_mixture is not None:
        from types import SimpleNamespace
        from .mixture_layers import read_layers
        from .mixture_v5_calc import check_bundle, checkpoint_bundle
        check_bundle(v5_calc, set_source_mixture, mechanics_revision, v5_calc_sha256)
        if calc_warm_start is not False or law_warm_start is not False or pre_layer is not None:
            raise ValueError('checkpoint resume: mixtures refuse warm starts and pre-layer history')
        expected = SimpleNamespace(set_source_mixture=set_source_mixture, mechanics_revision=mechanics_revision,
                                   mixture_calc=None if v5_calc is None else v5_calc.declaration_json,
                                   v5_calc_sha256=v5_calc_sha256,
                                   self_moves=expected_self_moves, set_posterior_law=set_posterior_law)
        checkpoint_bundle(checked.payload, expected)
        read_layers(checked.metadata, expected, 'checkpoint resume')
    elif 'mixture_law' in checked.metadata or 'mixture_calc' in checked.metadata or 'mixture_v5_calc_tables' in checked.payload:
        raise ValueError('checkpoint resume: unexpected mixture law')
    calc_warm_start, law_warm_start = _proven_warm_starts(checked.sha256, calc_warm_start, law_warm_start, pre_layer,
                                                          set_source, mechanics_revision, v5_calc=v5_calc,
                                                          set_posterior_law=set_posterior_law,
                                                          metadata=checked.payload.get('metadata'))
    self_moves = resolve_self_moves(checked, expected_self_moves=expected_self_moves, off_provenance=off_provenance)
    torch = _torch()
    payload = checked.payload
    metadata = payload.get('metadata', {}); section = payload.get('v2')
    if (metadata.get('schema') != v5.CHECKPOINT_SCHEMA or payload.get('metadata_sha256') != _sha(metadata)
            or metadata.get('training_schema') != TRAINING_CONTRACT_SCHEMA
            or metadata.get('observation_schema') != OBSERVATION_SCHEMA_VERSION_V5
            or metadata.get('source_contract_sha256') != _sha(contract.contract_descriptor())
            or not isinstance(section, dict) or section.get('schema') != V2_SCHEMA
            or payload.get('v2_sha256') != _v2_digest(section)):
        raise ValueError('explicit intact same-source V2 checkpoint required')
    model = V5ModelConfig.from_metadata(metadata['model'])
    loss = V5LossConfig(**{field.name: metadata['loss'][field.name] for field in fields(V5LossConfig)})
    training = v5.TrainConfig(**metadata['training'])
    for expected, actual in ((expected_model_config, model), (expected_loss_config, loss), (expected_train_config, training)):
        if expected is not None and expected != actual:
            raise ValueError('explicit resume configuration differs')
    saved, saved_parent = _read_checkpoint_config(section['config'], metadata)
    if (set_source_mixture is not None and v5_calc is not None and v2_config is not None
            and saved.mode != v2_config.mode):
        raise ValueError('mixture calculator restore requires the original execution mode')
    if set_source_mixture is not None and v5_calc is not None and (
            allow_world_size_change or saved_parent is None and (section['steps'] or learner_token_backward is not None)
            or saved_parent is not None and (not saved.native_embedding_backward or committed_report is None)):
        raise ValueError('mixture calculator restore requires its original four-rank fixed startup and committed cut')
    v2_config = saved if v2_config is None else v2_config
    parent = None
    if saved_parent is not None or learner_token_backward is not None or committed_report is not None:
        parent = _restore_token_backward(checked, saved_parent, learner_token_backward, committed_report,
                                        v2_config, world_size, warm_start=calc_warm_start or law_warm_start)
    if saved.lr_start != v2_config.lr_start:
        raise ValueError('resume requires the original LR-start declaration')
    if saved.campaign != v2_config.campaign:
        raise ValueError('resume requires the original campaign schedule')
    lr_start_origin = _validate_lr_start_checkpoint(section, metadata, payload['optimizer_state'],
        training, saved.lr_start, saved.campaign)
    if saved.distributed_rows != v2_config.distributed_rows:
        raise ValueError('resume cannot change distributed row/loss semantics')
    if saved.role_routing != v2_config.role_routing:
        raise ValueError('resume requires original role routing; switching is unqualified')
    if (saved.native_embedding_backward, saved.fallback_random) != (
            v2_config.native_embedding_backward, v2_config.fallback_random):
        raise ValueError('resume requires original embedding/RNG execution settings')
    if section['cursor'] is not None and not section['cursor']['complete'] and (
            (v2_config.order, v2_config.order_seed) != (saved.order, saved.order_seed)):
        raise ValueError('an unfinished cursor resumes only with its original batch order')
    if world_size != section['world_size'] and not (
            allow_world_size_change is True and (section['cursor'] is None or section['cursor']['complete'])):
        raise ValueError('resume requires the original world size')
    saved_calc = metadata.get('damage_calc')
    if saved_calc is not None:
        from . import damage_calc_model as calc_model
        calc_model.check_declaration(saved_calc, calc_model.tables_from_payload(payload))
        if damage_calc is None or damage_calc[1] != saved_calc:
            raise ValueError('checkpoint damage-calc declaration differs from the run')
    elif damage_calc is not None and not calc_warm_start:
        raise ValueError('run declares the damage calculator but the checkpoint has none (not a warm-start branch)')
    # Workstream P's law: the checkpoint's declaration must equal the run's, except that a branch's first load
    # (law_warm_start) may read a parent saved without it; the branch's own checkpoints then record it.
    from .posterior_law_flag import read_declaration, require_equal_declaration, run_declaration
    saved_law = read_declaration(metadata, context='checkpoint')
    if set_source_mixture is None and not (law_warm_start and saved_law == (None, None)):
        require_equal_declaration(saved_law, run_declaration(set_posterior_law, set_source), context='checkpoint resume')
    # A declared set source: the checkpoint's must equal the run's exactly (no warm start crosses set sources).
    from . import set_source as declared_source
    declared_source.require_equal(declared_source.read_declaration(metadata, context='checkpoint')[0], set_source,
                                  context='checkpoint resume')
    # Likewise a declared mechanics revision: no resume crosses mechanics revisions.
    from . import mechanics_revision as declared_mechanics
    declared_mechanics.require_equal(declared_mechanics.read_declaration(metadata, context='checkpoint'), mechanics_revision,
                                     context='checkpoint resume')
    # Likewise a set-source mixture: its digest covers every format, weight and the shared vocabularies.
    from . import set_source_mixture as declared_mixture
    declared_mixture.require_equal(declared_mixture.read_declaration(metadata, context='checkpoint'), set_source_mixture,
                                   context='checkpoint resume')
    saved_v5 = metadata.get('v5_calc')
    if saved_v5 is not None:
        from . import v5_calc_model as v5_layer
        v5_layer.check_declaration(saved_v5, v5_layer.tables_from_payload(payload))
        # a declared run: the checkpoint's own tables, against the RUN's commitment (not the checkpoint's declaration)
        _check_run_calculator((v5_layer.tables_from_payload(payload), saved_v5), set_source, mechanics_revision,
                              v5_calc_sha256, context='checkpoint resume')
        if set_source is not None or mechanics_revision is not None:   # built under the run's law
            from .declared_binding import check_calculator_inputs
            check_calculator_inputs(saved_v5, set_posterior_law=set_posterior_law, set_source=set_source,
                                    mechanics_revision=mechanics_revision, context='checkpoint resume')
        if v5_calc is None or v5_calc[1] != saved_v5:
            raise ValueError('checkpoint v5 calculator declaration differs from the run')
    elif set_source_mixture is None and v5_calc is not None and not calc_warm_start:
        raise ValueError('run declares the v5 calculator but the checkpoint has none (not a warm-start branch)')
    runtime = _create_runtime(model, loss, training, v2_config, enable_v5=True, device=device,
        process_group=process_group, self_moves=self_moves, damage_calc=damage_calc, set_posterior_law=set_posterior_law,
        v5_calc=v5_calc, set_source=set_source, mechanics_revision=mechanics_revision, v5_calc_sha256=v5_calc_sha256,
        set_source_mixture=set_source_mixture)
    if set_source_mixture is None and v5_calc is not None and saved_v5 is None:
        from . import v5_calc_model as v5_layer
        missing, unexpected = runtime.model.load_state_dict(payload['state_dict'], strict=False)
        added = {'v5_calc.blocks.' + k[len(v5_layer.PARAM_PREFIX):] for k in v5_layer.layer_keys(runtime.model_config.width)}
        if set(missing) != added or unexpected:
            raise ValueError('v5 calculator warm start must add exactly the layer')
        saved_optimizer = payload['optimizer_state']
        group = saved_optimizer['param_groups'][0]
        extra = len(runtime.optimizer.param_groups[0]['params']) - len(group['params'])
        if len(saved_optimizer['param_groups']) != 1 or extra != len(added):
            raise ValueError('v5 calculator warm start expects one AdamW group plus the layer parameters')
        # The layer's parameters are last in model.parameters(); they start with no AdamW state.
        start = len(group['params'])
        saved_optimizer = dict(saved_optimizer, param_groups=[dict(group, params=list(group['params'])
                                                                   + list(range(start, start + extra)))])
        _load_optimizer_state(runtime.optimizer, saved_optimizer)
    elif damage_calc is not None and saved_calc is None:
        from . import damage_calc_model as calc_model
        missing, unexpected = runtime.model.load_state_dict(payload['state_dict'], strict=False)
        if set(missing) != set(calc_model.PARAM_KEYS) or unexpected:
            raise ValueError('damage-calc warm start must add exactly the calc projection')
        saved_optimizer = payload['optimizer_state']
        group = saved_optimizer['param_groups'][0]
        if len(saved_optimizer['param_groups']) != 1 or len(group['params']) + 2 != len(runtime.optimizer.param_groups[0]['params']):
            raise ValueError('damage-calc warm start expects one AdamW group plus the two new parameters')
        # The new projection parameters are last in model.parameters(); they start with no AdamW state.
        start = len(group['params'])
        saved_optimizer = dict(saved_optimizer, param_groups=[dict(group, params=list(group['params']) + [start, start + 1])])
        _load_optimizer_state(runtime.optimizer, saved_optimizer)
    else:
        runtime.model.load_state_dict(payload['state_dict'], strict=True)
        _load_optimizer_state(runtime.optimizer, payload['optimizer_state'])
    if any(not torch.isfinite(parameter).all() for parameter in runtime.model.parameters()):
        raise ValueError('finite V2 checkpoint parameters required')
    runtime.steps = section['steps']; runtime.rows = section['rows']
    runtime.cursor = section['cursor']; runtime.order = section['order']
    runtime.window = None if section['window'] is None else v5.DeclaredGameWindow(**section['window'])
    runtime.lr_start_origin = lr_start_origin
    if runtime.rank < len(section['rng_by_rank']):
        runtime.rng = section['rng_by_rank'][runtime.rank]
    with v5._rng_scope(torch, runtime.device, state=runtime.rng):
        pass
    runtime.model.train(metadata['model_training'])
    return runtime, checked.sha256, parent


def _read_checkpoint_config(settings, metadata):
    mode = token_backward(settings)
    if mode != token_backward(metadata):
        raise ValueError('checkpoint learner token backward declarations differ')
    parent_key = 'learner_token_backward_parent_sha256'
    if mode is None:
        if parent_key in settings or parent_key in metadata:
            raise ValueError('checkpoint token backward parent requires its mode')
        return V2Config(**settings), None
    config = dict(settings)
    del config['learner_token_backward']
    parent = config.pop(parent_key, None)
    if parent is None or parent != metadata.get(parent_key):
        raise ValueError('missing or mismatched checkpoint learner token backward parent SHA-256')
    contract._binding(parent)
    return V2Config(**config), parent


def _restore_token_backward(checked, saved_parent, request, report, config, world_size, *, warm_start):
    """Validate against the same immutable bytes used for model, optimizer and per-rank RNG restore."""
    parent = checked.sha256 if saved_parent is None else saved_parent
    if not isinstance(request, (tuple, list)) or tuple(request) != (FIXED_ROLE_FP32, parent):
        raise ValueError('fixed token backward requires its mode and original parent checkpoint SHA-256')
    section = checked.payload['v2']
    metadata = checked.metadata
    if (warm_start or world_size != 4 or section['world_size'] != 4 or len(section['rng_by_rank']) != 4
            or (section['order'] or {}).get('rank_count') != 4 or not config.distributed_rows
            or config.mode == 'reference' or metadata['training']['precision'] != 'float32'):
        raise ValueError('fixed token backward requires a native four-rank distributed FP32 restore')
    if saved_parent is None or report is not None:
        training = report.get('training') if isinstance(report, dict) else None
        if (not isinstance(training, dict) or not isinstance(training.get('mode'), dict) or report.get('world_size') != 4
                or report.get('snapshot', {}).get('checkpoint_sha256') != checked.sha256
                or (section['cursor'] or {}).get('complete') is not True or section['steps'] <= 0
                or any(training.get(k) != section[k] or metadata.get(k) != section[k] for k in ('steps', 'rows'))
                or token_backward(training['mode']) != (None if saved_parent is None else FIXED_ROLE_FP32)):
            raise ValueError('fixed token backward requires the matching committed four-rank round report')
    return parent


def advance_campaign_step(runtime, committed_game):
    """Advance one pending cut for the updates after the exact committed boundary."""
    campaign = runtime.v2_config.campaign
    if (campaign is None or runtime.cursor is None or not runtime.cursor['complete'] or runtime.window is None
            or runtime.window.end_game != committed_game or runtime.steps < runtime.v2_config.lr_start.warmup_updates):
        raise ValueError('campaign advance requires the current completed game boundary after warmup')
    updated = campaign.advance_next_step(committed_game)
    runtime.v2_config = replace(runtime.v2_config, campaign=updated)
    return updated


def set_learner_dropout(model, probability):
    """Learner-only dropout override; actors never apply dropout. Returns the modules changed.

    Covers every ``nn.Dropout`` and the attention-weight dropout of ``nn.MultiheadAttention``.
    Apply before the Trainer compiles its step. Model config, weights and exports are unchanged.
    """
    torch = _torch()
    if type(probability) is not float or not 0 <= probability < 1:
        raise ValueError('learner dropout must be a float in [0, 1)')
    changed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = probability; changed += 1
        elif isinstance(module, torch.nn.MultiheadAttention):
            module.dropout = probability; changed += 1
    return changed


def _fork_schedule(runtime, parent_checkpoint_sha256, *, start_game, end_game, rewarm=None, linear_tail=None):
    """The finite child schedule of a completed campaign parent, anchored at the parent's own counters and rate."""
    campaign = runtime.v2_config.campaign
    if (campaign is None or runtime.cursor is None or not runtime.cursor['complete'] or runtime.window is None
            or runtime.window.end_game != start_game):
        raise ValueError('cooldown requires the verified completed campaign parent at its declared game')
    if rewarm is not None and linear_tail is not None:
        raise ValueError('a fork declares a re-warmed schedule or a linear tail, never both')
    start = CampaignStart(runtime.v2_config.lr_start, runtime.train_config.learning_rate)
    anchor = CheckpointAnchor(parent_checkpoint_sha256, start_game, runtime.steps,
                              runtime.optimizer.param_groups[0]['lr'])
    if linear_tail is not None:
        return campaign.fork_linear_tail(start, anchor, end_game=end_game, final_rate=linear_tail)
    if rewarm is not None:
        return campaign.fork_rewarm(start, anchor, end_game=end_game, **rewarm)
    return campaign.fork_cooldown(start, anchor, end_game=end_game)


def load_campaign_cooldown(path, *, parent_checkpoint_sha256, start_game, end_game, rewarm=None, linear_tail=None,
                           **resume_options):
    """Copy verified trainer state into a separate finite cooldown lineage.

    ``rewarm`` (hold_rate, hold_end_game, final_rate) selects the declared re-warmed fork schedule. ``linear_tail`` (a
    floor above zero) selects a linear decay from the parent's applied rate to that floor at ``end_game``.
    """
    contract._binding(parent_checkpoint_sha256)
    runtime = load_checkpoint(path, expected_checkpoint_sha256=parent_checkpoint_sha256, **resume_options)
    if runtime.learner_token_backward is not None:
        # Fixed token backward starts only from a scratch initializer or resumes its own run; no cooldown lineage.
        raise ValueError('fixed token backward has no cooldown fork')
    child = _fork_schedule(runtime, parent_checkpoint_sha256, start_game=start_game, end_game=end_game, rewarm=rewarm,
                           linear_tail=linear_tail)
    runtime.v2_config = replace(runtime.v2_config, campaign=child)
    return runtime


def check_specialize_models(parent, target):
    """The weights of ``parent`` mean the same thing in ``target``: every configuration field is equal, down to the
    category binding, and the label axes hold the same moves and species in the same order. Only the per-species variant
    counts and their source digest may differ: they describe the new set list, and no weight's shape depends on them."""
    left, right = parent.metadata(), target.metadata()
    data = ('label_vocabulary', 'label_vocabulary_sha256')
    changed = sorted(key for key in left.keys() | right.keys() if key not in data and left.get(key) != right.get(key))
    if changed:
        raise ValueError(f'specialize fork: the target model differs from the checkpoint in {changed}')
    old, new = parent.label_vocabulary, target.label_vocabulary
    if (old.moves, old.species) != (new.moves, new.species):
        raise ValueError('specialize fork: the target label vocabulary has other moves or species (or another order)')


def load_specialized(path, *, parent_checkpoint_sha256, parent_declaration, optimizer, lr_schedule, model_config,
                     loss_config, train_config, v2_config, device=None, process_group=None, self_moves,
                     off_provenance=None, set_source, mechanics_revision, set_posterior_law=None, v5_calc=None,
                     v5_calc_sha256=None, start_game=None, end_game=None, rewarm=None, linear_tail=None,
                     set_source_mixture=None, parent_startup=None, parent_report=None):
    """Fork a trained checkpoint onto one target set source (post-training on a new meta).

    ``set_source_mixture`` replaces ``set_source`` for a target declared on the shared Gen 3 vocabulary (a one-format
    declaration for one new meta). Its category rows and label axes are the cross-meta parent's own.

    A resume refuses another set source, and still does. This is a separate, explicit transfer. The parent is first
    restored as what it is, against ``parent_declaration``: a dict with exactly ``set_source``, ``set_source_mixture``,
    ``mechanics_revision``, ``set_posterior_law`` and ``v5_calc_sha256``, from the parent run's own declaration. Then a
    new runtime is issued under the target's declarations and takes the parent's weights, strictly.

    ``optimizer``: 'carry' keeps the AdamW moments and step counts; 'reset' starts AdamW fresh.
    ``lr_schedule``: 'carry' continues the parent's game and update clock into a declared finite child schedule
    (``rewarm`` or ``linear_tail``, over ``start_game``..``end_game``); 'reset' starts a new clock at zero under
    ``v2_config``'s own warmup and campaign.

    The dropout stream is the target run's own, from its seed. A fixed mixture fork verifies the parent's
    startup and committed cut, then publishes an independent child initializer. On several ranks each rank loads the same verified bytes.
    """
    from . import set_source as declared_source, set_source_mixture as declared_mixture
    from . import mechanics_revision as declared_mechanics
    from .checkpoint_self_moves import checked_checkpoint
    contract._binding(parent_checkpoint_sha256)
    if optimizer not in ('carry', 'reset') or lr_schedule not in ('carry', 'reset'):
        raise ValueError("specialize fork: optimizer and lr_schedule are each 'carry' or 'reset'")
    fields_ = {'set_source', 'set_source_mixture', 'mechanics_revision', 'set_posterior_law', 'v5_calc_sha256'}
    fixed = set_source_mixture is not None and v5_calc is not None
    if fixed:
        from .mixture_v5_calc import check_bundle
        check_bundle(v5_calc, set_source_mixture, mechanics_revision, v5_calc_sha256)
        fields_.add('mixture_calc')
        if parent_startup is None or parent_report is None:
            raise ValueError('specialize requires parent fixed startup and committed cut')
    if type(parent_declaration) is not dict or set(parent_declaration) != fields_:
        raise ValueError(f'specialize fork: the parent declaration states exactly {sorted(fields_)}')
    if set_source_mixture is not None and (set_posterior_law is not None or parent_declaration['set_posterior_law'] is not None):
        from types import SimpleNamespace
        from .mixture_layers import compatible
        if parent_declaration['set_source_mixture'] is None:
            raise ValueError('specialize fork: mixture law requires a mixture parent')
        producer = SimpleNamespace(**parent_declaration, self_moves=self_moves)
        compatible(producer, SimpleNamespace(set_source_mixture=set_source_mixture, self_moves=self_moves,
                   mixture_calc=v5_calc.declaration_json if fixed else None, v5_calc_sha256=v5_calc_sha256,
                   mechanics_revision=mechanics_revision, set_posterior_law=set_posterior_law))
    if set_source is None and set_source_mixture is None:
        raise ValueError('specialize fork: the target declares its set source')
    if type(v2_config) is not V2Config:
        raise ValueError('explicit V2 configuration required')
    if v2_config.campaign is not None and v2_config.campaign.cooldown is not None:
        raise ValueError('specialize fork: a finite child schedule is derived from the parent, not passed in')
    checked = checked_checkpoint(path, expected_checkpoint_sha256=parent_checkpoint_sha256)
    metadata = checked.metadata
    for read, key, equal in ((lambda m: declared_source.read_declaration(m, context='checkpoint')[0], 'set_source',
                              declared_source.require_equal),
                             (lambda m: declared_mechanics.read_declaration(m, context='checkpoint'),
                              'mechanics_revision', declared_mechanics.require_equal)):
        equal(read(metadata), parent_declaration[key], context='specialize fork parent')
    if metadata.get('damage_calc') is not None:
        raise ValueError('specialize fork: a parent with the legacy damage calculator is refused')
    parent_calc = None
    if fixed:
        from .mixture_v5_calc import checkpoint_bundle
        parent_calc = checkpoint_bundle(checked.payload, producer)
    if metadata.get('v5_calc') is not None:
        from . import v5_calc_model as v5_layer
        parent_calc = (v5_layer.tables_from_payload(checked.payload), metadata['v5_calc'])
    if (parent_calc is None) != (v5_calc is None):
        raise ValueError('specialize fork: the parent and the target must both have the v5 calculator layer, or neither')
    if lr_schedule == 'carry' and _distributed(process_group)[0] != (checked.payload.get('v2') or {}).get('world_size'):
        raise ValueError("specialize fork: carrying the LR schedule needs the parent's rank count")
    parent = load_checkpoint(path, enable_v5=True, device=device, expected_self_moves=self_moves,
                             off_provenance=off_provenance, expected_checkpoint_sha256=parent_checkpoint_sha256,
                             allow_world_size_change=not fixed, v5_calc=parent_calc,
                             **(dict(process_group=process_group, learner_token_backward=(FIXED_ROLE_FP32, parent_startup),
                                     committed_report=parent_report) if fixed else {}),
                             **{k: v for k, v in parent_declaration.items() if k != 'mixture_calc'})
    if fixed:
        from . import v2_rank_state
        records = v2_rank_state.check_agreement(parent_report.get('rank_state'), parent.world_size)
        v2_rank_state.check_restored(v2_rank_state.rank_state(parent), records[parent.rank])
    if parent.cursor is None or not parent.cursor['complete']:
        raise ValueError('specialize fork: the parent must be a trained checkpoint at a completed round')
    check_specialize_models(parent.model_config, model_config)
    if parent.v2_config.distributed_rows != v2_config.distributed_rows:
        raise ValueError('specialize fork: the target cannot change distributed row/loss semantics')
    if lr_schedule == 'carry':
        if start_game is None or end_game is None or (rewarm is None) == (linear_tail is None):
            raise ValueError('specialize fork: carrying the LR schedule needs its game range and either a re-warmed '
                             'schedule or a linear tail')
        if v2_config.lr_start != parent.v2_config.lr_start:
            raise ValueError('specialize fork: carrying the LR schedule needs the original LR-start declaration')
        if replace(parent.train_config, device=train_config.device) != train_config:
            raise ValueError('specialize fork: carrying the LR schedule needs the original training configuration')
        campaign = _fork_schedule(parent, parent_checkpoint_sha256, start_game=start_game, end_game=end_game,
                                  rewarm=rewarm, linear_tail=linear_tail)
        v2_config = replace(v2_config, campaign=campaign)
    elif rewarm is not None or linear_tail is not None or start_game is not None or end_game is not None:
        raise ValueError('specialize fork: a reset LR schedule takes no parent game range, re-warm or linear tail')
    if optimizer == 'carry' and any(getattr(parent.train_config, name) != getattr(train_config, name)
                                    for name in ('weight_decay', 'beta1', 'beta2', 'epsilon')):
        raise ValueError('specialize fork: a carried optimizer needs the original AdamW hyperparameters')
    child = _create_runtime(model_config, loss_config, train_config, v2_config, enable_v5=True, device=device,
        process_group=process_group, self_moves=self_moves, set_posterior_law=set_posterior_law, v5_calc=v5_calc,
        set_source=set_source, mechanics_revision=mechanics_revision, v5_calc_sha256=v5_calc_sha256,
        **({} if set_source_mixture is None else dict(set_source_mixture=set_source_mixture)))
    weights = parent.model.state_dict()
    current = child.model.state_dict()
    if {name: tuple(value.shape) for name, value in weights.items()} != {
            name: tuple(value.shape) for name, value in current.items()}:
        raise ValueError('specialize fork: the target model has other parameters than the checkpoint')
    child.model.load_state_dict(weights, strict=True)
    if optimizer == 'carry':
        _load_optimizer_state(child.optimizer, _canonical_optimizer_state(parent.optimizer))
    if lr_schedule == 'carry':
        rate = parent.optimizer.param_groups[0]['lr']
        child.steps, child.rows = parent.steps, parent.rows
        child.cursor, child.order, child.window = dict(parent.cursor), parent.order, parent.window
        child.lr_start_origin = parent.lr_start_origin
    else:
        rate = train_config.learning_rate
    for group in child.optimizer.param_groups:
        group['lr'] = rate
    return child


_UNSTATED = object()   # export_actor: no law expectation stated (a declared checkpoint then refuses)


def export_actor(checkpoint, out, *, expected_self_moves=None, off_provenance=None, expected_set_source=None,
                 expected_mechanics_revision=None, expected_v5_calc_sha256=None, expected_set_posterior_law=_UNSTATED):
    """JAX actor archive from a V2 checkpoint, through ``gpu_engine.v5_model.export``. A declared checkpoint needs the
    admitted run's declarations as its expectations (``expected_*``); its own are only compared with them, the
    set-posterior law (the run's version, None = off) included. A set-source mixture checkpoint is refused by name."""
    from gpu_engine import v5_model as actor
    from .checkpoint_self_moves import checked_checkpoint
    from .set_source_mixture import refuse_actor_export
    checked = checked_checkpoint(checkpoint)
    refuse_actor_export(checked.metadata, context='v5 checkpoint export')
    digest = checked.sha256   # the export below reads these same bytes, or refuses
    del checked
    expect = {k: v for k, v in dict(expected_set_source=expected_set_source,
                                    expected_mechanics_revision=expected_mechanics_revision,
                                    expected_v5_calc_sha256=expected_v5_calc_sha256).items() if v is not None}
    if expected_set_posterior_law is not _UNSTATED:
        expect['expected_set_posterior_law'] = expected_set_posterior_law
    return actor.export(checkpoint, out, expected_checkpoint_sha256=digest, enable_v5=True,
        self_moves=expected_self_moves, off_provenance=off_provenance, **expect)
