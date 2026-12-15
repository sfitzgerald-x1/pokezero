"""Champion 9375 as the search pricers' leaf and root evaluator, through their forward= seam.

The depth-N and depth-2 pricers (device_depthn_pricer.DepthNPricer, device_depth2_pricer.Depth2Pricer), D3's FramePricer,
the exactness oracles (depth2_oracle.Oracle, depthn_oracle.DepthNOracle) and the tools' root forwards all evaluate through
one seam, forward(params, inputs). Its default is the V2 head (device_depth2_pricer.default_forward: v5_model.forward(
params, inputs, model, compute_dtype='bfloat16')). A ChampionEvaluator is a drop-in forward with the V2 forward's contract:

- inputs: the executor's V2 public29 encoder inputs, as the pricers hand them over: numeric_features [N,1,29,132] f32,
  categorical_ids [N,1,29,41] i32, token_type_ids [N,1,29] i32, attention_mask [N,1,29] bool, history_mask [N,1] bool.
  The executor stays in V2 layout (its root-input check, pre code 10, compares V2 keys); the champion's own layout is
  taken inside the evaluator (`view`).
- params: ONE actor's parameter tree (champion.load's dict). The pricers stack a multi-actor bank and vmap or index it
  (grouped_forward, actor_params); a champion bank is (champion,) with learner and opponent actors 0/0, as the ladder.
- returns v5_model.Output(policy_logits [N,9] f32, value [N] f32, value_logits None, valid [N] bool): the 9 policy
  logits over the same v4 request-order lanes (action tokens 13..21) and the champion's tanh value. A row that is not
  valid has NaN logits and value, as the V2 head's invalid rows; the pricers' usable rule (valid, finite, |v| <= 1)
  then refuses it with D's codes. The champion's opponent_action_head is not evaluated by the pricers (unused).
- valid (VALID_RULE): v5_model.forward's input-validity rule applied to what the champion reads. V2: every numeric
  finite, every category in [0, vocabulary), the token roles exactly TOKEN_ROLES, history_mask[:, 0] (the one frame is
  real) and the six belief tokens attended. Champion: the same over its 23 tokens (finite numerics, categories in
  [0, config.vocabulary), roles exactly TOKEN_ROLES[:23], history_mask[:, 0]) and at least one of its 23 tokens
  attended (its attention softmax needs one; V2's always-attended belief tokens guarantee it there). The champion's own
  forward clamps out-of-range categories and roles (champion.forward); this rule refuses them instead, as V2 does.
- value convention: tanh(linear(mean pool)) in (-1, 1) from the OBSERVER's side, the player whose view is encoded: the
  champion is a PPO critic whose target is +1 iff that player won, -1 if it lost, 0 on a draw
  (pokezero.dataset._terminal_value_for_player). The pricers observe the LEARNER's view at every valued node and leaf and
  read the value as the learner's, beside terminals that are +1 / -1 / 0 from the learner's (owner's) side; the V2 head
  is observer-relative in the same way, and Codex's ladder mixes champion values with owner-side terminals identically
  (phase_d_search: value = terminal from the owner, else the champion's value of the owner's view). So the value passes
  through UNCHANGED: no sign flip, no perspective swap, no rescale. tests/test_gpu_engine_champion_evaluator.py pins
  the adapter's value, sign included, to champion.forward on the independently sliced inputs.

The slice: the champion observes pokezero.observation.v4, 23 tokens with no history axis; V2's 29 tokens are that v4
observation with six belief tokens APPENDED (v5_contract.append_belief_tokens keeps v4's rows, roles and order, then
adds tokens 23..28), and the device encoder's own champion layout is the [:, :23] prefix of the same tensors
(engine_device_observation.champion_inputs). `view` takes [..., :23(, F)] of every token tensor (the 29-token axis is
required, so a champion-layout executor fails closed) and keeps history_mask; the forward reads view[k][:, 0].

Digests: the exactness gate hashes each leaf's evaluator inputs (depth2_digest). Through `digest_view(forward)` the
pricers and oracles hash `view(inputs)` for a champion run (the five V2 key names, champion slice), so a digest certifies
exactly what the champion read; the V2 default hashes the inputs unchanged (byte-identical digests).

Identity: ('v2',) for the default, ('champion', archive sha256, precision) for a champion. `program_suffix(forward)` is
what every compiled-program key gains: nothing for V2 (keys byte-identical to before), (('evaluator',) + identity,)
otherwise, so two evaluators in one process (or one shared program table) never share a compiled program.

Loading: champion.load checks schema, keys, shapes, fp32 and the parameter count but takes no expected sha; `load`
adds the caller checks of phase_d_search.Search (lines 89-93): the archive bytes' sha256 and the export's recorded
checkpoint sha256 against the caller's, and 23 tokens. `check_binding` adds the rest of that binding for a bank run:
the real 9375 checkpoint (ActorContract.champion()) and the bank's encoder catalog compiled for it (its checkpoint
sha256, category vocabulary sha256 and size, and feature masks: the JAX encoder contract of live_protocol_actor).

Precision is explicit: bf16 (the ladder's default; bf16 dot operands, fp32 accumulation and everything else) or f32
(HIGHEST). The bf16 value has not been gated against f32 on real device leaves (gap 2).

Module import is numpy-only (no JAX before a bank's memory policy): JAX and champion load lazily.
"""
from dataclasses import asdict, dataclass, field
import re

import numpy as np

V2 = ('v2',)
TOKENS = 23                      # the champion's v4 prefix of the V2 encoding
V2_TOKENS = 29
INPUT_KEYS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'history_mask')   # = depth2_digest.INPUT_KEYS
PRECISIONS = {'bf16': 'bfloat16', 'f32': 'float32'}
VALID_RULE = ('v5_model.forward\'s input-validity rule over what the champion reads: every numeric of its 23 tokens finite, every category '
    'in [0, vocabulary), token roles exactly TOKEN_ROLES[:23], history_mask[:, 0], and at least one of its 23 tokens attended; an invalid '
    'row has NaN logits and value (as V2)')
VALUE_RULE = ('tanh(linear(mean pool)) in (-1, 1) from the observer\'s side (the learner\'s view at every valued node and leaf), passed '
    'through unchanged beside +1/-1/0 terminals from the learner\'s side, as the V2 head')
SLICE_RULE = ('the first 23 tokens of each V2 token tensor (v4 prefix: v5_contract.append_belief_tokens, engine_device_observation.'
    'champion_inputs) plus history_mask; the executor stays in V2 layout')


# Seam helpers: any forward= argument ------------------------------------------------------------------------------------------------
def identity(forward):
    """The evaluator identity of a pricer's forward= argument: ('v2',) for the default (None); an evaluator's own `identity`
    (a ChampionEvaluator's ('champion', archive sha256, precision)); for any other callable ('forward', that callable), keyed
    by the object itself, so a custom forward never shares a program with another forward."""
    if forward is None:return V2
    own = getattr(forward, 'identity', None)
    return tuple(own) if own is not None else ('forward', forward)


def program_suffix(forward):
    """What every compiled-program key of a pricer built with this forward= gains: () for V2, so the default's keys are
    byte-identical to the pre-evaluator keys; otherwise (('evaluator',) + identity,)."""
    key = identity(forward)
    # Same declared evaluator in responses, different in-memory and AOT pricer programs.
    if isinstance(forward, V2ArchiveEvaluator) and forward.search_calc13:
        key += ('search-calc13-1of16',)
    return () if key == V2 else (('evaluator',) + key,)


def digest_view(forward):
    """The function a digest hashes encoder inputs through for this forward= argument: the evaluator's `view` (what it reads),
    or None (the inputs unchanged: the V2 default and plain callables)."""
    return None if forward is None else getattr(forward, 'view', None)


def describe(forward):
    """dict(kind, identity) of a forward= argument, for logs and reports."""
    key = identity(forward)
    return dict(kind=key[0] if key[0] != 'forward' else 'custom', identity=[x if isinstance(x, str) else repr(x) for x in key])


# The champion evaluator -------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ChampionEvaluator:
    """forward(params, inputs) for champion 9375 under the V2 forward's contract (module docstring). `params`, `config` and
    `meta` are champion.load's; the pricers pass the params back through price() as the bank (champion,)."""
    params: object = field(repr=False)
    config: object
    meta: dict = field(repr=False)
    precision: str = 'bfloat16'

    kind = 'champion'

    def __post_init__(self):
        from .mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
        refuse_regression_fixture_world(self.params, self.config, self.meta, context='champion_evaluator.ChampionEvaluator')
        require_metadata_engine_mechanics(self.meta, context='champion_evaluator.ChampionEvaluator')
        from pokezero.checkpoint_self_moves import archive_self_moves
        archive_self_moves(self.meta)
        if self.precision not in PRECISIONS.values():raise ValueError(f'champion precision in {tuple(PRECISIONS.values())} required')
        if self.config.tokens != TOKENS:raise ValueError(f'the champion reads the {TOKENS}-token v4 prefix (config.tokens {self.config.tokens})')
        for name in ('weights_archive_sha256', 'checkpoint_sha256'):
            if not _hex64(self.meta.get(name)):raise ValueError(f'champion metadata {name} must be a 64-hex sha256')

    @property
    def archive_sha256(self):return self.meta['weights_archive_sha256']

    @property
    def checkpoint_sha256(self):return self.meta['checkpoint_sha256']

    @property
    def identity(self):return ('champion', self.archive_sha256, self.precision)

    @property
    def input_keys(self):
        """The digest's key set: the five V2 key names (token tensors sliced to the champion's 23)."""
        return INPUT_KEYS

    def view(self, inputs):
        """What the champion reads of V2 encoder inputs with any leading axes: each token tensor's first 23 tokens and the history
        mask, under the V2 key names ([..., 23, F] / [..., 23] / history unchanged). The 29-token axis is required."""
        if set(inputs) != set(INPUT_KEYS):raise ValueError(f'the five V2 encoder inputs {INPUT_KEYS} required, got {sorted(inputs)}')
        for key, axis in (('numeric_features', -2), ('categorical_ids', -2), ('token_type_ids', -1), ('attention_mask', -1)):
            if inputs[key].shape[axis] != V2_TOKENS:raise ValueError(f'{key}: the V2 {V2_TOKENS}-token layout required (got {inputs[key].shape})')
        t = TOKENS
        return dict(numeric_features=inputs['numeric_features'][..., :t, :], categorical_ids=inputs['categorical_ids'][..., :t, :],
            token_type_ids=inputs['token_type_ids'][..., :t], attention_mask=inputs['attention_mask'][..., :t], history_mask=inputs['history_mask'])

    def valid(self, view):
        """VALID_RULE on a view [N,1,23,...] -> bool [N]."""
        import jax.numpy as j
        from pokezero.v5_model import TOKEN_ROLES
        c = self.config;numeric, cats, types, attention, history = (view[k] for k in INPUT_KEYS)
        roles = j.asarray(TOKEN_ROLES[:TOKENS], types.dtype)
        return (j.all(j.isfinite(numeric), axis=(1, 2, 3)) & j.all((cats >= 0) & (cats < c.vocabulary), axis=(1, 2, 3))
            & j.all(types == roles, axis=(1, 2)) & history[:, 0] & j.any(attention, axis=(1, 2)))

    def core(self, params, numeric, categorical, token_types, attention):
        """champion.forward on champion-layout rows [N,23,...] at this evaluator's precision (the reference the adapter wraps)."""
        from . import champion
        return champion.forward(params, numeric, categorical, token_types, attention, self.config, compute_dtype=self.precision)

    def __call__(self, params, inputs):
        import jax.numpy as j
        from . import v5_model
        v = self.view(inputs);c = self.config;b = v['numeric_features'].shape[0]
        expected = dict(numeric_features=(b, 1, TOKENS, c.numeric), categorical_ids=(b, 1, TOKENS, c.categorical), token_type_ids=(b, 1, TOKENS),
            attention_mask=(b, 1, TOKENS), history_mask=(b, 1))
        if any(tuple(v[k].shape) != s for k, s in expected.items()):
            raise ValueError(f'champion inputs [N,1,29,...] with {c.numeric} numeric and {c.categorical} categorical features required, got '
                + str({k: tuple(x.shape) for k, x in v.items()}))
        valid = self.valid(v)
        out = self.core(params, v['numeric_features'][:, 0], v['categorical_ids'][:, 0], v['token_type_ids'][:, 0], v['attention_mask'][:, 0])
        return v5_model.Output(j.where(valid[:, None], out.policy_logits.astype(j.float32), j.nan), j.where(valid, out.value.astype(j.float32), j.nan),
            None, valid)

    def reference(self, params, inputs):
        """champion.forward on the champion layout sliced INDEPENDENTLY of `view`, on the host ([:, 0, :23] of numpy copies, as
        engine_device_observation.champion_inputs slices [:, :23]), op by op: the other side of `check`."""
        import jax.numpy as j
        host = {k: np.asarray(x) for k, x in inputs.items()}
        return self.core(params, *[j.asarray(host[k][:, 0, :TOKENS]) for k in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask')])

    def check(self, params, inputs):
        """The champion's arm check on one root (gate.bind_roots, the first request): the adapter on the V2 root inputs must be valid
        and give EXACTLY the policy logits and value of champion.forward on the independently sliced champion layout (sign
        included). Both sides run op by op (not jitted): the same champion ops on the same values give the same bits on any
        backend, whereas two separately jitted programs may fuse differently and differ in the last bit (in bf16, a flipped
        operand rounding then moves a value by far more). It certifies the slice and the wiring; the pricers' own programs are
        checked against the oracle by the gates. Raises ValueError otherwise."""
        import jax
        import jax.numpy as j
        output = jax.device_get(self(params, {k: j.asarray(np.asarray(v)) for k, v in inputs.items()}))
        if not (bool(np.asarray(output.valid).reshape(-1)[0]) and np.isfinite(np.asarray(output.value)).all()
                and np.isfinite(np.asarray(output.policy_logits)).all()):
            raise ValueError('champion check: the adapter\'s output on the first root is invalid or non-finite (check the root inputs)')
        direct = jax.device_get(self.reference(params, inputs))
        for name in ('policy_logits', 'value'):
            a, b = np.asarray(getattr(output, name), np.float32), np.asarray(getattr(direct, name), np.float32).reshape(np.shape(getattr(output, name)))
            if not np.array_equal(a, b):
                raise ValueError(f'champion check: the adapter\'s {name} differs from champion.forward on the sliced inputs (max |diff| '
                    f'{float(np.max(np.abs(a - b)))})')
        return True

    def header(self):
        """The report's evaluator fields for this champion."""
        return dict(kind=self.kind, identity=list(self.identity), archive_sha256=self.archive_sha256, checkpoint_sha256=self.checkpoint_sha256,
            precision=self.precision, parameter_count=self.meta.get('parameter_count'), config=asdict(self.config), schema=self.meta.get('schema'),
            tokens=TOKENS, slice=SLICE_RULE, valid=VALID_RULE, value=VALUE_RULE, digest='depth2_digest over view(inputs) (the champion slice)')


def _hex64(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def load(path, *, expected_archive_sha256, expected_checkpoint_sha256, precision='bfloat16'):
    """champion.load(path) plus the caller checks phase_d_search.Search applies (lines 89-93) that champion.load leaves to its
    caller: the sha256 of the archive bytes actually deserialized (champion.snapshot) and the export's recorded checkpoint
    sha256 must equal the expected ones, and the config must read 23 tokens. Returns a ChampionEvaluator; ValueError otherwise."""
    from .mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
    refuse_regression_fixture_world(path, context='champion_evaluator.load')
    for name, value in (('archive', expected_archive_sha256), ('checkpoint', expected_checkpoint_sha256)):
        if not _hex64(value):raise ValueError(f'explicit 64-hex champion {name} sha256 required')
    if precision not in PRECISIONS.values():raise ValueError(f'champion precision in {tuple(PRECISIONS.values())} required')
    from . import champion
    params, config, meta = champion.load(path)
    if meta['weights_archive_sha256'] != expected_archive_sha256:
        raise ValueError(f'champion archive sha256 {meta["weights_archive_sha256"]} differs from the expected {expected_archive_sha256}')
    if meta.get('checkpoint_sha256') != expected_checkpoint_sha256:
        raise ValueError(f'champion archive\'s checkpoint sha256 {meta.get("checkpoint_sha256")} differs from the expected {expected_checkpoint_sha256}')
    if config.tokens != TOKENS:raise ValueError(f'champion archive config reads {config.tokens} tokens, not the {TOKENS}-token v4 prefix')
    require_metadata_engine_mechanics(meta, context='champion_evaluator.load')
    return ChampionEvaluator(params, config, meta, precision)


# A committed V2 (v5) actor archive as the evaluator ------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class V2ArchiveEvaluator:
    """forward(params, inputs) = v5_model.forward of ONE committed V2 actor archive (the pricers' V2 head) under an explicit identity
    ('v2-archive', archive sha256, precision), so responses, program keys and logs name the archive and two archives never share a
    compiled program. The pricers hand it the executor's V2 public29 inputs unchanged (no view: the archive was trained on that
    layout); the bank is (params,). A calculator-on archive carries its layer and its own tables in `params`, and the forward
    computes calculator features from the very inputs each root, peer and leaf evaluates. The optional search_calc13 mode
    uses the same archive and rows, and has its own program identity. Loaded by load_v2 (archive, checkpoint, category and label
    vocabulary bindings); served only after check_v2_binding and check_v2_declarations."""
    params: object = field(repr=False)
    config: object
    meta: dict = field(repr=False)
    precision: str = 'bfloat16'
    search_calc13: bool = False

    kind = 'v2-archive'
    view = None

    def __post_init__(self):
        from .mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics
        refuse_regression_fixture_world(self.params, self.config, self.meta, context='champion_evaluator.V2ArchiveEvaluator')
        require_metadata_engine_mechanics(self.meta, context='champion_evaluator.V2ArchiveEvaluator')
        from pokezero.checkpoint_self_moves import archive_self_moves
        archive_self_moves(self.meta)
        if self.precision not in PRECISIONS.values():raise ValueError(f'V2 evaluator precision in {tuple(PRECISIONS.values())} required')
        if type(self.search_calc13) is not bool:
            raise ValueError('search_calc13 must be a bool')
        if self.search_calc13 and self.meta.get('v5_calc') is None:
            raise ValueError('--v2-search-calc13 requires a v5 calculator archive')
        for name in ('weights_archive_sha256', 'checkpoint_sha256'):
            if not _hex64(self.meta.get(name)):raise ValueError(f'V2 archive metadata {name} must be a 64-hex sha256')

    @property
    def archive_sha256(self):return self.meta['weights_archive_sha256']

    @property
    def checkpoint_sha256(self):return self.meta['checkpoint_sha256']

    @property
    def identity(self):return ('v2-archive', self.archive_sha256, self.precision)

    def __call__(self, params, inputs):
        from . import v5_model
        if self.search_calc13:
            from . import v2_search_calc13
            features = v2_search_calc13.features(params, inputs, self.config)
            return v5_model.forward(params, inputs, self.config, compute_dtype=self.precision, calc_features=features)
        return v5_model.forward(params, inputs, self.config, compute_dtype=self.precision)

    def declarations(self):
        """What the archive declares, for the run header: self_moves, the law (version and hash) and the calculator (None when off)."""
        from pokezero import v5_calc_model as v5_layer
        from pokezero.checkpoint_self_moves import archive_self_moves
        from pokezero.posterior_law_flag import read_declaration
        law, law_sha256 = read_declaration(self.meta, context='V2 archive')
        return dict(self_moves=archive_self_moves(self.meta), set_posterior_law=law, set_posterior_law_sha256=law_sha256,
            v5_calc=self.meta.get(v5_layer.METADATA_KEY), damage_calc=self.meta.get('damage_calc'))


def load_v2(path, *, expected_archive_sha256, expected_checkpoint_sha256, expected_category_vocabulary_sha256,
            expected_label_vocabulary_sha256, precision='bfloat16', search_calc13=False, expected_set_source=None,
            expected_set_posterior_law=None, expected_v5_calc_sha256=None):
    """v5_model.load of a committed V2 actor archive (every binding explicit) as a V2ArchiveEvaluator. v5_model.load also checks
    the archive's own declarations for internal consistency (the law key with its hash, the calculator's layer against its
    tables); what the server serves is check_v2_declarations'."""
    from .mechanics_guard import load_engine_v5_model, refuse_regression_fixture_world
    from .mechanics_pin import ENGINE_MECHANICS_REVISION
    refuse_regression_fixture_world(path, context='champion_evaluator.load_v2')
    if precision not in PRECISIONS.values():raise ValueError(f'V2 evaluator precision in {tuple(PRECISIONS.values())} required')
    params, config, meta = load_engine_v5_model(path, expected_archive_sha256=expected_archive_sha256,
        expected_checkpoint_sha256=expected_checkpoint_sha256, expected_category_vocabulary_sha256=expected_category_vocabulary_sha256,
        expected_label_vocabulary_sha256=expected_label_vocabulary_sha256, enable_v5=True,
        expected_set_source=expected_set_source, expected_mechanics_revision=ENGINE_MECHANICS_REVISION,
        expected_set_posterior_law=expected_set_posterior_law, expected_v5_calc_sha256=expected_v5_calc_sha256,
        context='champion_evaluator.load_v2')
    return V2ArchiveEvaluator(params, config, meta, precision, search_calc13=search_calc13)


def check_v2_binding(evaluator, catalog, *, contract=None):
    """A V2 archive evaluator against the search's encoder catalog: the routing contract's category vocabulary (sha256 and the
    archive's size) and feature masks, and the archive's own self_moves declaration equal to the catalog's. ValueError otherwise."""
    from .mechanics_guard import (refuse_regression_fixture_world, require_contract_engine_mechanics,
        require_metadata_engine_mechanics)
    refuse_regression_fixture_world(evaluator, catalog, contract, context='champion_evaluator.check_v2_binding')
    mechanics = require_metadata_engine_mechanics(evaluator.meta, context='champion_evaluator.check_v2_binding')
    from pokezero.live_protocol_actor import ActorContract, _mask_values, _vocab_sha
    from pokezero.checkpoint_self_moves import archive_self_moves
    from pokezero import set_source as declared_source
    if contract is None:
        set_source = declared_source.read_declaration(evaluator.meta, context='V2 archive')[0]
        contract = ActorContract.for_set_source(set_source, mechanics)
    require_contract_engine_mechanics(contract, context='champion_evaluator.check_v2_binding')
    if _vocab_sha(catalog.vocabulary) != contract.category_vocab_sha256 or catalog.vocabulary.size != evaluator.config.category_vocab_size:
        raise ValueError('the search encoder catalog\'s category vocabulary is not the V2 archive\'s (sha256 or size)')
    if _mask_values(catalog.masks) != contract.feature_masks:
        raise ValueError('the search encoder catalog\'s feature masks are not the routing contract\'s')
    declared = archive_self_moves(evaluator.meta);catalog_declared = getattr(catalog.masks, 'self_moves', False)
    if type(catalog_declared) is not bool or catalog_declared != declared:
        raise ValueError('the search encoder catalog\'s self_moves differs from the V2 archive\'s declaration')
    return True


def read_k1(path, expected_sha256):
    """The K1 class-table payload a server serves: the file's bytes held to `expected_sha256` (the training run's
    --v5-calc-k1-sha256 binding: the file, not the payload's own sha256 field), parsed from those same bytes."""
    import hashlib
    import json
    from pathlib import Path
    if not _hex64(expected_sha256):raise ValueError('an explicit 64-hex K1 payload sha256 required')
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha256:raise ValueError('the K1 class tables differ from --v5-calc-k1-sha256')
    payload = json.loads(blob)
    if type(payload) is not dict:raise ValueError('a K1 class-table payload object required')
    return payload


def catalog_law_declaration(catalog):
    """(version, law hash) a search encoder catalog encodes with: the live factory's own rule
    (gpu_engine.v5_live_protocol.catalog_law_declaration, workstream P / Codex #3), so the server and the live actor check one way."""
    from .v5_live_protocol import catalog_law_declaration as live_rule
    return live_rule(catalog)


def check_v2_declarations(evaluator, catalog, *, set_posterior_law=None, k1=None):
    """The archive's declarations against what this server serves; ValueError naming the first mismatch. Exact comparisons
    through the declaration helpers, no tolerance:
    - law: the search encoder catalog must encode the served law (catalog.masks.set_posterior_law: a server whose constructor
      encodes another law refuses), and posterior_law_flag.read_declaration(archive) must equal the catalog's own declaration
      (catalog_law_declaration: the version AND its hash over the frozen K1 prior and the catalog's belief source; absent on both
      sides is equal), as the live factory checks (workstream P, Codex #3);
    - calculator: a v1 damage-calc archive is refused; a v5 calculator archive needs the server's K1 payload (`k1`, read_k1's),
      and an archive without the layer refuses one. On, v5_calc_model.check_declaration (this source's layer version, blocks and
      calculator contract: v5_calc.VERSION and its normalisation) and the archive's declared K1 entry must equal
      v5_calc_model.k1_declaration(k1, set_posterior_law) (the payload's sha256, prior, source hash and class sizes, the law, its
      hash and held column). The archive's tables are already held to its declaration's tables_sha256 by v5_model.load."""
    from pokezero import set_source as declared_source, v5_calc_model as v5_layer
    from pokezero.posterior_law_flag import check as check_law, read_declaration, require_equal_declaration, run_declaration
    meta = evaluator.meta;check_law(set_posterior_law, context='served set_posterior_law')
    declared_set_source = declared_source.read_declaration(meta, context='V2 archive')[0]
    archive_law = read_declaration(meta, context='V2 archive')
    if archive_law[0] != set_posterior_law:
        require_equal_declaration(archive_law, run_declaration(set_posterior_law, declared_set_source),
            context='the V2 archive against the server\'s --set-posterior-law (version, law hash)')
    catalog_law = getattr(catalog.masks, 'set_posterior_law', None)
    if catalog_law != set_posterior_law:
        raise ValueError(f'the search encoder catalog encodes set_posterior_law {catalog_law!r}, not the served {set_posterior_law!r}: the '
            'constructor does not encode the law this archive was trained on')
    require_equal_declaration(archive_law, catalog_law_declaration(catalog),
        context='the V2 archive against the search encoder catalog (version, law hash)')
    if 'damage_calc' in meta:raise ValueError('a v1 damage-calc archive is not served by the search server')
    declared = meta.get(v5_layer.METADATA_KEY)
    if declared is None:
        if k1 is not None:raise ValueError('--v5-calc-k1 given, but the V2 archive declares no v5 calculator layer')
        return True
    if k1 is None:raise ValueError('the V2 archive declares the v5 calculator layer: --v5-calc-k1 and --v5-calc-k1-sha256 required')
    try:v5_layer.check_declaration(declared)
    except ValueError as error:raise ValueError(f'the V2 archive\'s calculator declaration: {error}')from None
    expected = v5_layer.k1_declaration(k1, set_posterior_law=set_posterior_law, set_source=declared_set_source)
    got = (declared.get('calc') or {}).get('k1')
    if got != expected:
        differs = sorted(k for k in set(expected) | set(got or {}) if (got or {}).get(k) != expected.get(k))
        raise ValueError(f'the V2 archive\'s calculator K1 declaration differs from the served K1 payload and law in {differs}')
    return True


def check_checkpoint(evaluator):
    """The archive's recorded checkpoint is the real champion 9375's (ActorContract.champion().checkpoint_sha256); ValueError otherwise."""
    from pokezero.live_protocol_actor import ActorContract
    expected = ActorContract.champion().checkpoint_sha256
    if evaluator.checkpoint_sha256 != expected:
        raise ValueError(f'the real original 9375 champion checkpoint {expected} required, got {evaluator.checkpoint_sha256}')
    return True


def check_binding(evaluator, catalog, *, contract=None):
    """The rest of phase_d_search.Search's binding on a bank run: the archive's checkpoint is the real champion 9375
    (ActorContract.champion()), and the bank's encoder catalog was compiled for it: its checkpoint sha256, its category
    vocabulary (the contract's sha256 and the archive's size) and its feature masks are the champion contract's, the JAX
    encoder contract live_protocol_actor checks for B2. ValueError otherwise."""
    from .mechanics_guard import (refuse_regression_fixture_world, require_contract_engine_mechanics,
        require_metadata_engine_mechanics)
    refuse_regression_fixture_world(evaluator, catalog, contract, context='champion_evaluator.check_binding')
    mechanics = require_metadata_engine_mechanics(evaluator.meta, context='champion_evaluator.check_binding')
    from pokezero.live_protocol_actor import ActorContract, _mask_values, _vocab_sha
    from pokezero import set_source as declared_source
    if contract is None:
        set_source = declared_source.read_declaration(evaluator.meta, context='champion evaluator')[0]
        contract = ActorContract.for_set_source(set_source, mechanics)
    require_contract_engine_mechanics(contract, context='champion_evaluator.check_binding')
    check_checkpoint(evaluator)
    if catalog.checkpoint_sha256 != evaluator.checkpoint_sha256:
        raise ValueError(f'the bank encoder catalog was compiled for checkpoint {catalog.checkpoint_sha256}, not the champion\'s')
    if _vocab_sha(catalog.vocabulary) != contract.category_vocab_sha256 or catalog.vocabulary.size != evaluator.config.vocabulary:
        raise ValueError('the bank encoder catalog\'s category vocabulary is not the champion\'s (sha256 or size)')
    if _mask_values(catalog.masks) != contract.feature_masks:
        raise ValueError('the bank encoder catalog\'s feature masks are not the champion contract\'s')
    # V2 self_moves: the archive declares it (meta['self_moves'], written only when on; absent = False) and the catalog
    # that encodes for it must agree, both ways.
    from pokezero.checkpoint_self_moves import archive_self_moves
    declared=archive_self_moves(evaluator.meta);catalog_declared=getattr(catalog.masks,'self_moves',False)
    if type(catalog_declared) is not bool:raise ValueError('explicit bool catalog self_moves required')
    if catalog_declared != declared:
        raise ValueError('the bank encoder catalog\'s self_moves differs from the archive\'s declaration')
    return True


# Command line (numpy only: parse before a bank's memory policy) ---------------------------------------------------------------------
FLAGS = ('champion_archive', 'champion_archive_sha256', 'champion_checkpoint_sha256')


V2_FLAGS = ('v2_archive', 'v2_archive_sha256', 'v2_checkpoint_sha256', 'v2_label_vocabulary_sha256')


def add_v2_arguments(parser):
    """A committed V2 actor archive as the evaluator, and what the server serves for its declarations (check_v2_declarations)."""
    parser.add_argument('--v2-archive', help='price with a committed V2 actor archive (v5_model) as leaf and root evaluator, instead of '
        'the champion (exclusive with --champion-archive)')
    parser.add_argument('--v2-archive-sha256', help='sha256 of --v2-archive\'s bytes (required with it)')
    parser.add_argument('--v2-checkpoint-sha256', help='the archive\'s training checkpoint sha256 (required with --v2-archive)')
    parser.add_argument('--v2-label-vocabulary-sha256', help='the archive\'s label vocabulary sha256 (required with --v2-archive)')
    parser.add_argument('--v2-search-calc13', action='store_true',
                        help='experimental GPU search calculator with A3 rank selection and a 1/16 setup budget')
    parser.add_argument('--v2-precision', choices=tuple(PRECISIONS), help='V2 forward precision (default bf16, the pricers\' V2 head)')
    parser.add_argument('--set-posterior-law', type=int, choices=(2, 3), help='the set-posterior law this server serves (default off): '
        'the V2 archive\'s declaration (version and law hash) and the search encoder catalog must both name it')
    parser.add_argument('--v5-calc-k1', help='the K1 class-table payload (JSON) of a v5 calculator archive: its declared K1 entry must '
        'equal this payload\'s under the served law (with --v5-calc-k1-sha256)')
    parser.add_argument('--v5-calc-k1-sha256', help='sha256 of --v5-calc-k1\'s bytes (the training run\'s --v5-calc-k1-sha256)')
    parser.add_argument('--self-moves', action='store_true', help='the served archive declares self_moves: the constructor\'s B2 catalog '
        'encodes the owner\'s own moves and PP (the archive\'s declaration and the catalog must both say so)')


def check_v2_arguments(parser, args):
    """All four V2 archive flags or none; --v2-precision, --set-posterior-law and the K1 flags only with them; exclusive with
    --champion-archive. Sets args.v2_precision (default bf16)."""
    given = [getattr(args, name, None) for name in V2_FLAGS]
    if any(given) and not all(given):
        parser.error('--v2-archive, --v2-archive-sha256, --v2-checkpoint-sha256 and --v2-label-vocabulary-sha256 go together')
    k1 = [getattr(args, name, None) for name in ('v5_calc_k1', 'v5_calc_k1_sha256')]
    if any(k1) and not all(k1):parser.error('--v5-calc-k1 and --v5-calc-k1-sha256 go together')
    if not any(given):
        if getattr(args, 'v2_search_calc13', False):parser.error('--v2-search-calc13 needs --v2-archive')
        for flag in ('v2_precision', 'set_posterior_law', 'v5_calc_k1'):
            if getattr(args, flag, None) is not None:parser.error(f'--{flag.replace("_", "-")} needs --v2-archive')
        if getattr(args, 'self_moves', False):parser.error('--self-moves needs --v2-archive')
        return args
    if getattr(args, 'champion_archive', None):parser.error('--v2-archive and --champion-archive are mutually exclusive')
    for name in V2_FLAGS[1:] + (('v5_calc_k1_sha256',) if all(k1) else ()):
        if not _hex64(getattr(args, name)):parser.error(f'--{name.replace("_", "-")} must be a 64-hex sha256')
    if getattr(args, 'v2_precision', None) is None:args.v2_precision = 'bf16'
    return args


def load_v2_from_arguments(args, catalog):
    """The V2 archive evaluator the parsed flags name, checked against the search's catalog (check_v2_binding) and against what
    the server serves (check_v2_declarations: --set-posterior-law, --v5-calc-k1), or None without --v2-archive."""
    from .mechanics_guard import refuse_regression_fixture_world
    refuse_regression_fixture_world(args, catalog, context='champion_evaluator.load_v2_from_arguments')
    if not getattr(args, 'v2_archive', None):return None
    from pokezero.v5_phasec import category_binding
    from pokezero import set_source as declared_source
    expected_set_source = getattr(args, 'set_source', None)
    if expected_set_source is None and hasattr(getattr(catalog, 'source', None), 'source_hash'):
        expected_set_source = declared_source.name_of_source_hash(catalog.source.source_hash)
    k1 = read_k1(args.v5_calc_k1, args.v5_calc_k1_sha256) if getattr(args, 'v5_calc_k1', None) else None
    expected_law = getattr(args, 'set_posterior_law', None)
    expected_calc_sha = getattr(args, 'v5_calc_sha256', None)
    if expected_set_source is not None and k1 is not None and expected_calc_sha is None:
        raise ValueError(
            'champion_evaluator.load_v2_from_arguments: calculator-on live search for declared December '
            'archives is retired until an explicit full-commitment argument is added and covered')
    evaluator = load_v2(args.v2_archive, expected_archive_sha256=args.v2_archive_sha256, expected_checkpoint_sha256=args.v2_checkpoint_sha256,
        expected_category_vocabulary_sha256=category_binding(catalog.vocabulary),
        expected_label_vocabulary_sha256=args.v2_label_vocabulary_sha256, precision=PRECISIONS[args.v2_precision or 'bf16'],
        search_calc13=getattr(args, 'v2_search_calc13', False), expected_set_source=expected_set_source,
        expected_set_posterior_law=expected_law, expected_v5_calc_sha256=expected_calc_sha)
    check_v2_declarations(evaluator, catalog, set_posterior_law=expected_law, k1=k1)
    check_v2_self_moves(evaluator, catalog, bool(getattr(args, 'self_moves', False)))
    check_v2_binding(evaluator, catalog)
    return evaluator


def check_v2_self_moves(evaluator, catalog, served):
    """The archive's self_moves declaration, the server's --self-moves and the constructor catalog's masks must all agree; ValueError
    naming which differs. (An on archive was refused outright before the search constructor threaded self_moves.)"""
    from pokezero.checkpoint_self_moves import archive_self_moves
    declared = archive_self_moves(evaluator.meta);encoded = getattr(catalog.masks, 'self_moves', False)
    if declared != served:raise ValueError(f'the V2 archive declares self_moves={declared}; the server serves self_moves={served} (--self-moves)')
    if encoded is not served:
        raise ValueError(f'the search encoder catalog encodes self_moves={encoded!r}, not the served {served}: the constructor does not encode '
            'the observation this archive was trained on')
    return True


def add_arguments(parser):
    parser.add_argument('--champion-archive', help='price with champion 9375 (a gpu_engine.champion .npz export) as leaf and root evaluator, '
        'instead of the bank snapshot\'s V2 actor (exclusive with --head-archive)')
    parser.add_argument('--champion-archive-sha256', help='sha256 of --champion-archive\'s bytes (required with it)')
    parser.add_argument('--champion-checkpoint-sha256', help='the export\'s checkpoint sha256 (required with --champion-archive; must be 9375\'s)')
    parser.add_argument('--champion-precision', choices=tuple(PRECISIONS), help='champion forward precision (default bf16, as the ladder)')


def check_arguments(parser, args):
    """All three champion flags or none; --champion-precision only with them (default bf16); exclusive with --head-archive and
    its options. Sets args.champion_precision."""
    given = [getattr(args, name, None) for name in FLAGS]
    if any(given) and not all(given):parser.error('--champion-archive, --champion-archive-sha256 and --champion-checkpoint-sha256 go together')
    if not any(given):
        if getattr(args, 'champion_precision', None) is not None:parser.error('--champion-precision needs --champion-archive')
        return args
    head = [name for name in ('head_archive', 'head_archive_sha256', 'head_checkpoint_sha256', 'head_category_sha256', 'head_model_sha256')
        if getattr(args, name, None)]
    if head:parser.error('--champion-archive and --head-archive are mutually exclusive (given: ' + ', '.join('--' + h.replace('_', '-') for h in head) + ')')
    if getattr(args, 'raw_head_check', False):parser.error('--raw-head-check needs --head-archive (the champion has no V2 arm)')
    for name in FLAGS[1:]:
        if not _hex64(getattr(args, name)):parser.error(f'--{name.replace("_", "-")} must be a 64-hex sha256')
    if args.champion_precision is None:args.champion_precision = 'bf16'
    return args


def load_from_arguments(args):
    """The evaluator the parsed flags name (load's checks), or None without --champion-archive."""
    if not getattr(args, 'champion_archive', None):return None
    return load(args.champion_archive, expected_archive_sha256=args.champion_archive_sha256,
        expected_checkpoint_sha256=args.champion_checkpoint_sha256, precision=PRECISIONS[args.champion_precision or 'bf16'])


def log_fields(args):
    """The champion flags for a tool's EVALUATOR start line ({} without --champion-archive)."""
    if not getattr(args, 'champion_archive', None):return {}
    return dict(champion_archive=args.champion_archive, champion_archive_sha256=args.champion_archive_sha256,
        champion_checkpoint_sha256=args.champion_checkpoint_sha256, champion_precision=args.champion_precision)
