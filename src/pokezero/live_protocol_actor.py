"""Isolated owning-stream actor; no bridge, game launcher or qualification.

Only literal lines from ONE getPlayerStreams owner enter this journal. Python
and JAX backends consume the same immutable ordered boundary. Provider factories
are trusted source dependencies, not runtime/model attestations. Even a complete
actor game leaves player-wire, full-encoder and B3 qualification false.
"""
from __future__ import annotations

from dataclasses import dataclass, fields as _dataclass_fields, replace
import hashlib
import json
import threading
from types import MappingProxyType, MethodType
from typing import Any, Callable
import weakref

from .observation import ObservationPerspective, PokeZeroObservationV0
from .policy import PolicyDecision


SHAPES = dict(categorical_ids=(23, 41), numeric_features=(23, 132),
              token_type_ids=(23,), attention_mask=(23,), legal_action_mask=(9,))
MASK_NAMES = ('exact_state', 'feature_pack_last_move', 'investment_belief_narrowing',
              'item_belief_narrowing', 'stats_block', 'tier2_investment',
              'tier2_residuals', 'transition_token_budget')
UNQUALIFIED = MappingProxyType(dict(public_wire_qualified=False,
    captured_player_wire=False, full_encoder_admitted=False, B3_qualified=False))
# The April-trained champion actor contract's Showdown revision (distinct from
# gpu_engine.mechanics_pin.ENGINE_MECHANICS_REVISION).
CHAMPION_SHOWDOWN_REVISION: str = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'


# Lease only mutable policy HISTORY, never shared model weights/dex tables.
# Strong container references prevent id reuse; weak owners release the ledger
# when a wrapper dies, rather than retaining every completed game's history.
_HISTORY_LEASES = {}
_HISTORY_LOCK = threading.RLock()


def _release_history(owner):
    with _HISTORY_LOCK:
        for identity, (_, lease) in tuple(_HISTORY_LEASES.items()):
            if lease is owner:
                del _HISTORY_LEASES[identity]


def _mutable_history(root):
    import numpy as np

    pending, seen = [root], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if type(value) is dict or isinstance(value, MappingProxyType):
            if type(value) is dict:
                yield value
            pending.extend(value.values())
        elif type(value) in (list, set):
            yield value
            pending.extend(value)
        elif type(value) is tuple:
            pending.extend(value)
        elif isinstance(value, PokeZeroObservationV0):
            pending.extend(getattr(value, name) for name in value.__dataclass_fields__)
        elif isinstance(value, np.ndarray):
            yield value
            if value.base is not None:
                pending.append(value.base)
        elif isinstance(value, memoryview):
            yield value
            pending.append(value.obj)
        elif type(value) is bytearray:
            yield value


def _terminal(line):
    parts = line.split('|')
    kind = parts[1] if len(parts) > 1 else ''
    if kind == 'win':
        _require(len(parts) == 3 and bool(parts[2]) and parts[2] == parts[2].strip(),
                 'canonical owning win lifecycle required')
        return True
    if kind == 'tie':
        _require(line == '|tie', 'canonical owning tie lifecycle required')
        return True
    return False


def _same_callable(actual, expected):
    # Bound method lookup creates a new object. Compare its actual receiver and
    # function identities, never an arbitrary callable's overloaded equality.
    return actual is expected or (type(actual) is MethodType and type(expected) is MethodType
        and actual.__self__ is expected.__self__ and actual.__func__ is expected.__func__)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hex(value, size=64):
    return type(value) is str and len(value) == size and all(c in '0123456789abcdef' for c in value)


def _packet(line, owner):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, 'duplicate request key')
            result[key] = value
        return result
    raw = json.loads(line[len('|request|'):], object_pairs_hook=pairs,
                     parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite request')))
    _require(type(raw) is dict and type(raw.get('side')) is dict
             and raw['side'].get('id') == owner, 'owning request identity required')
    _require('wait' not in raw or type(raw['wait']) is bool, 'boolean wait required')
    _require('rqid' not in raw or (type(raw['rqid']) is int and 0 <= raw['rqid'] < 2**31),
             'canonical request ID required')
    _require('forceSwitch' not in raw or (type(raw['forceSwitch']) is list
             and len(raw['forceSwitch']) <= 1 and all(type(v) is bool for v in raw['forceSwitch'])),
             'singles boolean force-switch required')
    _canonical(raw)  # Refuse overflow-to-infinity too; retain the original line.
    return raw


def _actionable(packet):
    from .local_showdown import requested_players_from_requests
    return bool(requested_players_from_requests({packet['side']['id']: packet}))


# Only the mixture wire loader issues these bindings. Retain scalar identities,
# never a checkpoint, catalog or compiled function.
_MIXTURE_BINDINGS = {}


@dataclass(frozen=True)
class ActorContract:
    """Exact declared namespace; champion() is the production9375 contract.

    Explicit alternate contracts support authored source fixtures. They do not
    qualify a different model, source, runtime or live player stream.
    """
    checkpoint_sha256: str
    category_vocab_sha256: str
    belief_set_source_hash: str
    model_config_sha256: str
    feature_masks: tuple[tuple[str, Any], ...]
    showdown_revision: str
    categorical_vocab_size: int = 916
    token_type_vocab_size: int = 16
    # V2 self_moves: the served checkpoint's declaration (its model config / archive metadata). Recorded in the contract
    # identity only when on (namespace omits it when False), so every existing contract hash is unchanged.
    self_moves: bool = False
    # Workstream P's set-posterior law (pokezero.posterior_law_flag): 2 or 3 when the served checkpoint declares it, None
    # = off. Recorded in the identity and the encoder masks only when declared, so every existing hash is unchanged.
    set_posterior_law: int | None = None
    # A declared set source (pokezero.set_source): the pin the served checkpoint's tables and vocabularies were built
    # from, None = the default. In the identity only when declared, so every existing contract hash is unchanged; a
    # declared contract's source, vocabulary and size are its lineage's (for_set_source).
    set_source: str | None = None
    # A declared mechanics revision (pokezero.mechanics_revision): the Showdown commit the served checkpoint's engine
    # mechanics follow when it is not the champion's, None = the champion's. In the identity only when declared; a
    # declared contract's showdown_revision is exactly this revision (for_set_source).
    mechanics_revision: str | None = None
    # Player-view switch legality convention: 'execution' (April champion default; omitted from identity and encoder_masks
    # so every April contract hash is byte-unchanged) or 'request' (declared December contracts: hidden traps stay legal
    # in the shown mask until a switch attempt is refused).
    switch_legality: str = 'execution'
    mixture_training: str | None = None

    def __post_init__(self):
        ActorContract.require_set_source_fields(self)

    def require_set_source_fields(self):
        """The WHOLE contract validated, at construction and again at every reader (a frozen dataclass can still be
        changed in place, so a contract changed after construction is refused where it is used). Types are matched by
        identity (``type(x) is T``), never by equality of types or isinstance. A declared contract's source, vocabulary,
        size and Showdown revision are compared with values built independently from the registries by name; an
        undeclared contract may not carry a registered lineage's source or vocabulary, nor a declarable mechanics
        revision (the absent-declaration direction). The receiver must be exactly an ActorContract: every method calls
        this one by name (rule 9b), so neither a subclass nor a foreign receiver called unbound can answer in its place.
        Genuinely authored undeclared contracts (unit catalogs with their own version labels) are unchanged."""
        _require(type(self) is ActorContract, 'actor contract: exactly an ActorContract is required')
        get = lambda name: object.__getattribute__(self, name)
        _require(all(_hex(get(name)) for name in ('checkpoint_sha256', 'category_vocab_sha256', 'model_config_sha256')),
                 'exact SHA256 bindings required')
        # The production factory pins f5a5265143d423af. Source unit catalogs
        # also use explicit version labels; equality is exact, never normalized.
        source = get('belief_set_source_hash')
        _require(type(source) is str and 0 < len(source) <= 128 and source.isascii()
                 and all(c.isalnum() or c in '-_:' for c in source) and _hex(get('showdown_revision'), 40),
                 'source and Showdown bindings required')
        _require(type(get('categorical_vocab_size')) is int and get('categorical_vocab_size') > 0
                 and type(get('token_type_vocab_size')) is int and get('token_type_vocab_size') > 0,
                 'positive exact vocabulary sizes required')
        masks = get('feature_masks')
        _require(type(masks) is tuple and all(type(item) is tuple and len(item) == 2 and type(item[0]) is str
                                              for item in masks), 'ordered complete immutable mask contract required')
        keys = tuple(key for key, _ in masks)
        _require(keys == MASK_NAMES or keys == MASK_NAMES + ('set_posterior_narrowing',),
                 'ordered complete immutable mask contract required')
        for key, value in masks:
            _require(type(value) is (int if key == 'transition_token_budget' else bool), 'mask type')
        if len(masks) > len(MASK_NAMES):
            _require(dict(masks)['set_posterior_narrowing'] is True, 'optional mask emitted only when true')
        values = dict(masks)
        _require(values['transition_token_budget'] == 0 and values['investment_belief_narrowing'] is False,
                 'installed one-frame V4 masks required')
        _require(type(get('self_moves')) is bool, 'self_moves must be a bool')
        from .posterior_law_flag import check as check_law
        check_law(get('set_posterior_law'), context='actor contract')
        from . import set_source as declared_source
        from .mechanics_revision import MechanicsRevisionError, check as check_mechanics, require_supported
        name, revision = get('set_source'), get('mechanics_revision')
        # the mechanics revision first: an unsupported pairing is refused by its own name before any source check
        if revision is not None:
            revision = check_mechanics(revision, context='actor contract')   # exactly a registered str
            require_supported(name, revision, context='actor contract')
            _require(get('showdown_revision') == revision,
                     f'actor contract: mechanics revision {revision} needs it as its showdown_revision')
        else:
            # the absent direction: a declarable mechanics revision needs its declaration
            try:
                declarable = check_mechanics(get('showdown_revision'), context='actor contract')
            except MechanicsRevisionError:
                declarable = None   # the champion's revision, or an undeclarable fixture label
            _require(declarable is None,
                     f"actor contract: Showdown revision {get('showdown_revision')} is a declarable mechanics revision "
                     f"and needs its declaration")
        binding = get('mixture_training')
        if binding is not None:
            # Check every remaining type before comparing the issued tuple. In particular
            # an equality override must never stand in for April's absent declaration.
            _require((name is None or type(name) is str) and (revision is None or type(revision) is str)
                     and type(get('switch_legality')) is str and _hex(binding),
                     'actor contract: exact mixture declarations required')
            target = ActorContract.for_set_source(name, revision)
            _require(source == target.belief_set_source_hash and get('showdown_revision') == target.showdown_revision,
                     'actor contract: mixture target lineage differs')
            # The shared category digest varies with the trained format rows. Compare
            # it and the model against the loader's verified snapshot, not a monthly vocabulary.
            _require(get('categorical_vocab_size') == 1813
                     and _MIXTURE_BINDINGS.get(binding) == ActorContract._field_values(self),
                     'actor contract: original mixture training binding required')
        elif name is not None:
            record = declared_source.lineage(name)   # refuses a name that is not exactly a registered str
            fields = (source, get('category_vocab_sha256'), get('categorical_vocab_size'))
            _require(all(type(value) is kind for value, kind in zip(fields, (str, str, int)))
                     and fields == (record.source_hash, record.category_vocabulary_sha256, record.category_vocab_size),
                     f"actor contract: set source '{name}' needs its lineage's source, vocabulary and size")
        else:
            # the absent direction: no registered lineage's source or vocabulary without its declaration
            _require(declared_source.name_of_source_hash(source) is None
                     and declared_source.name_of_category_vocabulary(get('category_vocab_sha256')) is None,
                     "actor contract: a registered set source's source or vocabulary needs that set source declared")
        inst_dict = object.__getattribute__(self, '__dict__')
        _require('switch_legality' in inst_dict,
                 'actor contract: switch_legality must be present on the instance')
        switch_legality = inst_dict['switch_legality']
        _require(type(switch_legality) is str and switch_legality in ('execution', 'request'),
                 "actor contract: switch_legality must be exact 'execution' or 'request'")
        if get('mechanics_revision') is not None:
            _require(switch_legality == 'request',
                     "actor contract: declared December mechanics revision requires switch_legality='request'")
        else:
            _require(switch_legality == 'execution',
                     "actor contract: undeclared contract requires switch_legality='execution'")

    def _field_values(self):
        return tuple(object.__getattribute__(self, f.name) for f in _dataclass_fields(ActorContract))

    def __eq__(self, other):
        """The generated dataclass equality, after both operands' declared set-source fields are re-validated (a contract
        changed in place refuses rather than comparing equal). Undeclared contracts compare exactly as before."""
        ActorContract.require_set_source_fields(self)
        if type(other) is not ActorContract:
            return NotImplemented
        ActorContract.require_set_source_fields(other)
        return ActorContract._field_values(self) == ActorContract._field_values(other)

    def __ne__(self, other):
        equal = ActorContract.__eq__(self, other)
        return equal if equal is NotImplemented else not equal

    def __hash__(self):
        ActorContract.require_set_source_fields(self)
        return hash(ActorContract._field_values(self))

    @classmethod
    def for_set_source(cls, name, mechanics_revision=None):
        """The champion contract with a declared set source's source, vocabulary and size (and the set_source field),
        and a declared mechanics revision as its showdown_revision (and the mechanics_revision field); None for both gives
        the champion contract itself. Masks and the model binding are the champion's: callers replace checkpoint and model
        bindings as before."""
        from .mechanics_revision import check as check_mechanics, require_supported
        revision = check_mechanics(mechanics_revision, context='actor contract')
        require_supported(name, revision, context='actor contract')
        contract = cls.champion()
        if name is not None:
            from .set_source import lineage
            record = lineage(name)
            contract = replace(contract, belief_set_source_hash=record.source_hash,
                               category_vocab_sha256=record.category_vocabulary_sha256,
                               categorical_vocab_size=record.category_vocab_size, set_source=record.pin)
        if revision is not None:
            contract = replace(contract, showdown_revision=revision, mechanics_revision=revision,
                               switch_legality='request')
        return contract

    @classmethod
    def champion(cls):
        from .recorded_mirror_roots import CHAMPION_CONTRACT as c
        return cls(c['checkpoint_sha256'], c['category_vocab_sha256'], c['belief_set_source_hash'],
            c['model_config_sha256'], tuple((k, c['feature_masks'][k]) for k in MASK_NAMES),
            CHAMPION_SHOWDOWN_REVISION)

    def identity(self):
        """The contract's identity document: every field, self_moves only when on (off: the pre-self_moves identity, byte
        for byte). THE serialization of a contract: the namespace hashes it, and anything that records a contract (a study
        prespec, a provenance document) records it, never asdict(contract) or contract.__dict__. A declared contract is
        re-validated first (require_set_source_fields), so a contract changed in place never gets a namespace; an
        undeclared contract's identity is exactly as before."""
        ActorContract.require_set_source_fields(self)
        identity = dict(object.__getattribute__(self, '__dict__'))
        if identity.get('mixture_training') is None:identity.pop('mixture_training', None)
        if not identity['self_moves']:del identity['self_moves']
        if identity['set_posterior_law'] is None:del identity['set_posterior_law']
        if identity['set_source'] is None:del identity['set_source']
        if identity['mechanics_revision'] is None:del identity['mechanics_revision']
        if identity['switch_legality'] == 'execution':del identity['switch_legality']
        return identity

    @property
    def namespace(self):
        return _sha(_canonical(ActorContract.identity(self)))

    def encoder_masks(self):
        """The mask dict every v4_encoder.compile_encoder call for this contract passes: the declared feature_masks plus each
        OPTIONAL key, here self_moves, always declared (so an OBS_SELF_MOVES measurement override cannot flip a served
        catalog). THE single place optional mask keys are added. See gpu_engine.v4_encoder OPTIONAL_KEYS / ENCODE_ONLY: a
        future optional key that changes the fold (e.g. set-posterior narrowing) must stay IN the fold binding."""
        ActorContract.require_set_source_fields(self)
        masks = dict(self.feature_masks, self_moves=self.self_moves)
        if self.set_posterior_law is not None:
            masks['set_posterior_law'] = self.set_posterior_law   # fold-changing: joins the encoder's binding
        if self.switch_legality != 'execution':
            masks['switch_legality'] = self.switch_legality       # convention-changing: joins catalog & table-cache binding
        return masks


def _vocab_sha(vocab):
    # Tokens only, as always; a non-empty extension joins the hashed value so an extended vocabulary never shares
    # the identity of its base.
    extension = tuple(getattr(vocab, 'extension', ()))
    if extension:
        return _sha(_canonical({'tokens': tuple(vocab.tokens), 'extension': extension}))
    return _sha(_canonical(tuple(vocab.tokens)))


def _mask_values(masks):
    def value(key):
        return getattr(masks,'opponent_tendency_stats_block',getattr(masks,'stats_block',None)) if key=='stats_block' else getattr(masks,key)
    return tuple((k,value(k))for k in MASK_NAMES)+(
        (('set_posterior_narrowing',True),)if getattr(masks,'set_posterior_narrowing',False)else())


class OwnedProvider:
    """A backend or policy instance belongs to at most one game, ever."""
    def __init__(self, contract):
        _require(type(contract) is ActorContract, 'actor contract required')
        self.contract = contract
        self._claimed = False

    def claim(self, contract):
        _require(self.contract == contract and not self._claimed, 'provider namespace or ownership alias')
        self._claimed = True

    def close(self):
        pass


class RawPolicy(OwnedProvider):
    """Common raw selection callback, also usable with authored fake policies."""
    def __init__(self, contract, select_action: Callable, reset: Callable):
        super().__init__(contract)
        _require(callable(select_action) and callable(reset), 'bound raw callbacks required')
        self._select_action, self.reset = select_action, reset
        self._transformer_policy = None
        self._history = None
        self._history_owner = weakref.ref(self, _release_history)
        self._validate = lambda: None

    def select_action(self, observation, *, rng):
        self._validate()
        decision = self._select_action(observation, rng=rng)
        self._validate()
        return decision

    def reselect(self, original, observation, *, rng):
        """Replace the first inference's history entry on a rejected attempt."""
        self._validate()
        if self._transformer_policy is not None:
            from .neural_policy import _observation_player_key
            history = self._history[_observation_player_key(original)]
            _require(history and history[-1] is original, 'rejected choice is not the latest raw inference')
            history.pop()
        return self.select_action(observation, rng=rng)

    def confirm_choice(self, choice):
        """Receive a transport acknowledgement for the selected action."""

    def claim(self, contract):
        super().claim(contract)
        if self._transformer_policy is not None:
            _require(not getattr(self._transformer_policy, '_live_protocol_claimed', False),
                     'raw policy ownership alias')
            self._validate()
            self._history = self._transformer_policy._history_by_player
            _require(type(self._history) is dict, 'owned mutable history dictionary required')
            self._claim_history()
            self._transformer_policy._live_protocol_claimed = True

    def _claim_history(self):
        containers = tuple(_mutable_history(self._history))
        with _HISTORY_LOCK:
            # Validate the whole roster first, so refusal takes no partial lease.
            for value in containers:
                previous = _HISTORY_LEASES.get(id(value))
                _require(previous is None or previous[1]() is self,
                         'mutable raw history ownership alias')
            for value in containers:
                _HISTORY_LEASES[id(value)] = (value, self._history_owner)

    @classmethod
    def from_transformer(cls, contract, policy):
        """Bind an already-loaded model; never reads a checkpoint or changes precision."""
        from .neural_policy import TransformerSoftmaxPolicy, require_torch
        _require(type(policy) is TransformerSoftmaxPolicy, 'ordinary raw transformer policy required')
        config = policy.result.model_config
        _require(policy.weights_sha256 == contract.checkpoint_sha256
            and _sha(_canonical(config.to_dict())) == contract.model_config_sha256
            and _sha(_canonical(config.category_vocab)) == contract.category_vocab_sha256,
            'raw checkpoint/config/vocabulary contract mismatch')
        mask_values = dict(exact_state=config.exact_state_enabled,
            feature_pack_last_move=config.feature_pack_last_move,
            investment_belief_narrowing=config.investment_belief_narrowing,
            item_belief_narrowing=config.item_belief_narrowing, stats_block=config.stats_block_enabled,
            tier2_investment=config.tier2_investment, tier2_residuals=config.tier2_residuals,
            transition_token_budget=config.transition_token_budget)
        if getattr(config,'set_posterior_narrowing',False):mask_values['set_posterior_narrowing']=True
        _require(tuple(mask_values.items()) == contract.feature_masks
                 and bool(getattr(config, 'self_moves', False)) == contract.self_moves, 'raw feature masks differ')
        # V2 self_moves: a serving actor encodes what its checkpoint declares; OBS_SELF_MOVES is for measurement tools.
        from .observation import require_declared_self_moves
        require_declared_self_moves(bool(getattr(config, 'self_moves', False)), context='live protocol actor')
        _require(config.categorical_vocab_size == contract.categorical_vocab_size
            and config.token_type_vocab_size == contract.token_type_vocab_size
            and config.observation_schema_version == 'pokezero.observation.v4'
            and config.window_size == 1 and config.temporal_aggregator == 'mean'
            and (config.token_count, config.numeric_feature_count, config.categorical_feature_count) == (23,132,41),
            'one-frame V4 model required')
        _require(policy.deterministic is True and policy.exploration_epsilon == 0
            and policy.sampling_temperature == 1 and policy.family_gated_selection is False
            and policy.history_mask_k is None and not policy.model.training
            and _same_callable(policy.forward_fn, policy._default_forward),
            'unchanged deterministic raw selection required')
        torch = require_torch()
        _require(not torch.backends.mha.get_fastpath_enabled()
            and torch.get_float32_matmul_precision() == 'highest'
            and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
            'matched MHAOFF/TF32OFF/highest required')
        tensors = list(policy.model.parameters()) + list(policy.model.buffers())
        _require(all(t.device.type == 'cpu' and (not t.is_floating_point() or t.dtype == torch.float32)
                     for t in tensors), 'CPU FP32 model required')
        bound = cls(contract, policy.select_action, policy.reset)
        bound._transformer_policy = policy
        result, model = policy.result, policy.model
        forward, default_forward = policy.forward_fn, policy._default_forward
        select, reset = policy.select_action, policy.reset
        fields = ('deterministic', 'exploration_epsilon', 'sampling_temperature',
                  'family_gated_selection', 'history_mask_k', 'device', 'policy_id',
                  'checkpoint_path', 'record_policy_distribution')
        selection = tuple((type(getattr(policy,k)),getattr(policy,k)) for k in fields)
        timing = policy.inference_timing
        def validate_runtime():
            _require(policy.result is result and policy.result.model_config is config
                and policy.model is model and policy.weights_sha256 == contract.checkpoint_sha256
                and _sha(_canonical(config.to_dict())) == contract.model_config_sha256
                and _sha(_canonical(config.category_vocab)) == contract.category_vocab_sha256,
                'raw model/config/vocabulary binding drift')
            _require(tuple((k, getattr(config, {'exact_state':'exact_state_enabled',
                'stats_block':'stats_block_enabled'}.get(k,k))) for k,_ in contract.feature_masks) == contract.feature_masks
                and bool(getattr(config, 'self_moves', False)) == contract.self_moves,
                'raw feature mask binding drift')
            _require(tuple((type(getattr(policy,k)),getattr(policy,k)) for k in fields) == selection
                and _same_callable(policy.forward_fn, forward)
                and _same_callable(policy._default_forward, default_forward)
                and _same_callable(policy.select_action, select) and _same_callable(policy.reset, reset)
                and _same_callable(bound._select_action, select) and _same_callable(bound.reset, reset)
                and policy.inference_timing is timing, 'raw selection/function binding drift')
            _require(not policy.model.training
                and not torch.backends.mha.get_fastpath_enabled()
                and torch.get_float32_matmul_precision() == 'highest'
                and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
                'raw runtime precision/binding drift')
            _require(all(t.device.type == 'cpu' and (not t.is_floating_point() or t.dtype == torch.float32)
                for t in list(policy.model.parameters())+list(policy.model.buffers())), 'raw model dtype/device drift')
            if bound._history is not None:
                _require(policy._history_by_player is bound._history, 'raw history binding drift')
                bound._claim_history()
        bound._validate = validate_runtime
        return bound


def require_contract_simulator_revision(contract, *, env=None, showdown_root=None,
                                        context='simulator replay'):
    """Verify that a real-simulator env or checkout derives ``contract.showdown_revision``.

    Reads ``contract`` exclusively through ``ActorContract`` class methods (rule 9b), validates
    that its ``showdown_revision`` is a registered simulator revision, and refuses with
    ``SimulatorRevisionError`` when the env's derived ``_simulator_revision`` (and its belief
    ledger's ``simulator_revision``) or ``checkout_simulator_revision(showdown_root)`` is missing
    or differs from ``contract.showdown_revision``.
    """
    from .belief import SimulatorRevisionError, _registered_simulator_revision
    from .local_showdown import checkout_simulator_revision
    if type(contract) is not ActorContract:
        raise SimulatorRevisionError(
            f'{context}: exact ActorContract required, got {type(contract).__name__}')
    try:
        ActorContract.require_set_source_fields(contract)
        identity = ActorContract.identity(contract)
    except ValueError as exc:
        raise SimulatorRevisionError(f'{context}: {exc}') from exc
    expected = identity.get('showdown_revision')
    if expected is None:
        raise SimulatorRevisionError(f'{context}: ActorContract lacks showdown_revision')
    expected = _registered_simulator_revision(expected)
    if env is not None:
        actual = getattr(env, '_simulator_revision', None)
        ledger = getattr(env, '_belief_engine', None)
        if ledger is not None and getattr(ledger, 'simulator_revision', None) != actual:
            raise SimulatorRevisionError(
                f'{context}: env belief ledger simulator_revision '
                f'{getattr(ledger, "simulator_revision", None)!r} differs from env revision {actual!r}')
    elif showdown_root is not None:
        actual = checkout_simulator_revision(showdown_root)
    else:
        raise SimulatorRevisionError(
            f'{context}: env or showdown_root required to verify simulator revision')
    if type(actual) is not str or actual != expected:
        raise SimulatorRevisionError(
            f'{context}: contract requires simulator revision {expected}, '
            f'but checkout/env derived {actual!r}')
    return expected


def _matching_switch_legality(masks, contract) -> bool:
    """Exact str agreement on switch_legality: absent defaults to 'execution' only for genuine legacy
    April mask carriers whose class does not declare switch_legality (mechanics_revision is None),
    never for December contracts and never when a current-schema instance deleted the field."""
    contract_dict = object.__getattribute__(contract, '__dict__')
    if 'switch_legality' not in contract_dict:
        return False
    expected = contract_dict['switch_legality']
    if type(expected) is not str or expected not in ('execution', 'request'):
        return False
    dc_fields = getattr(type(masks), '__dataclass_fields__', None)
    declares_field = isinstance(dc_fields, dict) and 'switch_legality' in dc_fields
    if declares_field:
        try:
            masks_dict = object.__getattribute__(masks, '__dict__')
        except AttributeError:
            masks_dict = None
        if isinstance(masks_dict, dict):
            if 'switch_legality' not in masks_dict:
                return False
            actual = masks_dict['switch_legality']
        elif hasattr(masks, 'switch_legality'):
            actual = getattr(masks, 'switch_legality')
        else:
            return False
    elif hasattr(masks, 'switch_legality'):
        actual = getattr(masks, 'switch_legality')
    elif object.__getattribute__(contract, 'mechanics_revision') is None:
        actual = 'execution'
    else:
        return False
    return type(actual) is str and actual == expected


class PythonBackend(OwnedProvider):
    """Production incremental parser/encoder over one actual owning history."""
    def __init__(self, contract, *, config, battle_id, owner, stream_id):
        super().__init__(contract)
        from .local_showdown import LocalShowdownEnv, check_declared_reader_pair, declares_set_source
        from .showdown import _ReplayParser
        # A declared reader, when EITHER side declares a set source: the exact declared carrier on both sides, by name,
        # before anything is built (a matching source hash alone is never a declaration).
        declared = object.__getattribute__(contract, 'set_source') is not None or declares_set_source(config)
        if declared:
            check_declared_reader_pair(contract, config)
        _require(owner in ('p1','p2') and config.category_vocab is not None
            and config.observation_spec.schema_version == 'pokezero.observation.v4'
            and _vocab_sha(config.category_vocab) == contract.category_vocab_sha256
            and config.category_vocab.size == contract.categorical_vocab_size
            and _mask_values(config.feature_masks) == contract.feature_masks
            and bool(getattr(config.feature_masks, 'self_moves', False)) == contract.self_moves
            and getattr(config.feature_masks, 'set_posterior_law', None) == contract.set_posterior_law
            and _matching_switch_legality(config.feature_masks, contract)
            and config.set_belief_source is True, 'Python encoder contract differs')
        self.owner, self.env = owner, LocalShowdownEnv(config)   # a declared env checks its own reader when built
        require_contract_simulator_revision(contract, env=self.env, context='PythonBackend')
        _require(self.env._process is None and self.env._battle_token is None
            and self.env._belief_set_source.metadata.source_hash == contract.belief_set_source_hash,
            'fresh process-free bound Python source required')
        self.env._battle_id = battle_id
        # The parser replays the rules of the world this contract admits (pokezero.replay_rules.world_rules).
        from .replay_rules import world_rules
        self.env._parser = _ReplayParser(battle_id, complete_prefix=True,
            hp_visibility={owner:'exact', 'p2' if owner=='p1' else 'p1':'percentage'},
            simulator_revision=world_rules(contract).revision)

    def ingest(self, lines):
        self._check_namespace()
        for line in lines:
            # This internal seam names public ingestion "omniscient". Only the
            # already-isolated literal OWNER line reaches it, never another stream.
            stream = self.owner if line.startswith('|request|') else 'omniscient'
            self.env._apply_event(dict(type='stream', stream=stream, lines=[line]))
            self.env._sync_incremental_state()
        _require(set(self.env._latest_requests) <= {self.owner}
            and set(self.env._parser.requests) <= {self.owner}, 'foreign Python request state')

    def encode(self, snapshot):
        packet = _packet(snapshot.own_request_line, self.owner)
        self._check_namespace()
        _require(self.env._latest_requests.get(self.owner) == packet, 'Python owning request drift')
        observation = self.env.observe(self.owner)
        targets = _request_targets(packet)
        return observation, targets

    def _check_declared(self):
        """The declared reader at its use: contract and config against each other, then the env's own reader (its config,
        vocabulary and owned source, still bound to its belief engine; local_showdown.LocalShowdownEnv._check_declared_reader)."""
        from .local_showdown import check_declared_reader_pair
        check_declared_reader_pair(self.contract, self.env.config)
        self.env._check_declared_reader()

    def _check_namespace(self):
        from .local_showdown import declares_set_source
        if (object.__getattribute__(self.contract, 'set_source') is not None or declares_set_source(self.env.config)
                or self.env._declared_source is not None):
            self._check_declared()
        require_contract_simulator_revision(self.contract, env=self.env, context='PythonBackend')
        _require(self.env._process is None and self.env._battle_token is None
            and self.env._belief_set_source.metadata.source_hash == self.contract.belief_set_source_hash
            and _vocab_sha(self.env.config.category_vocab) == self.contract.category_vocab_sha256
            and _mask_values(self.env.config.feature_masks) == self.contract.feature_masks
            and bool(getattr(self.env.config.feature_masks, 'self_moves', False)) == self.contract.self_moves
            and getattr(self.env.config.feature_masks, 'set_posterior_law', None) == self.contract.set_posterior_law
            and _matching_switch_legality(self.env.config.feature_masks, self.contract)
            and self.env._parser.hp_visibility == {self.owner:'exact',
                'p2' if self.owner=='p1' else 'p1':'percentage'}, 'Python namespace drift')

    def close(self):
        _require(self.env._process is None and self.env._battle_token is None, 'unexpected simulator ownership')



class PythonReferenceBackend(PythonBackend):
    """A comparison's REFERENCE-ONLY Python view: the production PythonBackend, which alone may encode under a declared
    set-posterior law (showdown.PythonLawNotThreaded), because its product never reaches a forward pass. It holds the
    one reference capability and presents it only around its own encode; every actor refuses it by exact type
    (require_servable_backend), so it cannot serve. It exists only for the observation-parity comparison."""
    def encode(self, snapshot):
        from . import showdown
        token = showdown._LAW_REFERENCE.set((_LAW_REFERENCE_CAPABILITY, self))
        try:
            return PythonBackend.encode(self, snapshot)
        finally:
            showdown._LAW_REFERENCE.reset(token)


def _issue_reference_capability():
    from .showdown import _issue_law_reference_capability
    return _issue_law_reference_capability()


_LAW_REFERENCE_CAPABILITY = _issue_reference_capability()


def require_servable_backend(contract, backend, *, context):
    """The backend an actor is about to serve with: never the reference-only Python view, and never a Python backend
    under a declared set-posterior law (showdown.PythonLawNotThreaded: lifted only by threading the law into the
    Python reader and passing the observation-parity leg with the Python view fully gated)."""
    from .showdown import PYTHON_LAW_NOT_THREADED, PythonLawNotThreaded, require_serving_law_threaded
    if type(backend) is PythonReferenceBackend:
        raise PythonLawNotThreaded(f'{PYTHON_LAW_NOT_THREADED}: {context}: a reference-only Python view cannot serve '
                                   f'an actor')
    if isinstance(backend, PythonBackend):
        # Keyed on the contract AND on the masks the backend's env encodes with: either one declaring a law refuses,
        # so a contract and masks that disagree cannot serve a law-less Python view.
        ActorContract.require_set_source_fields(contract)
        require_serving_law_threaded(object.__getattribute__(contract, 'set_posterior_law'), context=context)
        env = getattr(backend, 'env', None)
        masks = getattr(getattr(env, 'config', None), 'feature_masks', None)
        require_serving_law_threaded(getattr(masks, 'set_posterior_law', None), context=context + ' (encoder masks)')

class JaxBackend(OwnedProvider):
    """Public fold, own requests, and explicit non-feature terminal lifecycle."""
    def __init__(self, contract, *, catalog, battle_id, owner, stream_id, compiled_functions=None):
        import numpy as np

        super().__init__(contract)
        from .recorded_encoder_runner import JaxRecordedAdapter
        _require(catalog.checkpoint_sha256 == contract.checkpoint_sha256
            and catalog.source.source_hash == contract.belief_set_source_hash
            and _vocab_sha(catalog.vocabulary) == contract.category_vocab_sha256
            and catalog.vocabulary.size == contract.categorical_vocab_size
            and _mask_values(catalog.masks) == contract.feature_masks
            and bool(getattr(catalog.masks,'self_moves',False)) == contract.self_moves
            and getattr(catalog.masks,'set_posterior_law',None) == contract.set_posterior_law
            and _matching_switch_legality(catalog.masks, contract),
            'JAX encoder contract differs')
        _require(owner in ('p1','p2'), 'absolute owning side required')
        self.catalog, self.owner = catalog, owner
        self._bound_owner, self._compiled_functions = owner, compiled_functions
        # Authenticate the catalog and admit every rule alias against the contract's world rules.
        from gpu_engine import replay_rules_device, v4_encoder
        from gpu_engine.public_moves import require_simulator_revision
        from .replay_rules import ReplayRuleError
        try:
            self._admission = replay_rules_device.admit_world(catalog, contract)
        except ReplayRuleError:
            # A genuine, internally consistent catalog bound to another registered revision still reports
            # SimulatorRevisionMismatch; an unauthentic or mixed catalog re-raises its admission refusal.
            try:
                rules = v4_encoder.catalog_rules(catalog)
            except ValueError:
                rules = None
            if rules is not None:
                require_simulator_revision(rules, contract.showdown_revision,
                                           world="the actor contract's Showdown checkout")
            raise
        self.adapter = JaxRecordedAdapter(catalog, owner_side=int(owner[1])-1,
                                         compiled_functions=compiled_functions)
        _require(not self.adapter.jax.config.jax_enable_x64
            and self.adapter.jax.config.jax_default_matmul_precision == 'highest', 'JAX precision differs')
        self.adapter.reset(stream_id=stream_id, battle_id=battle_id)
        self._catalog_binding = np.asarray(catalog.binding).copy()
        self.terminal_lifecycle_line = None

    def _check_namespace(self):
        import numpy as np
        from gpu_engine import replay_rules_device

        _require(self.owner == self._bound_owner and self.adapter.owner_side == int(self.owner[1])-1
            and self.adapter.catalog is self.catalog
            and self.adapter.compiled_functions is self._compiled_functions, 'JAX owner/catalog/function drift')
        rules = replay_rules_device.check(self._admission, self.catalog)
        _require(rules.revision == self.contract.showdown_revision, 'JAX replay-rule contract drift')
        self.adapter._check_compiled_functions()
        _require(self.catalog.checkpoint_sha256 == self.contract.checkpoint_sha256
            and self.catalog.source.source_hash == self.contract.belief_set_source_hash
            and _vocab_sha(self.catalog.vocabulary) == self.contract.category_vocab_sha256
            and _mask_values(self.catalog.masks) == self.contract.feature_masks
            and bool(getattr(self.catalog.masks,'self_moves',False)) == self.contract.self_moves
            and getattr(self.catalog.masks,'set_posterior_law',None) == self.contract.set_posterior_law
            and _matching_switch_legality(self.catalog.masks, self.contract)
            and np.array_equal(np.asarray(self.catalog.binding),self._catalog_binding), 'JAX namespace drift')
        _require(not self.adapter.jax.config.jax_enable_x64
            and self.adapter.jax.config.jax_default_matmul_precision == 'highest', 'JAX precision drift')

    def ingest(self, lines):
        self._check_namespace()
        _require(self.terminal_lifecycle_line is None, 'JAX lifecycle already terminal')
        # Flush segments at EVERY request: never move a request across later
        # public evidence, even though JAX private features are boundary-local.
        segment = []
        for line in lines:
            if self.terminal_lifecycle_line is not None:
                _require(line == '|', 'postterminal JAX lifecycle input')
            elif _terminal(line):
                if segment:
                    self.adapter.feed(tuple(segment)); segment = []
                self._require_no_held_line('terminal')
                # Canonical win/tie is consumed as a host lifecycle control,
                # not mislabeled as an implemented public feature event. The
                # actor retains its literal bytes in the owning prefix journal.
                self.terminal_lifecycle_line = line
            elif line.startswith('|request|'):
                if segment:
                    self.adapter.feed(tuple(segment)); segment = []
                self._require_no_held_line('request')
                self.adapter.encoder.parse_own_requests(self.catalog,
                    [_packet(line,self.owner)], owner_sides=[int(self.owner[1])-1])
            else:
                segment.append(line)
        if segment:
            self.adapter.feed(tuple(segment))

    def _require_no_held_line(self, control):
        # A held public line (public_wire's later-order Destiny Bond activation) is completed only by its
        # user's faint as the very next public line, never across a request or a terminal control.
        _require(getattr(self.adapter.host, 'deferred_activation', None) is None,
                 f"held Destiny Bond activation requires its user's faint before a {control} line")

    @property
    def held_public_line(self):
        return getattr(self.adapter.host, 'deferred_activation', None) is not None

    def encode(self, snapshot):
        import numpy as np

        self._check_namespace()
        _require(self.terminal_lifecycle_line is None, 'no encoding after JAX terminal lifecycle')
        side = int(self.owner[1])-1
        packet = _packet(snapshot.own_request_line, self.owner)
        arrays = self.adapter.encode(packet, owner_side=side)
        own = self.adapter.encoder.parse_own_requests(self.catalog,[packet],owner_sides=[side])
        from gpu_engine.private_requests import action_inputs
        actions = action_inputs(own.actions.request, observer_side=side)
        _require(np.array_equal(arrays['legal_action_mask'], np.asarray(actions.legal)[0]),
                 'encoded/request legal mask differs')
        return arrays, tuple(int(x) for x in np.asarray(actions.switch_targets)[0])


def _request_targets(packet):
    # Identical source canonical switch ordering, derived ONLY from own party.
    from .actions import canonical_switch_action_map
    rows = packet['side'].get('pokemon')
    _require(type(rows) is list and 1 <= len(rows) <= 6
        and all(type(p) is dict for p in rows), 'own singles team required')
    active = [i for i,p in enumerate(rows) if p.get('active') is True]
    _require(len(active) == 1, 'exactly one own active required')
    targets = tuple(canonical_switch_action_map(active[0], team_size=len(rows)))
    return targets + (-1,)*(5-len(targets))


@dataclass(frozen=True)
class OwnerSnapshot:
    namespace: str
    battle_id: str
    owner: str
    seed: int
    stream_id: int
    generation: int
    lines: tuple[str, ...]
    prefix_sha256: str
    request_count: int
    own_request_line: str | None


class NoAction(ValueError):
    """A legitimate absent/waiting own request; no policy call is permitted."""


TRAPPED_CHOICE_ERRORS = (
    "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped",
    "|error|[Invalid choice] Can't switch: The active Pokémon is trapped",
)


class LiveProtocolActor:
    def __init__(self, contract, *, backend_factory, policy_factory, allow_maybe_trapped_switches=False):
        _require(type(contract) is ActorContract and callable(backend_factory)
            and callable(policy_factory), 'contract and fresh providers required')
        _require(type(allow_maybe_trapped_switches) is bool, 'typed maybe-trapped serving flag required')
        self.allow_maybe_trapped_switches = allow_maybe_trapped_switches
        self.contract, self.backend_factory, self.policy_factory = contract, backend_factory, policy_factory
        self.status, self._seen_battles, self._seen_streams = 'IDLE', set(), set()
        self._backend = self._policy = None

    def begin_game(self, *, battle_id, owner, seed, stream_id):
        _require(self.status in ('IDLE','CLOSED') and type(battle_id) is str and battle_id.strip()
            and battle_id not in self._seen_battles and owner in ('p1','p2') and type(owner) is str
            and type(seed) is int and 0 <= seed < 2**32 and type(stream_id) is int
            and 0 < stream_id < 2**31 and stream_id not in self._seen_streams,
            'fresh canonical battle/owner/seed/stream registration required')
        self._seen_battles.add(battle_id); self._seen_streams.add(stream_id)
        self.battle_id, self.owner, self.seed, self.stream_id = battle_id, owner, seed, stream_id
        self._lines, self._request_line, self._request_count = [], None, 0
        self.generation, self._prefix, self._snapshot = 0, hashlib.sha256(), None
        self._decision_generation, self._choice, self.error, self.close_error = None, None, None, None
        self._decision_observation, self._decision_snapshot = None, None
        self._decision_request_count, self._terminal = None, False
        self._trapped_rejection_pending = False
        self._unconfirmed_choice = None
        self._terminal_lifecycle_line = None
        self._backend = self._policy = None
        self.status = 'ACTIVE'
        try:
            self._backend = self.backend_factory(self.contract,battle_id=battle_id,owner=owner,stream_id=stream_id)
            require_servable_backend(self.contract, self._backend, context='LiveProtocolActor')
            self._policy = self.policy_factory(self.contract)
            _require(isinstance(self._backend,OwnedProvider) and isinstance(self._policy,RawPolicy),
                     'owned backend and common raw policy required')
            self._backend.claim(self.contract); self._policy.claim(self.contract)
            self._policy.reset()
        except BaseException as error:
            self._poison(error); raise

    def _active(self):
        _require(self.status == 'ACTIVE', 'actor not active')
        if self._backend.contract != self.contract or self._policy.contract != self.contract:
            error = ValueError('provider namespace drift')
            self._poison(error)
            raise error

    def _poison(self, error):
        self.status, self.error, self._snapshot, self._choice = 'POISONED', type(error).__name__, None, None
        self._decision_observation, self._decision_snapshot = None, None

    @property
    def prefix_sha256(self):
        return self._prefix.hexdigest()

    def accept_owner_stream(self, *, battle_id, owner, generation, prefix_sha256, lines, received_at=None):
        self._active()
        try:
            _require(type(battle_id) is str and type(owner) is str
                and battle_id == self.battle_id and owner == self.owner and type(generation) is int
                and generation == self.generation and _hex(prefix_sha256)
                and prefix_sha256 == self.prefix_sha256,
                'stream battle/owner/generation/prefix mismatch')
            _require(not self._terminal, 'postterminal owner stream')
            _require(type(lines) is tuple and bool(lines) and all(type(s) is str and s.startswith('|')
                and '\n' not in s and '\r' not in s for s in lines), 'literal owning line tuple required')
            timer_receiver = getattr(self._backend, 'observe_timer_receipt', None)
            if timer_receiver is not None:
                timer_receiver(lines, received_at=received_at)
            terminal_seen = False
            terminal_line = None
            for line in lines:
                # A bare pipe is the existing protocol's empty separator.
                # It contains no event or private request. No other annotation
                # or gameplay after a terminal is admitted by this actor.
                _require(not terminal_seen or line == '|', 'postterminal line within owner chunk')
                if _terminal(line):
                    terminal_seen, terminal_line = True, line
            requests = [line for line in lines if line.startswith('|request|')]
            for line in requests:
                _packet(line,self.owner)
            feature_lines = lines
            if self._trapped_rejection_pending:
                for index, line in enumerate(lines):
                    if line.startswith('|request|'):
                        break
                    if line in TRAPPED_CHOICE_ERRORS:
                        # A matched private choice error is wire control only.
                        # Its literal bytes remain in the owning prefix.
                        feature_lines = lines[:index] + lines[index + 1:]
                        self._trapped_rejection_pending = False
                        break
            if feature_lines:
                self._backend.ingest(feature_lines)
            for line in lines:
                self._prefix.update(line.encode()+b'\n')
            self._lines.extend(lines)
            self._request_count += len(requests)
            if requests:
                self._trapped_rejection_pending = False
                self._request_line = requests[-1]
            self._terminal = terminal_seen
            self._terminal_lifecycle_line = terminal_line
            self.generation += 1
            self._snapshot, self._choice = None, None
            self._decision_observation, self._decision_snapshot = None, None
        except BaseException as error:
            self._poison(error); raise

    def snapshot_boundary(self):
        self._active()
        self._snapshot = OwnerSnapshot(self.contract.namespace,self.battle_id,self.owner,self.seed,
            self.stream_id,self.generation,tuple(self._lines),self.prefix_sha256,
            self._request_count,self._request_line)
        return self._snapshot

    def _current(self, snapshot):
        self._active()
        _require(snapshot is self._snapshot and type(snapshot) is OwnerSnapshot
            and snapshot.namespace == self.contract.namespace and snapshot.generation == self.generation
            and snapshot.prefix_sha256 == self.prefix_sha256, 'stale or foreign owning snapshot')

    def decide(self, snapshot, *, rng):
        self._current(snapshot)
        self._decision_observation, self._decision_snapshot = None, None
        if self._terminal or snapshot.own_request_line is None or not _actionable(_packet(snapshot.own_request_line,self.owner)):
            raise NoAction('own request is not actionable')
        _require(self._decision_request_count != self._request_count, 'own request already consumed')
        try:
            encoded, targets = self._backend.encode(snapshot)
            observation = self._observation(encoded,snapshot)
            from .showdown import _legal_action_mask
            request = _packet(snapshot.own_request_line, self.owner)
            switch_legality = self.contract.switch_legality
            _require(type(switch_legality) is str and switch_legality in ('execution', 'request'),
                     'invalid contract switch_legality')
            request_view = switch_legality == 'request'
            _require(observation.legal_action_mask == _legal_action_mask(request, allow_maybe_trapped=request_view),
                     'encoded own legal mask differs')
            targets = tuple(targets)
            _require(targets == _request_targets(request), 'encoded own switch targets differ')
            if self.allow_maybe_trapped_switches and not request_view:
                observation = replace(observation, legal_action_mask=_legal_action_mask(request, allow_maybe_trapped=True))
            decision = self._policy.select_action(observation,rng=rng)
            self._active()
            _require(type(decision) is PolicyDecision and type(decision.action_index) is int
                and observation.legal_action_mask[decision.action_index], 'illegal raw decision')
            action = decision.action_index
            self._choice = f'move {action+1}' if action < 4 else f'switch {targets[action-4]+1}'
            _require(action < 4 or targets[action-4] >= 0, 'missing switch target')
            if self.allow_maybe_trapped_switches:
                self._unconfirmed_choice = self._choice
            self._decision_generation = self.generation
            self._decision_request_count = self._request_count
            self._decision_observation, self._decision_snapshot = observation, snapshot
            return decision
        except BaseException as error:
            self._poison(error); raise

    def confirm_choice(self, choice):
        self._active()
        _require(self._unconfirmed_choice is not None and choice == self._unconfirmed_choice,
                 'acknowledgement does not match the pending owning choice')
        self._policy.confirm_choice(choice)
        self._unconfirmed_choice = None

    def abandon_choice(self):
        """The transport did not send the bound decision (a newer request superseded it, or the deadline policy sent
        the request's default instead): no acknowledgement will come for it. A policy that holds per-choice state until
        its acknowledgement (`abandon_choice` on the policy) releases it; nothing else changes."""
        self._active()
        if self._unconfirmed_choice is None:
            return
        self._unconfirmed_choice = None
        abandon = getattr(self._policy, 'abandon_choice', None)
        if abandon is not None:
            abandon()

    def tentative_switch(self, snapshot):
        self._current(snapshot)
        if not self.allow_maybe_trapped_switches or not self.choice(snapshot).startswith('switch '):
            return False
        from .showdown import _active_request, _request_kind
        request = _packet(snapshot.own_request_line, self.owner)
        active = _active_request(request)
        return (_request_kind(request) == 'move' and active is not None
                and active.get('maybeTrapped') is True and active.get('trapped') is not True)

    def retry_trapped_switch(self, snapshot, *, rng):
        original = self.decision_observation(snapshot)
        _require(self.tentative_switch(snapshot), 'expected a rejected maybe-trapped switch')
        moves = original.legal_action_mask[:4]
        _require(any(moves), 'trapped request has no legal move fallback')
        observation = replace(original, legal_action_mask=moves + (False,) * 5)
        try:
            decision = self._policy.reselect(original, observation, rng=rng)
            self._active()
            action = decision.action_index
            _require(type(decision) is PolicyDecision and type(action) is int and 0 <= action < 4
                     and moves[action], 'illegal trapped fallback')
            self._choice = f'move {action + 1}'
            self._unconfirmed_choice = self._choice
            self._decision_observation = observation
            self._trapped_rejection_pending = True
            return decision
        except BaseException as error:
            self._poison(error); raise

    def accept_trapped_rejection(self, snapshot):
        """The server refused the tentative switch bound on `snapshot` and the transport will not re-decide (the
        request's deadline passed): the refused choice is released (`abandon_choice`) and the refusal, which arrives
        in the next fold before the re-sent request, is filtered as wire control, exactly as after a retry."""
        _require(self.tentative_switch(snapshot), 'expected a rejected maybe-trapped switch')
        self.abandon_choice()
        self._trapped_rejection_pending = True

    def _observation(self, encoded, snapshot):
        import numpy as np

        arrays = encoded if type(encoded) is dict else {k:getattr(encoded,k) for k in SHAPES}
        _require(set(arrays) == set(SHAPES), 'exact five owning tensors required')
        result = {}
        for name, shape in SHAPES.items():
            a = np.asarray(arrays[name])
            kind = 'b' if name.endswith('mask') else 'iu' if name != 'numeric_features' else 'iuf'
            _require(a.shape == shape and a.dtype.kind in kind and np.isfinite(a).all(), 'invalid tensor '+name)
            if name == 'numeric_features':
                a = a.astype(np.float32)
                _require(np.isfinite(a).all(), 'nonfinite FP32 numeric tensor')
            elif not name.endswith('mask'):
                limit = self.contract.token_type_vocab_size if name=='token_type_ids' else self.contract.categorical_vocab_size
                _require((a >= 0).all() and (a < limit).all(), 'category/token index outside bound vocabulary')
            result[name] = tuple(tuple(row) for row in a.tolist()) if a.ndim==2 else tuple(a.tolist())
        _require(any(result['legal_action_mask']) and any(result['attention_mask']), 'no legal attended observation')
        if isinstance(encoded,PokeZeroObservationV0):
            _require(encoded.schema_version == 'pokezero.observation.v4' and encoded.perspective is not None
                and encoded.perspective.player_id == self.owner and encoded.metadata.get('battle_id') == self.battle_id,
                'Python observation owner/schema differs')
        return PokeZeroObservationV0(**result,schema_version='pokezero.observation.v4',
            perspective=ObservationPerspective.from_showdown_slot(self.owner,self.owner),
            metadata=MappingProxyType(dict(battle_id=self.battle_id,player_id=self.owner,
                owner_prefix_sha256=snapshot.prefix_sha256,actor_namespace=snapshot.namespace,
                generation=snapshot.generation,**UNQUALIFIED)))

    def choice(self, snapshot):
        self._current(snapshot)
        _require(self._choice is not None and self._decision_generation == self.generation, 'no bound decision')
        return self._choice

    def decision_observation(self, snapshot):
        """Exact immutable raw-policy input, after a completed current decision.

        This accessor performs no encoding, inference or cursor advance. Keep
        the snapshot passed to decide: an equal or newly issued snapshot is not
        the successful decision's identity.
        """
        self._current(snapshot)
        _require(not self._terminal and self._decision_snapshot is snapshot
            and self._decision_observation is not None and self._choice is not None
            and self._decision_generation == snapshot.generation
            and self._decision_request_count == snapshot.request_count,
            'no completed owning decision observation')
        return self._decision_observation

    def close_game(self):
        _require(self.status in ('ACTIVE','POISONED'), 'actor already closed or unstarted')
        was_poisoned = self.status == 'POISONED'
        # A stream that ends with a held public line is incomplete, never a clean abort.
        held = bool(getattr(self._backend, 'held_public_line', False))
        for provider in (self._backend,self._policy):
            if isinstance(provider,OwnedProvider):
                try:
                    provider.close()
                except BaseException as error:
                    self.close_error = type(error).__name__; was_poisoned = True
        if held:
            self.close_error = self.close_error or 'HeldPublicLine'; was_poisoned = True
        self.status, self._snapshot, self._choice = 'CLOSED', None, None
        self._decision_observation, self._decision_snapshot = None, None
        telemetry = [provider.telemetry_complete for provider in (self._backend,self._policy)
                     if hasattr(provider,'telemetry_complete')]
        telemetry_status = [provider.telemetry_status for provider in (self._backend,self._policy)
                            if hasattr(provider,'telemetry_status')]
        return dict(**({'telemetry_complete': all(telemetry),'telemetry_status':telemetry_status} if telemetry else {}),
            status='FAILED_CLOSED' if was_poisoned else 'TERMINAL_UNQUALIFIED' if self._terminal else 'ABORTED_UNQUALIFIED',
            battle_id=self.battle_id,owner=self.owner,generation=self.generation,
            terminal_seen=self._terminal,
            terminal_lifecycle=(dict(consumed=True,kind=self._terminal_lifecycle_line.split('|')[1],
                line_sha256=_sha(self._terminal_lifecycle_line.encode()),
                scope='OWNING_HOST_LIFECYCLE_NOT_A_DEVICE_FEATURE')
                if self._terminal_lifecycle_line is not None else None),
            owner_lines=len(self._lines),owner_requests=self._request_count,
            prefix_sha256=self.prefix_sha256,error=self.error,close_error=self.close_error,**UNQUALIFIED)
