"""Optional PyTorch transformer policy scaffold.

The base PokeZero package deliberately stays dependency-light. This module is
safe to import without PyTorch installed; construction, tensor conversion, and
training helpers fail with a targeted install message until the `neural` extra
is available.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, fields as dataclass_fields, replace
import hashlib
import json
import math
import os
from os import PathLike
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Callable, ClassVar, Iterable, Mapping, Sequence

from .actions import ACTION_COUNT, ACTION_SCHEMA_VERSION, MOVE_ACTION_COUNT
from .dataset import (
    TrajectoryDatasetConfig,
    TrainingBatch,
    iter_training_batches,
    iter_training_batches_with_capped_auxiliary,
    slice_training_batch,
)
from .observation import (
    LEGACY_OBSERVATION_SCHEMA_VERSIONS,
    OBSERVATION_SCHEMA_VERSION_V2,
    OBSERVATION_SCHEMA_VERSION_V2_1,
    OBSERVATION_SCHEMA_VERSION_V2_2,
    SUPPORTED_OBSERVATION_SCHEMA_VERSIONS,
    TRANSITION_TOKEN_COUNT,
    UNVERSIONED_OBSERVATION_SCHEMA,
    ObservationFeatureMasks,
    ObservationSpec,
    PokeZeroObservationV0,
)
from .padding import zeros_like as _zeros_like
from .policy import PolicyDecision, legal_action_indices
from .showdown import (
    ACTION_CANDIDATE_TOKEN_OFFSET,
    DEFAULT_REPLAY_OBSERVATION_SPEC,
    REPLAY_OBSERVATION_SPECS_BY_SCHEMA,
    TRANSITION_TOKEN_OFFSET,
    observation_spec_for_schema,
)

try:  # pragma: no cover - exercised only when the optional dependency exists.
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - covered through require_torch.
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


NEURAL_POLICY_SCHEMA_VERSION = "pokezero.neural_policy.v0"
# V1 is intentionally reserved for checkpoints whose value head has two hidden layers.  A v0
# reader does not know ``value_head_hidden_layers`` and would otherwise construct a linear head,
# tolerate the renamed head tensors, and score with a fresh random value head.  Failing closed in
# older readers is preferable to that plausible-looking but invalid result.
NEURAL_POLICY_VALUE_HEAD_LADDER_SCHEMA_VERSION = "pokezero.neural_policy.v1"
SUPPORTED_NEURAL_POLICY_SCHEMA_VERSIONS = (
    NEURAL_POLICY_SCHEMA_VERSION,
    NEURAL_POLICY_VALUE_HEAD_LADDER_SCHEMA_VERSION,
)
NEURAL_TRAINING_SCHEMA_VERSION = "pokezero.neural_training.v0"
NEURAL_INSTALL_MESSAGE = "PyTorch is required for neural policy support. Install with `pip install -e .[neural]`."
DEFAULT_TOKEN_TYPE_VOCAB_SIZE = 16
CONSTANT_LEARNING_RATE_SCHEDULE = "constant"
MIT_THESIS_LEARNING_RATE_SCHEDULE = "mit-thesis"
LEARNING_RATE_SCHEDULES = (CONSTANT_LEARNING_RATE_SCHEDULE, MIT_THESIS_LEARNING_RATE_SCHEDULE)
# Small safety net for graceful degradation only. Gen 3 randbats are a closed universe and
# the lean encoding drops every dynamic/unactionable string (HP text, usernames, winner,
# free-form event payloads), so in practice nothing actionable should reach the OOV block;
# the spy audit found zero uncovered bounded categories. Sized for collision comfort, not as
# a real feature (was 4096, which dominated the embedding table with ~524K dead params).
DEFAULT_CATEGORY_OOV_BUCKETS = 16
TORCH_NUM_THREADS_ENV = "POKEZERO_TORCH_NUM_THREADS"
TORCH_NUM_INTEROP_THREADS_ENV = "POKEZERO_TORCH_NUM_INTEROP_THREADS"
_TORCH_THREAD_ENV_APPLIED = False
_INFERENCE_FORWARD_ROLES = (
    "action_prior",
    "opponent_action_prior",
    "policy",
    "value",
)


@dataclass(frozen=True)
class TransformerInferenceTiming:
    """A snapshot of encode and inference work for transformer evaluations.

    The two components intentionally overlap higher-level Root-PUCT timing
    buckets. They are diagnostic sub-slices, not inputs to residual timing
    accounting.
    """

    observation_encoding_seconds: float = 0.0
    observation_encoding_count: int = 0
    neural_forward_seconds: float = 0.0
    neural_forward_count: int = 0
    action_prior_neural_forward_seconds: float = 0.0
    action_prior_neural_forward_count: int = 0
    opponent_action_prior_neural_forward_seconds: float = 0.0
    opponent_action_prior_neural_forward_count: int = 0
    policy_neural_forward_seconds: float = 0.0
    policy_neural_forward_count: int = 0
    value_neural_forward_seconds: float = 0.0
    value_neural_forward_count: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "observation_encoding_seconds": self.observation_encoding_seconds,
            "observation_encoding_count": self.observation_encoding_count,
            "neural_forward_seconds": self.neural_forward_seconds,
            "neural_forward_count": self.neural_forward_count,
            "action_prior_neural_forward_seconds": self.action_prior_neural_forward_seconds,
            "action_prior_neural_forward_count": self.action_prior_neural_forward_count,
            "opponent_action_prior_neural_forward_seconds": self.opponent_action_prior_neural_forward_seconds,
            "opponent_action_prior_neural_forward_count": self.opponent_action_prior_neural_forward_count,
            "policy_neural_forward_seconds": self.policy_neural_forward_seconds,
            "policy_neural_forward_count": self.policy_neural_forward_count,
            "value_neural_forward_seconds": self.value_neural_forward_seconds,
            "value_neural_forward_count": self.value_neural_forward_count,
        }


@dataclass
class TransformerInferenceTimingAccumulator:
    """Mutable per-policy timing sink shared by Root-PUCT evaluator closures."""

    observation_encoding_seconds: float = 0.0
    observation_encoding_count: int = 0
    neural_forward_seconds: float = 0.0
    neural_forward_count: int = 0
    action_prior_neural_forward_seconds: float = 0.0
    action_prior_neural_forward_count: int = 0
    opponent_action_prior_neural_forward_seconds: float = 0.0
    opponent_action_prior_neural_forward_count: int = 0
    policy_neural_forward_seconds: float = 0.0
    policy_neural_forward_count: int = 0
    value_neural_forward_seconds: float = 0.0
    value_neural_forward_count: int = 0

    def add_observation_encoding(self, elapsed_seconds: float) -> None:
        self.observation_encoding_seconds += elapsed_seconds
        self.observation_encoding_count += 1

    def add_neural_forward(self, elapsed_seconds: float, *, role: str = "policy") -> None:
        if role not in _INFERENCE_FORWARD_ROLES:
            raise ValueError(f"unknown transformer inference timing role: {role!r}")
        self.neural_forward_seconds += elapsed_seconds
        self.neural_forward_count += 1
        setattr(
            self,
            f"{role}_neural_forward_seconds",
            float(getattr(self, f"{role}_neural_forward_seconds")) + elapsed_seconds,
        )
        setattr(
            self,
            f"{role}_neural_forward_count",
            int(getattr(self, f"{role}_neural_forward_count")) + 1,
        )

    def snapshot(self) -> TransformerInferenceTiming:
        return TransformerInferenceTiming(
            observation_encoding_seconds=self.observation_encoding_seconds,
            observation_encoding_count=self.observation_encoding_count,
            neural_forward_seconds=self.neural_forward_seconds,
            neural_forward_count=self.neural_forward_count,
            action_prior_neural_forward_seconds=self.action_prior_neural_forward_seconds,
            action_prior_neural_forward_count=self.action_prior_neural_forward_count,
            opponent_action_prior_neural_forward_seconds=(
                self.opponent_action_prior_neural_forward_seconds
            ),
            opponent_action_prior_neural_forward_count=(
                self.opponent_action_prior_neural_forward_count
            ),
            policy_neural_forward_seconds=self.policy_neural_forward_seconds,
            policy_neural_forward_count=self.policy_neural_forward_count,
            value_neural_forward_seconds=self.value_neural_forward_seconds,
            value_neural_forward_count=self.value_neural_forward_count,
        )


def collect_categorical_ids(
    paths: str | PathLike[str] | Path | Iterable[str | PathLike[str] | Path],
) -> tuple[int, ...]:
    """Collect the distinct non-zero categorical ids that occur in rollout JSONL.

    These are the only embedding rows that ever carry trained signal. A compact category
    vocabulary built from them keeps a dedicated, collision-free row for every id the model
    can learn from the given data. Ids absent here are untrained (initialization) rows in
    either the full hash table or the compact table; in the compact table they fold into a
    shared out-of-vocabulary block and may collide, but since both schemes leave them
    untrained this does not change learned behavior.
    """
    if isinstance(paths, (str, Path, PathLike)):
        paths = [paths]
    ids: set[int] = set()
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                trajectory = record.get("trajectory") if isinstance(record, Mapping) else None
                steps = (trajectory or record).get("steps", []) if isinstance(trajectory or record, Mapping) else []
                for step in steps:
                    observation = step.get("observation") or {}
                    for row in observation.get("categorical_ids", []):
                        for value in row:
                            ivalue = int(value)
                            if ivalue > 0:
                                ids.add(ivalue)
    return tuple(sorted(ids))


class TorchUnavailableError(RuntimeError):
    """Raised when optional neural functionality is used without PyTorch."""


def _require_shaping_json(value: str, *, field: str) -> str:
    """Validate a shaping spec string and normalize it to canonical ShapingConfig JSON."""
    from .shaping import resolve_shaping_config

    try:
        config = resolve_shaping_config(value)
    except (ValueError, TypeError, OSError) as exc:
        raise ValueError(f"{field} is not a valid shaping config: {exc}") from exc
    if config is None:
        raise ValueError(f"{field} must be a shaping config, not an explicit-off spelling; use None.")
    return config.canonical_json()


@dataclass(frozen=True)
class TransformerPolicyConfig:
    """Entity-token transformer architecture for `PokeZeroObservationV0` batches."""

    policy_id: str = "entity-transformer"
    # Spec v2 default: window=1 current-state snapshots — temporal context lives in the
    # observation's transition-token block, not in stacked history copies. Deeper windows remain
    # a config choice (the window machinery is unchanged).
    window_size: int = 1
    categorical_vocab_size: int = 2
    token_type_vocab_size: int = DEFAULT_TOKEN_TYPE_VOCAB_SIZE
    # All three widths resolve from ``observation_schema_version`` in ``__post_init__``. A
    # dataclass-time default cannot safely read the global replay spec: the selected schema may
    # differ from the process-wide fresh-artifact default (for example, a v2.2 config after a v4
    # rotation). #1227 fixed ``token_count`` this way; the two feature widths carried the same
    # defect and are fixed here, because ``token_count`` dying loudly was the only thing masking
    # them -- once it resolved, a v4 config silently kept v2.2's 51/155 against v4's 41/132.
    categorical_feature_count: int | None = None
    numeric_feature_count: int | None = None
    token_count: int | None = None
    embedding_dim: int = 128
    #: Hidden width of the value head. None = the incumbent single ``nn.Linear(embedding_dim, 1)``.
    #: Set to widen it to ``Linear(embedding_dim, h) -> GELU -> Linear(h, 1)``. This is the
    #: Phase 3 V1 arm: the incumbent head is ONE linear functional of a 512-dim embedding --
    #: 513 parameters, measured at 0.0050% of the 10,182,667 in `checkpoints/pz-v2-2-1m.pt`
    #: (an earlier revision said "0.01% of a 10.01M model", carried forward from the handoff
    #: without re-deriving it) -- while the policy side gets the whole transformer, so it may
    #: simply lack the direction that separates siblings.
    value_head_hidden: int | None = None
    #: Minimum meaningful width. `1` builds `Linear(d,1) -> GELU -> Linear(1,1)`, which is
    #: `c*GELU(w.x+b)+d` -- a scalar reparameterisation of a SINGLE linear functional, with
    #: sibling ordering identical to the incumbent's up to GELU's tail. It passes an additivity
    #: check (the activation is present) while adding no capacity, so it is refused rather than
    #: silently accepted as an arm.
    VALUE_HEAD_HIDDEN_MIN: ClassVar[int] = 8
    #: Two hidden widths make the Stage-1 three-linear-layer arm:
    #: ``Linear(d,h1) -> GELU -> Linear(h1,h2) -> GELU -> Linear(h2,1)``.  A tuple rather
    #: than an overloaded scalar keeps legacy two-layer checkpoints byte- and schema-compatible.
    #: The ladder has exactly this one new architecture; arbitrary-depth heads need their own
    #: contract rather than turning a registered three-arm experiment into an open-ended sweep.
    value_head_hidden_layers: tuple[int, ...] = ()
    transformer_layers: int = 2
    attention_heads: int = 4
    feedforward_dim: int = 256
    dropout: float = 0.1
    action_schema_version: str = ACTION_SCHEMA_VERSION
    # NAMES v2.2, it does not read the global. A dataclass default is frozen at class-definition
    # time, so `= OBSERVATION_SCHEMA_VERSION` stamped whatever the process default happened to be
    # -- meaning a config built without naming its schema silently re-aimed the moment the default
    # rotated, and `__post_init__` then resolved all three widths from that new stamp. #1244 fixed
    # exactly this for `ObservationSpec.schema_version` and `PokeZeroObservationV0.schema_version`
    # (both now `= OBSERVATION_SCHEMA_VERSION_V2_2`) and missed this third one, which is the same
    # field on the same kind of self-describing artifact.
    #
    # v2.2 is the correct value because it is the schema fresh artifacts are stamped with today; a
    # caller wanting another one names it, which is the whole point. This retires the ledger's
    # `implicit:TransformerPolicyConfig` surface: `derive_surfaces` identifies a surface BY its
    # field default being one of the globals, so naming a version removes the class.
    observation_schema_version: str = OBSERVATION_SCHEMA_VERSION_V2_2
    category_vocab: tuple[str, ...] = ()
    category_oov_buckets: int = 0
    value_activation: str = "tanh"
    temporal_aggregator: str = "mean"
    # Ablation-arm feature masks (config, not spec — see ObservationFeatureMasks). Recorded here
    # so a checkpoint is self-describing about the observation content it was trained on; the
    # encode-time masks (LocalShowdownConfig.feature_masks) must be kept consistent with these.
    stats_block_enabled: bool = True
    exact_state_enabled: bool = True
    transition_token_budget: int = TRANSITION_TOKEN_COUNT
    # Physical transition-token REGION of the model's token sequence — the rows the
    # checkpoint is built for — as opposed to ``transition_token_budget`` (how many of
    # those rows the encoder fills). 0 is a sentinel meaning "the stamped schema's full
    # region" (resolved in __post_init__; schema-aware so v3's 64-row region resolves
    # correctly), which keeps every existing artifact and direct construction unchanged.
    # The region-trim converter (scripts/convert_region_trim.py) is the only writer of
    # smaller values; shrink-to-budget is the only safe direction.
    transition_token_count: int = 0
    # Tier-2 residual channel (#505). Dataclass default True: a NEW checkpoint under the
    # mask-on decision self-describes as trained with the channel live. from_dict defaults
    # the field FALSE for payloads that lack it: a pre-#505 checkpoint trained on
    # constant-zero residual slots must never resolve to mask-on (the #492 mismatch class;
    # same asymmetric-default pattern as value_activation).
    tier2_residuals: bool = True
    # Defender-side investment channel (v2.1 batch 2). Dataclass default False — unlike
    # tier2_residuals, NO current training run consumes the column; the default flips
    # only when v2.1 training adopts it. from_dict also defaults False (pre-investment
    # payloads carry no field and trained on a constant-zero column).
    tier2_investment: bool = False
    # v4 k0 feature pack, A2 ablation switch (the plan's k0+pack vs k0+pack+lastmove pair).
    # Dataclass default True — the pack is whole unless an arm deliberately ablates its
    # largest single surface. from_dict defaults True as well, and deliberately so: unlike
    # the tier2 latches there is no pre-existing checkpoint population to protect, because
    # the column only exists under v4 and no v4 checkpoint predates this field. Under every
    # earlier schema the switch is inert.
    feature_pack_last_move: bool = True
    # Belief-side consumer of the defender-side investment conclusions: whether a pin also
    # NARROWS the mon's candidate variants. Dataclass default False, and from_dict defaults
    # False as well — the strict latch, because this is the one mask whose "on" state
    # changes columns that exist in EVERY schema (candidate-set count 5, uncertainty 6, the
    # possible-* counts). Every checkpoint that predates it trained on un-narrowed beliefs,
    # so a missing field must resolve OFF exactly like tier2_residuals/tier2_investment.
    investment_belief_narrowing: bool = False
    # Belief-side consumer of the PROTOCOL-CERTAIN item facts (original held item retained
    # through a Knock Off / Trick; Choice Band ruled out by two different moves in one stay).
    # Same strict False latch and for the same reason as the line above — these move the
    # candidate-set count and uncertainty columns, which exist in every schema — but a
    # SEPARATE field, because the evidence class and the arm attribution both differ.
    item_belief_narrowing: bool = False
    # V2 self_moves observation switch (ObservationFeatureMasks.self_moves): our own Pokemon
    # tokens carry their movesets and PP. Same strict False latch as the two lines above (a
    # missing field resolves OFF: every existing checkpoint trained with those self-token
    # columns zero). to_dict emits the key ONLY when True, so every existing config's
    # serialization, and every model_config_sha256 pinned on it, is unchanged.
    self_moves: bool = False
    set_posterior_narrowing: bool = False
    # Dense potential-based reward-shaping provenance (canonical JSON of the
    # pokezero.shaping ShapingConfig the value targets were trained under, or None for an
    # unshaped head). Same latch pattern as tier2_residuals: from_dict resolves payloads
    # LACKING the field to None (unshaped) — every pre-shaping checkpoint trained on
    # terminal-only targets must never self-describe as shaped.
    reward_shaping: str | None = None

    @classmethod
    def compact_category(
        cls,
        *,
        category_vocab: Iterable[str],
        category_oov_buckets: int = DEFAULT_CATEGORY_OOV_BUCKETS,
        **kwargs: Any,
    ) -> "TransformerPolicyConfig":
        """Build a config whose category embedding is a direct string→row vocabulary.

        ``category_vocab`` is the sorted closed-universe token strings (row = index+1); strings
        outside it fold into ``category_oov_buckets`` reserved rows. The full embedding has
        ``1 + len(vocab) + oov_buckets`` rows (row 0 is padding). The encoder pre-converts
        strings to rows via the matching CategoryVocabulary, so the model embeds rows directly
        (no remap). Stored here for reproducibility + embedding-size validation.
        """
        tokens = tuple(sorted({str(value).strip().lower() for value in category_vocab if str(value).strip()}))
        size = 1 + len(tokens) + int(category_oov_buckets)
        return cls(
            categorical_vocab_size=size,
            category_vocab=tokens,
            category_oov_buckets=int(category_oov_buckets),
            **kwargs,
        )

    def __post_init__(self) -> None:
        if not self.value_head_hidden:
            # NORMALISE, do not merely accept. `0` is a documented input meaning "incumbent
            # head", but storing it as `0` while `from_dict` maps it to `None` makes a config
            # unequal to its own round trip -- and `_validate_initial_model_config` compares by
            # dataclass equality, so `--value-head-hidden 0` would save, resume, and die with
            # "initial_model config must match model_config except for policy_id". That is the
            # F7 trap reached from a supported value.
            object.__setattr__(self, "value_head_hidden", None)
        else:
            if int(self.value_head_hidden) < self.VALUE_HEAD_HIDDEN_MIN:
                raise ValueError(
                    f"value_head_hidden must be >= {self.VALUE_HEAD_HIDDEN_MIN} when set, got "
                    f"{self.value_head_hidden!r}. A width of 1 builds "
                    "Linear(d,1) -> GELU -> Linear(1,1) = c*GELU(w.x+b)+d, a scalar "
                    "reparameterisation of ONE linear functional -- it passes an activation "
                    "check while adding no capacity, so it would be a degenerate V1 arm "
                    "reported as a real one. Use 0 or None for the incumbent head."
                )
        raw_hidden_layers = self.value_head_hidden_layers
        if isinstance(raw_hidden_layers, (str, bytes)):
            raise ValueError("value_head_hidden_layers must be a sequence of integer widths, not text.")
        try:
            hidden_layers = tuple(int(width) for width in raw_hidden_layers)
        except TypeError as exc:
            raise ValueError("value_head_hidden_layers must be a sequence of integer widths.") from exc
        if self.value_head_hidden is not None and hidden_layers:
            raise ValueError(
                "value_head_hidden and value_head_hidden_layers are mutually exclusive. Use the scalar "
                "field for the legacy two-layer MLP or two widths for the registered three-layer arm."
            )
        if len(hidden_layers) not in (0, 2):
            raise ValueError(
                "value_head_hidden_layers must contain exactly two widths for the registered "
                "three-layer value-head arm."
            )
        if any(width < self.VALUE_HEAD_HIDDEN_MIN for width in hidden_layers):
            raise ValueError(
                f"each value_head_hidden_layers width must be >= {self.VALUE_HEAD_HIDDEN_MIN}, got "
                f"{hidden_layers!r}."
            )
        object.__setattr__(self, "value_head_hidden_layers", hidden_layers)
        # Normalize to an immutable tuple of strings so a frozen config stays hashable and
        # to_dict()/from_dict() round-trips regardless of whether a list or tuple was passed.
        object.__setattr__(self, "category_vocab", tuple(str(value) for value in self.category_vocab))
        if self.action_schema_version != ACTION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported action schema version: {self.action_schema_version!r}.")
        # Dual-schema window: v2 AND v2.1 checkpoints are both loadable — which encode an env
        # uses resolves FROM this stamped version (observation_spec_from_model_config through
        # the env_config_from_checkpoint_provenance latch). Loading a v2 checkpoint is NOT a
        # refusal case; v1/unversioned artifacts still die here with the pinned-tag message.
        if self.observation_schema_version not in SUPPORTED_OBSERVATION_SCHEMA_VERSIONS:
            if (
                self.observation_schema_version in LEGACY_OBSERVATION_SCHEMA_VERSIONS
                or self.observation_schema_version == UNVERSIONED_OBSERVATION_SCHEMA
                or not self.observation_schema_version
            ):
                raise ValueError(
                    f"This checkpoint was trained under observation spec "
                    f"{self.observation_schema_version or UNVERSIONED_OBSERVATION_SCHEMA!r}; "
                    f"this build encodes {', '.join(repr(v) for v in SUPPORTED_OBSERVATION_SCHEMA_VERSIONS)} "
                    "(window=1 + transition tokens + exact-state layer). "
                    "Old checkpoints cannot run under the new specs "
                    "— replay them from their pinned tag per docs/model_versioning.md."
                )
            raise ValueError(f"Unsupported observation schema version: {self.observation_schema_version!r}.")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive.")
        schema_spec = observation_spec_for_schema(self.observation_schema_version)
        transition_token_capacity = schema_spec.transition_token_count
        if self.transition_token_count == 0:
            # Sentinel: default to the stamped schema's full region. For a HISTORY-FREE schema
            # that region is empty, so the sentinel resolves to 0 and stays there — 0 is the
            # only valid width, not a missing value.
            object.__setattr__(self, "transition_token_count", transition_token_capacity)
        if transition_token_capacity == 0:
            # v4 and any successor that carries no transition region. Demanding >= 1 here made
            # the config unconstructible: the sentinel resolves to 0 and every explicit value
            # exceeds the capacity, so no v4 model could be built, trained, or loaded at all.
            if self.transition_token_count != 0:
                raise ValueError(
                    f"observation schema {self.observation_schema_version!r} carries no "
                    "transition region, so transition_token_count must be 0; got "
                    f"{self.transition_token_count}."
                )
        elif not 0 < self.transition_token_count <= transition_token_capacity:
            raise ValueError(
                "transition_token_count must be in "
                f"1..{transition_token_capacity} for observation schema "
                f"{self.observation_schema_version!r}."
            )
        if transition_token_capacity == 0:
            # A history-free schema has no region to budget. The dataclass default is the
            # legacy full-region constant, i.e. "unset", so resolve that to 0; but an
            # EXPLICIT non-zero budget is a real mistake — someone believing they configured a
            # history horizon on a contract that has none — and must not pass silently.
            if self.transition_token_budget == TRANSITION_TOKEN_COUNT:
                object.__setattr__(self, "transition_token_budget", 0)
            elif self.transition_token_budget != 0:
                raise ValueError(
                    f"observation schema {self.observation_schema_version!r} carries no "
                    "transition region, so transition_token_budget must be 0; got "
                    f"{self.transition_token_budget}. There is no history horizon to set."
                )
        if not 0 <= self.transition_token_budget <= self.transition_token_count:
            raise ValueError(
                "transition_token_budget must be in "
                f"0..{self.transition_token_count} (the model's transition region) — "
                "a budget above the physical region cannot have been trained."
            )
        # Region/token-count coherence: the transition region is the FINAL layout segment,
        # so the total token count is always the schema's fixed prefix plus the region. A
        # hand-edited payload that trims one without the other must fail loudly here.
        fixed_tokens = schema_spec.token_count - schema_spec.transition_token_count
        expected_token_count = fixed_tokens + self.transition_token_count
        if self.token_count is None:
            object.__setattr__(self, "token_count", expected_token_count)
        if self.token_count != expected_token_count:
            raise ValueError(
                f"token_count {self.token_count} does not equal the fixed prefix "
                f"({fixed_tokens}) + transition_token_count "
                f"({self.transition_token_count}); expected {expected_token_count}."
            )
        if self.categorical_vocab_size <= 1:
            raise ValueError("categorical_vocab_size must be greater than 1.")
        if self.token_type_vocab_size <= 1:
            raise ValueError("token_type_vocab_size must be greater than 1.")
        # Same resolution as `token_count` above, but a ONE-SIDED bound rather than an equality:
        # a width may be narrower than its schema census, never wider.
        #
        # The narrow population is specific and small -- the v2 119-numeric relic family
        # (`_MINIMUM_NUMERIC_CENSUS_BY_SCHEMA[v2] == 119` against a 121 census), numeric-only,
        # v2-only, arriving through `from_dict` with an explicit value. It is NOT region trimming
        # and NOT "projection": `scripts/convert_region_trim.py` writes only
        # `transition_token_count` and `token_count` and never touches a width, and the grouped
        # v3/v4 layouts demand EXACT widths at encode ("requires exactly 41 categorical columns").
        # An earlier revision of this comment claimed both, which argued the next maintainer out
        # of the upper bound below -- the very check that catches the bug this block exists to fix.
        #
        # `is None`, not a truthiness test: an explicit 0 must reach the positivity guard below
        # and raise, not be silently treated as unset. The sibling `transition_token_count` uses 0
        # as its unset sentinel, so the wrong idiom here is a live hazard, not a hypothetical.
        if self.categorical_feature_count is None:
            object.__setattr__(
                self, "categorical_feature_count", schema_spec.categorical_feature_count
            )
        if self.numeric_feature_count is None:
            object.__setattr__(
                self, "numeric_feature_count", schema_spec.numeric_feature_count
            )
        if self.categorical_feature_count <= 0:
            raise ValueError("categorical_feature_count must be positive.")
        if self.numeric_feature_count <= 0:
            raise ValueError("numeric_feature_count must be positive.")
        if self.categorical_feature_count > schema_spec.categorical_feature_count:
            raise ValueError(
                f"categorical_feature_count {self.categorical_feature_count} exceeds the "
                f"{self.observation_schema_version} census "
                f"({schema_spec.categorical_feature_count}); a config cannot carry more columns "
                "than its schema defines."
            )
        if self.numeric_feature_count > schema_spec.numeric_feature_count:
            raise ValueError(
                f"numeric_feature_count {self.numeric_feature_count} exceeds the "
                f"{self.observation_schema_version} census "
                f"({schema_spec.numeric_feature_count}); a config cannot carry more columns "
                "than its schema defines."
            )
        if self.token_count <= ACTION_CANDIDATE_TOKEN_OFFSET + ACTION_COUNT:
            raise ValueError("token_count must include action-candidate tokens.")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")
        if self.transformer_layers < 0:
            raise ValueError("transformer_layers must be non-negative.")
        if self.attention_heads <= 0:
            raise ValueError("attention_heads must be positive.")
        if self.embedding_dim % self.attention_heads != 0:
            raise ValueError("embedding_dim must be divisible by attention_heads.")
        if self.feedforward_dim <= 0:
            raise ValueError("feedforward_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.value_activation not in {"linear", "tanh"}:
            raise ValueError("value_activation must be 'linear' or 'tanh'.")
        if self.temporal_aggregator not in {"mean", "gru"}:
            raise ValueError("temporal_aggregator must be 'mean' or 'gru'.")
        # The legacy hash-bucket embedding is retired: a compact category vocabulary is
        # required. Build configs via TransformerPolicyConfig.compact_category(...).
        if not self.category_vocab:
            raise ValueError("category_vocab is required; build configs with compact_category(...).")
        if self.category_oov_buckets < 1:
            raise ValueError("category_oov_buckets must be >= 1 when category_vocab is set.")
        tokens = self.category_vocab
        if any(not str(token).strip() for token in tokens):
            raise ValueError("category_vocab tokens must be non-empty.")
        if any(earlier >= later for earlier, later in zip(tokens, tokens[1:])):
            raise ValueError("category_vocab must be sorted and unique (normalized).")
        expected = 1 + len(tokens) + self.category_oov_buckets
        if self.categorical_vocab_size != expected:
            raise ValueError(
                "categorical_vocab_size must equal 1 + len(category_vocab) + category_oov_buckets."
            )
        if self.reward_shaping is not None:
            # Normalize to canonical JSON so config equality (resume validation) and the
            # cache-vs-checkpoint cross-check compare content, not formatting.
            object.__setattr__(
                self, "reward_shaping", _require_shaping_json(self.reward_shaping, field="reward_shaping")
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Emitted only when on: configs (and their pinned sha256s) predating the switch are
        # byte-identical, and from_dict resolves the absent key to False.
        if not payload["self_moves"]:
            del payload["self_moves"]
        if not self.set_posterior_narrowing:
            payload.pop('set_posterior_narrowing')
        return payload

    @property
    def value_head_layer_widths(self) -> tuple[int, ...]:
        """The hidden-layer widths in the concrete value-head architecture."""
        if self.value_head_hidden is not None:
            return (int(self.value_head_hidden),)
        return self.value_head_hidden_layers

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TransformerPolicyConfig":
        # Feature-width defaults are keyed on the PAYLOAD's stamped observation schema, never
        # the build's current default: a v2 payload that omitted its widths must resolve to
        # the v2 census (121), not silently inherit the v2.1 one (140). Real checkpoints
        # serialize widths explicitly (asdict), so this only guards hand-written payloads.
        payload_schema = _str_field(
            payload, "observation_schema_version", UNVERSIONED_OBSERVATION_SCHEMA
        )
        default_spec = REPLAY_OBSERVATION_SPECS_BY_SCHEMA.get(
            payload_schema, DEFAULT_REPLAY_OBSERVATION_SPEC
        )
        return cls(
            policy_id=_str_field(payload, "policy_id", "entity-transformer"),
            window_size=_int_field(payload, "window_size", 1),
            categorical_vocab_size=_int_field(payload, "categorical_vocab_size", 2),
            token_type_vocab_size=_int_field(payload, "token_type_vocab_size", DEFAULT_TOKEN_TYPE_VOCAB_SIZE),
            categorical_feature_count=_int_field(
                payload,
                "categorical_feature_count",
                default_spec.categorical_feature_count,
            ),
            numeric_feature_count=_int_field(
                payload,
                "numeric_feature_count",
                default_spec.numeric_feature_count,
            ),
            token_count=_int_field(payload, "token_count", default_spec.token_count),
            embedding_dim=_int_field(payload, "embedding_dim", 128),
            # WITHOUT THIS LINE a widened-head checkpoint reloads as an incumbent head with
            # random weights, and the tolerant load path below turns what `main` reports as a
            # loud "Missing key(s) value_head.weight" into SILENCE. Review caught exactly that:
            # train V1 for a day, reload to score it, measure an untrained head, conclude
            # "widening does not help". `to_dict` is asdict so the field was always written;
            # `from_dict` is field-by-field and dropped it.
            value_head_hidden=(
                None if payload.get("value_head_hidden") in (None, 0)
                else _int_field(payload, "value_head_hidden", 0)),
            value_head_hidden_layers=_int_tuple_field(payload, "value_head_hidden_layers", ()),
            transformer_layers=_int_field(payload, "transformer_layers", 2),
            attention_heads=_int_field(payload, "attention_heads", 4),
            feedforward_dim=_int_field(payload, "feedforward_dim", 256),
            dropout=_float_field(payload, "dropout", 0.1),
            action_schema_version=_str_field(payload, "action_schema_version", ACTION_SCHEMA_VERSION),
            # One-way-door posture: a checkpoint payload MISSING the observation schema version
            # is an unknown/legacy artifact and must refuse — never "assume current spec".
            observation_schema_version=payload_schema,
            category_vocab=tuple(str(value) for value in (payload.get("category_vocab") or ())),
            category_oov_buckets=_int_field(payload, "category_oov_buckets", 0),
            # Historical checkpoints were trained with an unbounded linear value head. Keep that
            # behavior when loading configs that predate the explicit value activation field.
            value_activation=_str_field(payload, "value_activation", "linear"),
            temporal_aggregator=_str_field(payload, "temporal_aggregator", "mean"),
            stats_block_enabled=bool(payload.get("stats_block_enabled", True)),
            exact_state_enabled=bool(payload.get("exact_state_enabled", True)),
            transition_token_budget=_int_field(
                payload,
                "transition_token_budget",
                default_spec.transition_token_count,
            ),
            # Same schema-aware default as the budget: payloads that predate the region
            # field (every artifact before the region-trim converter) resolve to their
            # schema's full region and parse unchanged.
            transition_token_count=_int_field(
                payload,
                "transition_token_count",
                default_spec.transition_token_count,
            ),
            # Provenance latch: checkpoints saved before the Tier-2 channel existed carry no
            # field and were trained on constant-zero slots -> resolve to mask-off, never the
            # dataclass default.
            tier2_residuals=bool(payload.get("tier2_residuals", False)),
            tier2_investment=bool(payload.get("tier2_investment", False)),
            # v4-only switch: no checkpoint predating it can have the column, so the
            # dataclass default (pack whole) is the right resolution for a missing field.
            feature_pack_last_move=bool(payload.get("feature_pack_last_move", True)),
            # Belief-narrowing latch: absent means a checkpoint trained on un-narrowed
            # candidate sets, which is every checkpoint predating the switch.
            investment_belief_narrowing=bool(payload.get("investment_belief_narrowing", False)),
            # Item-certainty latch: absent means a checkpoint trained on candidate sets that
            # discarded the original item after a mutation and never ruled out Choice Band.
            item_belief_narrowing=bool(payload.get("item_belief_narrowing", False)),
            # Self-moves latch: absent means a checkpoint trained with zero self-token move/PP
            # columns (every checkpoint predating the switch).
            self_moves=bool(payload.get("self_moves", False)),
            set_posterior_narrowing=bool(payload.get("set_posterior_narrowing", False)),
            # Shaping latch: payloads lacking the field are pre-shaping checkpoints trained
            # on terminal-only value targets -> always resolve to unshaped.
            reward_shaping=(str(payload["reward_shaping"]) if payload.get("reward_shaping") else None),
        )


def neural_policy_schema_version_for_model_config(config: TransformerPolicyConfig) -> str:
    """Return the checkpoint schema that can represent ``config`` without old-reader drift."""
    if config.value_head_hidden_layers:
        return NEURAL_POLICY_VALUE_HEAD_LADDER_SCHEMA_VERSION
    return NEURAL_POLICY_SCHEMA_VERSION


def is_supported_neural_policy_schema_version(value: Any) -> bool:
    return value in SUPPORTED_NEURAL_POLICY_SCHEMA_VERSIONS


@dataclass(frozen=True)
class TransformerTrainingConfig:
    batch_size: int = 64
    epochs: int = 1
    learning_rate: float = 3e-4
    learning_rate_schedule: str = CONSTANT_LEARNING_RATE_SCHEDULE
    learning_rate_schedule_total_games: int | None = None
    learning_rate_progress_start: float = 0.0
    learning_rate_progress_end: float = 0.0
    learning_rate_warmup_progress: float = 0.0
    # WARM-RESUME ramp (distinct from the cold-start warmup above; see
    # learning_rate_for_progress). All three or none.
    learning_rate_resume_warmup_start_progress: "float | None" = None
    learning_rate_resume_warmup_end_progress: "float | None" = None
    learning_rate_resume_warmup_start_lr: "float | None" = None
    weight_decay: float = 0.0
    window_size: int = 1
    discount: float = 1.0
    capped_terminal_value: float = 0.0
    hp_delta_return_weight: float = 0.0
    faint_delta_return_weight: float = 0.0
    turn_penalty_after: int | None = None
    turn_penalty: float = 0.0
    value_loss_weight: float = 0.25
    search_policy_loss_weight: float = 0.0
    search_value_mix_weight: float = 0.0
    value_clip_range: float | None = None
    value_ranking_loss_weight: float = 0.0
    value_ranking_margin: float = 0.0
    opponent_action_loss_weight: float = 0.1
    switch_action_loss_weight: float = 1.0
    action_family_loss_weight: float = 0.0
    switch_target_loss_weight: float = 0.0
    max_batches: int | None = None
    device: str | None = None
    # Training objective: "behavior-cloning" (supervised cross-entropy to the chosen action),
    # "reward-weighted" (same CE, but only positive-return examples contribute to the policy
    # term), or "ppo" (clipped policy-gradient using recorded behavior-policy probabilities
    # and the value head as a baseline). "value-only" optimizes only return prediction and is
    # intended for value-head calibration/fine-tuning. PPO is the self-play RL operator.
    objective: str = "behavior-cloning"
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.0
    normalize_advantage: bool = True
    ppo_target_mode: str = "returns"
    gae_lambda: float = 0.95
    # Optional global gradient-norm clip (torch.nn.utils.clip_grad_norm_) applied before each
    # optimizer step. None disables clipping (legacy behavior). The MIT thesis recipe uses 0.5430.
    max_grad_norm: float | None = None
    # Mixed-precision autocast for the forward/loss compute (WS-A1). None = fp32 (legacy,
    # default). "bf16" wraps forward+loss in torch.autocast(bfloat16) while master weights,
    # gradients, and optimizer state stay fp32 — bf16's fp32-range exponent needs no
    # GradScaler. backward()/clip/step run outside autocast in fp32.
    amp: str | None = None
    # Used by the distributed trainer to make rank-local dropout streams explicit.
    # It is harmless on the legacy single-device path, whose initialization behavior
    # remains unchanged unless a caller chooses to seed torch themselves.
    random_seed: int = 0
    freeze_non_value_parameters: bool = False
    # Value-only ladder mode: permit gradients through the trunk while freezing every policy
    # prediction head.  ``freeze_non_value_parameters`` is the stricter frozen-trunk arm;
    # this flag is the finetuned-trunk arm.  The two modes preserve the policy exactly while
    # making their differing representation updates explicit in checkpoint provenance.
    freeze_policy_heads: bool = False
    # Dense potential-based reward shaping applied to returns/GAE targets (canonical JSON of a
    # pokezero.shaping ShapingConfig, or None for unshaped). Stored as a JSON string so
    # checkpoint payload round-trips through TransformerTrainingConfig(**payload) unchanged.
    # The shaping gamma is `discount`.
    shaping_weights: str | None = None
    # Stream+collate the training caches once (epoch 1) and replay the retained batch list for
    # the remaining epochs instead of re-reading and re-collating per epoch. Batch iteration is
    # deterministic file-order streaming (no shuffle), so every epoch already sees the identical
    # batch sequence — replay feeds the model the same tensors in the same order and changes no
    # training numerics. It also freezes the epoch-1 dataset view: a cache shard that appears
    # mid-train can no longer leak into later epochs. Costs one collated copy of the window in
    # trainer RAM. Not yet composed with auxiliary refutation caches (capped-interleave
    # per-epoch determinism is unproven), so that combination fails closed.
    batch_replay: bool = False

    def __post_init__(self) -> None:
        if (not math.isfinite(self.search_policy_loss_weight) or self.search_policy_loss_weight < 0
                or not math.isfinite(self.search_value_mix_weight) or not 0 <= self.search_value_mix_weight <= 1):
            raise ValueError("search loss weight must be finite/nonnegative and value mix in [0, 1]")
        if (self.search_policy_loss_weight or self.search_value_mix_weight) and self.objective != "ppo":
            raise ValueError("search label losses require objective='ppo'")
        if self.objective not in ("behavior-cloning", "reward-weighted", "ppo", "value-only"):
            raise ValueError("objective must be 'behavior-cloning', 'reward-weighted', 'ppo', or 'value-only'.")
        if self.ppo_target_mode not in {"returns", "gae"}:
            raise ValueError("ppo_target_mode must be 'returns' or 'gae'.")
        # 'value-only' joins 'ppo' here because ppo_target_mode is also a property of the
        # DATA, not only of the loss: it is stamped into the training cache's dataset config
        # and the reader rejects any mismatch. A value-only fine-tune reads caches collected
        # by a PPO run, so it has to be able to name the mode those caches were collected
        # with. It does not consume GAE targets -- but that is TRUE ONLY BECAUSE
        # `_value_targets` is gated on the objective. An earlier revision of this comment
        # asserted the invariant while the gate did not exist: `_value_targets` took no
        # objective and preferred `ppo_value_targets` wherever the mask was set, so widening
        # this guard silently let a value-only fine-tune train toward GAE bootstrap targets
        # while `evaluate_value_calibration` selected the epoch on `returns`. If you remove
        # that gate, this comment becomes false again and nothing else will catch it.
        if self.objective not in ("ppo", "value-only") and self.ppo_target_mode != "returns":
            raise ValueError("ppo_target_mode='gae' requires objective='ppo' or 'value-only'.")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be between 0 and 1.")
        if self.objective == "value-only" and not (
            self.freeze_non_value_parameters or self.freeze_policy_heads
        ):
            raise ValueError(
                "objective='value-only' requires freeze_non_value_parameters=True (frozen trunk) "
                "or freeze_policy_heads=True (finetuned trunk)."
            )
        if self.freeze_non_value_parameters and self.objective != "value-only":
            raise ValueError("freeze_non_value_parameters requires objective='value-only'.")
        if self.freeze_policy_heads and self.objective != "value-only":
            raise ValueError("freeze_policy_heads requires objective='value-only'.")
        if self.clip_epsilon <= 0.0:
            raise ValueError("clip_epsilon must be positive.")
        if self.entropy_coef < 0.0:
            raise ValueError("entropy_coef must be non-negative.")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive when set.")
        if self.amp is not None and self.amp not in ("bf16",):
            raise ValueError("amp must be None or 'bf16'.")
        if not isinstance(self.random_seed, int):
            raise ValueError("random_seed must be an integer.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.learning_rate_schedule not in LEARNING_RATE_SCHEDULES:
            raise ValueError(f"learning_rate_schedule must be one of: {', '.join(LEARNING_RATE_SCHEDULES)}.")
        if self.learning_rate_schedule_total_games is not None and self.learning_rate_schedule_total_games <= 0:
            raise ValueError("learning_rate_schedule_total_games must be positive when set.")
        resume_triple = (
            self.learning_rate_resume_warmup_start_progress,
            self.learning_rate_resume_warmup_end_progress,
            self.learning_rate_resume_warmup_start_lr,
        )
        if any(v is not None for v in resume_triple):
            # The two most likely OPERATOR TYPOS, moved to config time: a partly-specified
            # triple, and cold+warm together. Deliberately a subset -- a malformed WINDOW
            # (backwards, empty, out-of-range progress, non-positive start rate) still fails at
            # the top of epoch 1, in learning_rate_for_progress. That is fail-late, never
            # fail-silent, so the cost is a cluster round-trip rather than a wrong rate.
            if any(v is None for v in resume_triple):
                raise ValueError(
                    "learning_rate_resume_warmup_start_progress, "
                    "learning_rate_resume_warmup_end_progress and "
                    "learning_rate_resume_warmup_start_lr must be set together."
                )
            if self.learning_rate_warmup_progress > 0.0:
                raise ValueError(
                    "learning_rate_warmup_progress (cold start) and the "
                    "learning_rate_resume_warmup_* triple (warm resume) are mutually exclusive."
                )
        if not math.isfinite(self.learning_rate_progress_start):
            raise ValueError("learning_rate_progress_start must be finite.")
        if not math.isfinite(self.learning_rate_progress_end):
            raise ValueError("learning_rate_progress_end must be finite.")
        if not 0.0 <= self.learning_rate_progress_start <= 1.0:
            raise ValueError("learning_rate_progress_start must be between 0 and 1.")
        if not 0.0 <= self.learning_rate_progress_end <= 1.0:
            raise ValueError("learning_rate_progress_end must be between 0 and 1.")
        if self.learning_rate_progress_end < self.learning_rate_progress_start:
            raise ValueError("learning_rate_progress_end must be greater than or equal to learning_rate_progress_start.")
        if not math.isfinite(self.learning_rate_warmup_progress):
            raise ValueError("learning_rate_warmup_progress must be finite.")
        if not 0.0 <= self.learning_rate_warmup_progress <= 1.0:
            raise ValueError("learning_rate_warmup_progress must be between 0 and 1.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive.")
        if not 0.0 <= self.discount <= 1.0:
            raise ValueError("discount must be between 0 and 1.")
        if not -1.0 <= self.capped_terminal_value <= 0.0:
            raise ValueError("capped_terminal_value must be between -1 and 0.")
        if self.hp_delta_return_weight < 0.0:
            raise ValueError("hp_delta_return_weight must be non-negative.")
        if self.faint_delta_return_weight < 0.0:
            raise ValueError("faint_delta_return_weight must be non-negative.")
        if self.turn_penalty_after is not None and self.turn_penalty_after < 0:
            raise ValueError("turn_penalty_after must be non-negative when set.")
        if self.turn_penalty < 0.0:
            raise ValueError("turn_penalty must be non-negative.")
        if self.turn_penalty > 0.0 and self.turn_penalty_after is None:
            raise ValueError("turn_penalty_after must be set when turn_penalty is positive.")
        if self.value_loss_weight < 0.0:
            raise ValueError("value_loss_weight must be non-negative.")
        if self.value_clip_range is not None and self.value_clip_range <= 0.0:
            raise ValueError("value_clip_range must be positive when set.")
        if self.value_ranking_loss_weight < 0.0:
            raise ValueError("value_ranking_loss_weight must be non-negative.")
        if self.value_ranking_margin < 0.0:
            raise ValueError("value_ranking_margin must be non-negative.")
        if self.opponent_action_loss_weight < 0.0:
            raise ValueError("opponent_action_loss_weight must be non-negative.")
        if self.switch_action_loss_weight <= 0.0:
            raise ValueError("switch_action_loss_weight must be positive.")
        if self.action_family_loss_weight < 0.0:
            raise ValueError("action_family_loss_weight must be non-negative.")
        if self.switch_target_loss_weight < 0.0:
            raise ValueError("switch_target_loss_weight must be non-negative.")
        if self.max_batches is not None and self.max_batches <= 0:
            raise ValueError("max_batches must be positive when set.")
        if self.shaping_weights is not None:
            object.__setattr__(
                self, "shaping_weights", _require_shaping_json(self.shaping_weights, field="shaping_weights")
            )

    def resolved_shaping_config(self):
        """The parsed ShapingConfig these targets are shaped under (None = unshaped)."""
        if self.shaping_weights is None:
            return None
        from .shaping import ShapingConfig

        return ShapingConfig.from_json(self.shaping_weights)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Legacy checkpoint/config bytes do not gain fields for a disabled feature.
        for name in ("search_policy_loss_weight", "search_value_mix_weight"):
            if payload[name] == 0.0:
                del payload[name]
        return payload


@dataclass(frozen=True)
class TransformerEpochMetrics:
    epoch: int
    examples: int
    loss: float
    policy_loss: float
    policy_accuracy: float
    learning_rate: float | None = None
    value_loss: float | None = None
    value_ranking_loss: float | None = None
    value_ranking_pairs: int | None = None
    opponent_loss: float | None = None
    opponent_accuracy: float | None = None
    action_family_loss: float | None = None
    action_family_accuracy: float | None = None
    switch_target_loss: float | None = None
    switch_target_accuracy: float | None = None
    ppo_valid_examples: int | None = None
    ppo_valid_fraction: float | None = None
    ppo_advantage_mean: float | None = None
    ppo_advantage_std: float | None = None
    ppo_ratio_mean: float | None = None
    ppo_approx_kl: float | None = None
    ppo_kl_outliers: int | None = None
    value_explained_variance: float | None = None
    ppo_clip_fraction: float | None = None
    ppo_value_clip_eligible_examples: int | None = None
    ppo_value_clip_fraction: float | None = None
    ppo_entropy: float | None = None
    # Observed after backward and before the optional global clip. A configured clip ceiling is
    # not evidence of the gradient that was actually present.
    gradient_norm_pre_clip_mean: float | None = None
    gradient_norm_pre_clip_max: float | None = None
    gradient_norm_samples: int | None = None
    gradient_clipped_fraction: float | None = None
    batches: int | None = None
    elapsed_seconds: float | None = None
    batch_load_elapsed_seconds: float | None = None
    tensorize_elapsed_seconds: float | None = None
    model_forward_elapsed_seconds: float | None = None
    loss_elapsed_seconds: float | None = None
    backward_elapsed_seconds: float | None = None
    optimizer_step_elapsed_seconds: float | None = None
    average_batch_elapsed_seconds: float | None = None
    examples_per_second: float | None = None

    search_policy_loss: float | None = None
    search_policy_weight_sum: float | None = None
    search_policy_examples: int | None = None
    search_value_examples: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for name in ("search_policy_loss", "search_policy_weight_sum", "search_policy_examples", "search_value_examples"):
            if payload[name] is None:
                del payload[name]
        return payload


@dataclass(frozen=True)
class ValueCalibrationTransform:
    scale: float = 1.0
    bias: float = 0.0
    clip_min: float = -1.0
    clip_max: float = 1.0
    method: str = "affine"
    points: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.method not in {"affine", "isotonic"}:
            raise ValueError("method must be 'affine' or 'isotonic'.")
        if self.clip_min >= self.clip_max:
            raise ValueError("clip_min must be less than clip_max.")
        points = tuple((float(raw), float(calibrated)) for raw, calibrated in self.points)
        object.__setattr__(self, "points", points)
        if self.method == "isotonic":
            if not points:
                raise ValueError("isotonic value calibration requires at least one point.")
            for (left_raw, left_value), (right_raw, right_value) in zip(points, points[1:], strict=False):
                if right_raw <= left_raw:
                    raise ValueError("isotonic calibration points must have strictly increasing raw values.")
                if right_value < left_value:
                    raise ValueError("isotonic calibration points must have non-decreasing calibrated values.")

    def apply(self, value: float) -> float:
        if self.method == "isotonic":
            calibrated = self._apply_isotonic(float(value))
        else:
            calibrated = (self.scale * float(value)) + self.bias
        return min(self.clip_max, max(self.clip_min, calibrated))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "method": self.method,
            "scale": float(self.scale),
            "bias": float(self.bias),
            "clip_min": float(self.clip_min),
            "clip_max": float(self.clip_max),
        }
        if self.method == "isotonic":
            payload["points"] = [[float(raw), float(calibrated)] for raw, calibrated in self.points]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ValueCalibrationTransform":
        method = str(payload.get("method", "affine"))
        return cls(
            scale=float(payload.get("scale", 1.0)),
            bias=float(payload.get("bias", 0.0)),
            clip_min=float(payload.get("clip_min", -1.0)),
            clip_max=float(payload.get("clip_max", 1.0)),
            method=method,
            points=tuple(tuple(point) for point in payload.get("points", ())),
        )

    def _apply_isotonic(self, value: float) -> float:
        if len(self.points) == 1:
            return self.points[0][1]
        first_raw, first_value = self.points[0]
        if value <= first_raw:
            return first_value
        last_raw, last_value = self.points[-1]
        if value >= last_raw:
            return last_value
        for (left_raw, left_value), (right_raw, right_value) in zip(self.points, self.points[1:], strict=True):
            if value <= right_raw:
                ratio = (value - left_raw) / (right_raw - left_raw)
                return left_value + (ratio * (right_value - left_value))
        return last_value


@dataclass(frozen=True)
class TransformerTrainingResult:
    model_config: TransformerPolicyConfig
    training_config: TransformerTrainingConfig
    epochs: tuple[TransformerEpochMetrics, ...]
    value_calibration_transform: ValueCalibrationTransform | None = None
    # Belief-system provenance: the candidate-set source_hash the training rollouts were encoded
    # with (None = source disabled, mixed provenance, or a pre-provenance checkpoint). Evaluators
    # should match observation conditions to this or expect degraded value reads.
    belief_set_source_hash: str | None = None
    # Immutable source lineage for a checkpoint saved by the value-calibration command. A
    # leaf-only evaluator must prove that it is a calibrated copy of the policy checkpoint,
    # not merely another model with a coincidentally compatible schema.
    value_calibration_source_checkpoint_sha256: str | None = None

    @property
    def final_metrics(self) -> TransformerEpochMetrics:
        return self.epochs[-1]


@dataclass(frozen=True)
class TransformerPolicyOutput:
    policy_logits: Any
    value: Any
    opponent_action_logits: Any


def torch_available() -> bool:
    return torch is not None and nn is not None


@dataclass(frozen=True)
class DistributedTrainingContext:
    """One-process view of an optional single-node DDP train job.

    The normal CLI remains a one-process trainer. ``torchrun`` supplies these
    environment variables only for the opt-in multi-GPU path, so the same
    train command remains the public interface for both modes.
    """

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str | None = None

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def to_dict(self, *, base_seed: int) -> dict[str, int | str | bool | None]:
        return {
            "enabled": self.enabled,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "backend": self.backend,
            "base_seed": base_seed,
            "rank_seed": base_seed + self.rank,
        }


def initialize_distributed_training(device: str | Any | None = None) -> DistributedTrainingContext:
    """Initialize DDP from ``torchrun`` environment when ``WORLD_SIZE > 1``.

    A CUDA rank is bound before NCCL initialization so each process owns exactly
    one visible device. CPU/Gloo support is retained for the parity unit test.
    """

    torch_module = require_torch()
    raw_world_size = os.environ.get("WORLD_SIZE")
    if raw_world_size in (None, "", "1"):
        return DistributedTrainingContext()
    try:
        world_size = int(raw_world_size)
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Distributed training requires valid RANK, WORLD_SIZE, and LOCAL_RANK from torchrun.") from exc
    if world_size <= 1 or not 0 <= rank < world_size or local_rank < 0:
        raise RuntimeError("Distributed training received invalid torchrun rank environment values.")
    resolved_device = torch_module.device(resolve_torch_device(device))
    if resolved_device.type == "cuda":
        torch_module.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    distributed = torch_module.distributed
    if not distributed.is_available():
        raise RuntimeError("This PyTorch build does not include torch.distributed support required for multi-GPU training.")
    if not distributed.is_initialized():
        distributed.init_process_group(backend=backend)
    actual_rank = int(distributed.get_rank())
    actual_world_size = int(distributed.get_world_size())
    if actual_rank != rank or actual_world_size != world_size:
        raise RuntimeError("Initialized process group disagrees with torchrun rank environment values.")
    return DistributedTrainingContext(rank=rank, world_size=world_size, local_rank=local_rank, backend=backend)


def distributed_training_context() -> DistributedTrainingContext:
    """Return the already-initialized DDP view, or the single-process default."""

    torch_module = require_torch()
    distributed = torch_module.distributed
    if not distributed.is_available() or not distributed.is_initialized():
        return DistributedTrainingContext()
    return DistributedTrainingContext(
        rank=int(distributed.get_rank()),
        world_size=int(distributed.get_world_size()),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        backend=str(distributed.get_backend()),
    )


def _distributed_barrier(context: DistributedTrainingContext) -> None:
    if context.enabled:
        require_torch().distributed.barrier()


def _distributed_callback_continue(
    context: DistributedTrainingContext, continue_training: bool, *, device: Any
) -> bool:
    """Broadcast rank zero's epoch-callback stop decision to every DDP rank.

    Value selection evaluates only on rank zero.  A local ``False`` callback
    result therefore needs an explicit broadcast: otherwise rank zero would
    leave the epoch loop while its peers entered another DDP step and deadlock.
    """

    if not context.enabled:
        return continue_training
    torch_module = require_torch()
    decision = torch_module.tensor(
        1 if continue_training else 0, dtype=torch_module.int64, device=device
    )
    torch_module.distributed.broadcast(decision, src=0)
    return bool(decision.item())


def _distributed_reduce_sum(context: DistributedTrainingContext, value: Any) -> Any:
    """All-reduce a detached scalar as fp32 without adding collectives to autograd."""

    torch_module = require_torch()
    if not context.enabled:
        return value.detach().float()
    reduced = value.detach().float().clone()
    torch_module.distributed.all_reduce(reduced, op=torch_module.distributed.ReduceOp.SUM)
    return reduced


def _distributed_reduce_max(context: DistributedTrainingContext, value: float, *, device: Any) -> float:
    torch_module = require_torch()
    tensor = torch_module.tensor(float(value), dtype=torch_module.float64, device=device)
    if context.enabled:
        torch_module.distributed.all_reduce(tensor, op=torch_module.distributed.ReduceOp.MAX)
    return float(tensor.item())


def _positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer when set.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer when set.")
    return value


def _apply_torch_thread_env(torch_module: Any) -> None:
    global _TORCH_THREAD_ENV_APPLIED
    if _TORCH_THREAD_ENV_APPLIED:
        return

    num_threads = _positive_int_env(TORCH_NUM_THREADS_ENV)
    num_interop_threads = _positive_int_env(TORCH_NUM_INTEROP_THREADS_ENV)
    # PyTorch only allows the inter-op thread pool to be configured before parallel work
    # starts. These env vars are therefore a process-start contract: set them before the
    # first neural entry point calls require_torch().
    if num_threads is not None:
        torch_module.set_num_threads(num_threads)
    if num_interop_threads is not None:
        try:
            torch_module.set_num_interop_threads(num_interop_threads)
        except RuntimeError as exc:
            raise RuntimeError(
                f"{TORCH_NUM_INTEROP_THREADS_ENV} must be applied before torch inter-op parallel work starts."
            ) from exc
    _TORCH_THREAD_ENV_APPLIED = True


def require_torch() -> Any:
    if torch is None or nn is None:
        raise TorchUnavailableError(NEURAL_INSTALL_MESSAGE)
    _apply_torch_thread_env(torch)
    return torch


if nn is not None:  # pragma: no cover - optional dependency path.

    class EntityTokenTransformerPolicy(nn.Module):  # type: ignore[misc]
        """Small transformer over history-token observations with action-token logits."""

        def __init__(self, config: TransformerPolicyConfig) -> None:
            super().__init__()
            self.config = config
            self.category_embedding = nn.Embedding(config.categorical_vocab_size, config.embedding_dim, padding_idx=0)
            self.token_type_embedding = nn.Embedding(config.token_type_vocab_size, config.embedding_dim)
            self.history_position_embedding = nn.Embedding(config.window_size, config.embedding_dim)
            self.numeric_projection = nn.Linear(config.numeric_feature_count, config.embedding_dim)
            if config.transformer_layers > 0:
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=config.embedding_dim,
                    nhead=config.attention_heads,
                    dim_feedforward=config.feedforward_dim,
                    dropout=config.dropout,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.transformer_layers)
                policy_input_dim = config.embedding_dim
            else:
                self.encoder = None
                # Zero-layer CPU mode has no attention path to mix board context into action tokens.
                # Score each candidate from its own token features plus the pooled position.
                policy_input_dim = config.embedding_dim * 2
            self.temporal_gru = (
                nn.GRU(config.embedding_dim, config.embedding_dim, batch_first=True)
                if config.temporal_aggregator == "gru"
                else None
            )
            self.policy_head = nn.Linear(policy_input_dim, 1)
            value_head_widths = config.value_head_layer_widths
            if not value_head_widths:
                self.value_head = nn.Linear(config.embedding_dim, 1)
            else:
                value_head_layers: list[Any] = []
                value_head_input = config.embedding_dim
                for width in value_head_widths:
                    value_head_layers.extend((nn.Linear(value_head_input, width), nn.GELU()))
                    value_head_input = width
                value_head_layers.append(nn.Linear(value_head_input, 1))
                self.value_head = nn.Sequential(*value_head_layers)
            self.opponent_action_head = nn.Linear(config.embedding_dim, ACTION_COUNT)
            # The observation already stores compact embedding rows (the encoder converts token
            # strings to rows via the matching CategoryVocabulary), so the embedding is indexed
            # directly — no in-model hash→row remap.

        def forward(
            self,
            *,
            categorical_ids: Any | None = None,
            numeric_features: Any | None = None,
            token_type_ids: Any | None = None,
            attention_mask: Any | None = None,
            history_mask: Any,
            row_categorical_ids: Any | None = None,
            row_numeric_features: Any | None = None,
            row_token_type_ids: Any | None = None,
            row_attention_mask: Any | None = None,
            window_row_indices: Any | None = None,
        ) -> TransformerPolicyOutput:
            if window_row_indices is None:
                if (
                    categorical_ids is None
                    or numeric_features is None
                    or token_type_ids is None
                    or attention_mask is None
                ):
                    raise ValueError("expanded observation tensors are required when window_row_indices is absent.")
                _validate_tensor_shapes(categorical_ids, numeric_features, token_type_ids, attention_mask, history_mask, self.config)
                batch_size, window_size, token_count, _ = categorical_ids.shape
                x = self._embed_expanded_inputs(
                    categorical_ids=categorical_ids,
                    numeric_features=numeric_features,
                    token_type_ids=token_type_ids,
                )
                resolved_attention_mask = attention_mask
            else:
                if (
                    row_categorical_ids is None
                    or row_numeric_features is None
                    or row_token_type_ids is None
                    or row_attention_mask is None
                ):
                    raise ValueError("row observation tensors are required when window_row_indices is set.")
                _validate_row_indexed_tensor_shapes(
                    row_categorical_ids,
                    row_numeric_features,
                    row_token_type_ids,
                    row_attention_mask,
                    window_row_indices,
                    history_mask,
                    self.config,
                )
                if self.encoder is None and self.temporal_gru is None:
                    return self._forward_zero_layer_row_indexed(
                        row_categorical_ids=row_categorical_ids,
                        row_numeric_features=row_numeric_features,
                        row_token_type_ids=row_token_type_ids,
                        row_attention_mask=row_attention_mask,
                        window_row_indices=window_row_indices,
                        history_mask=history_mask,
                    )
                batch_size, window_size = history_mask.shape
                token_count = self.config.token_count
                row_embeddings = self._embed_expanded_inputs(
                    categorical_ids=row_categorical_ids.unsqueeze(1),
                    numeric_features=row_numeric_features.unsqueeze(1),
                    token_type_ids=row_token_type_ids.unsqueeze(1),
                ).squeeze(1)
                x = row_embeddings[window_row_indices.long()]
                resolved_attention_mask = row_attention_mask[window_row_indices.long()]
            history_positions = torch.arange(window_size, device=x.device)
            history_embeddings = self.history_position_embedding(history_positions).view(1, window_size, 1, -1)
            x = x + history_embeddings
            x = x.view(batch_size, window_size * token_count, self.config.embedding_dim)
            valid_tokens = (resolved_attention_mask.bool() & history_mask.bool().unsqueeze(-1)).view(batch_size, window_size * token_count)
            if self.encoder is None:
                encoded = x
            else:
                encoded = self.encoder(x, src_key_padding_mask=~valid_tokens)
            pooled = self._pool_encoded_history(
                encoded=encoded,
                attention_mask=resolved_attention_mask.bool(),
                history_mask=history_mask.bool(),
            )
            latest_action_start = ((window_size - 1) * token_count) + ACTION_CANDIDATE_TOKEN_OFFSET
            action_tokens = encoded[:, latest_action_start : latest_action_start + ACTION_COUNT, :]
            if self.encoder is None:
                pooled_actions = pooled.unsqueeze(1).expand(batch_size, ACTION_COUNT, self.config.embedding_dim)
                action_tokens = torch.cat((action_tokens, pooled_actions), dim=-1)
            raw_value = self.value_head(pooled).squeeze(-1)
            value = torch.tanh(raw_value) if self.config.value_activation == "tanh" else raw_value
            return TransformerPolicyOutput(
                policy_logits=self.policy_head(action_tokens).squeeze(-1),
                value=value,
                opponent_action_logits=self.opponent_action_head(pooled),
            )

        def _forward_zero_layer_row_indexed(
            self,
            *,
            row_categorical_ids: Any,
            row_numeric_features: Any,
            row_token_type_ids: Any,
            row_attention_mask: Any,
            window_row_indices: Any,
            history_mask: Any,
        ) -> TransformerPolicyOutput:
            batch_size, window_size = history_mask.shape
            embedding_dim = self.config.embedding_dim
            row_embeddings = self._embed_expanded_inputs(
                categorical_ids=row_categorical_ids.unsqueeze(1),
                numeric_features=row_numeric_features.unsqueeze(1),
                token_type_ids=row_token_type_ids.unsqueeze(1),
            ).squeeze(1)
            row_attention = row_attention_mask.bool()
            row_token_weights = row_attention.float().unsqueeze(-1)
            row_token_sums = (row_embeddings * row_token_weights).sum(dim=1)
            row_token_counts = row_attention.float().sum(dim=1)
            row_indices = window_row_indices.long()
            gathered_sums = row_token_sums[row_indices]
            gathered_counts = row_token_counts[row_indices]
            history_positions = torch.arange(window_size, device=row_embeddings.device)
            history_embeddings = self.history_position_embedding(history_positions)
            history_weights = history_mask.float()
            pooled_sum = (
                (gathered_sums + (history_embeddings.view(1, window_size, embedding_dim) * gathered_counts.unsqueeze(-1)))
                * history_weights.unsqueeze(-1)
            ).sum(dim=1)
            pooled_count = (gathered_counts * history_weights).sum(dim=1).clamp(min=1.0).unsqueeze(-1)
            pooled = pooled_sum / pooled_count
            latest_row_indices = row_indices[:, window_size - 1]
            action_tokens = row_embeddings[
                latest_row_indices,
                ACTION_CANDIDATE_TOKEN_OFFSET : ACTION_CANDIDATE_TOKEN_OFFSET + ACTION_COUNT,
                :,
            ]
            action_tokens = action_tokens + history_embeddings[window_size - 1].view(1, 1, embedding_dim)
            pooled_actions = pooled.unsqueeze(1).expand(batch_size, ACTION_COUNT, embedding_dim)
            action_tokens = torch.cat((action_tokens, pooled_actions), dim=-1)
            raw_value = self.value_head(pooled).squeeze(-1)
            value = torch.tanh(raw_value) if self.config.value_activation == "tanh" else raw_value
            return TransformerPolicyOutput(
                policy_logits=self.policy_head(action_tokens).squeeze(-1),
                value=value,
                opponent_action_logits=self.opponent_action_head(pooled),
            )

        def _embed_expanded_inputs(
            self,
            *,
            categorical_ids: Any,
            numeric_features: Any,
            token_type_ids: Any,
        ) -> Any:
            clipped_categories = categorical_ids.long().clamp(min=0, max=self.config.categorical_vocab_size - 1)
            category_embeddings = self.category_embedding(clipped_categories).sum(dim=3)
            token_embeddings = self.token_type_embedding(
                token_type_ids.clamp(min=0, max=self.config.token_type_vocab_size - 1).long()
            )
            # Match the projection weight dtype rather than hard-upcasting to
            # fp32: identical under fp32 weights, and keeps real fp16/bf16
            # weight copies traceable (fp32 activations against half weights
            # hard-error in F.linear).
            numeric_embeddings = self.numeric_projection(
                numeric_features.to(self.numeric_projection.weight.dtype)
            )
            return category_embeddings + token_embeddings + numeric_embeddings

        def _pool_encoded_history(self, *, encoded: Any, attention_mask: Any, history_mask: Any) -> Any:
            batch_size, window_size = history_mask.shape
            token_count = self.config.token_count
            embedding_dim = self.config.embedding_dim
            if self.temporal_gru is None:
                valid_tokens = (attention_mask & history_mask.unsqueeze(-1)).view(batch_size, window_size * token_count)
                return _masked_mean(encoded, valid_tokens)

            encoded_by_turn = encoded.view(batch_size, window_size, token_count, embedding_dim)
            turn_embeddings = _masked_mean(
                encoded_by_turn.reshape(batch_size * window_size, token_count, embedding_dim),
                (attention_mask & history_mask.unsqueeze(-1)).reshape(batch_size * window_size, token_count),
            ).view(batch_size, window_size, embedding_dim)
            raw_valid_lengths = history_mask.long().sum(dim=1)
            valid_lengths = raw_valid_lengths.clamp(min=1)
            # Observation windows are left-padded: invalid turns form a prefix and valid turns form
            # a chronological suffix. Compact that suffix before packing so the GRU sees only real
            # history steps in oldest-to-newest order.
            start_offsets = (window_size - valid_lengths).unsqueeze(1)
            time_offsets = torch.arange(window_size, device=encoded.device).unsqueeze(0)
            source_indices = (start_offsets + time_offsets).clamp(max=window_size - 1)
            gather_indices = source_indices.unsqueeze(-1).expand(batch_size, window_size, embedding_dim)
            compacted_turns = turn_embeddings.gather(dim=1, index=gather_indices)
            packed_turns = nn.utils.rnn.pack_padded_sequence(
                compacted_turns,
                valid_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.temporal_gru(packed_turns)
            return torch.where(raw_valid_lengths.unsqueeze(-1) > 0, hidden[-1], torch.zeros_like(hidden[-1]))

else:

    class EntityTokenTransformerPolicy:  # type: ignore[no-redef]
        def __init__(self, config: TransformerPolicyConfig) -> None:
            raise TorchUnavailableError(NEURAL_INSTALL_MESSAGE)


def training_batch_to_torch(batch: TrainingBatch, *, device: str | Any | None = None) -> dict[str, Any]:
    torch_module = require_torch()
    tensor = torch_module.as_tensor
    tensors: dict[str, Any] = {
        "history_mask": tensor(batch.history_mask, dtype=torch_module.bool, device=device),
        "legal_action_mask": tensor(batch.legal_action_mask, dtype=torch_module.bool, device=device),
        "action_indices": tensor(batch.action_indices, dtype=torch_module.long, device=device),
        "returns": tensor(batch.returns, dtype=torch_module.float32, device=device),
        "value_estimates": tensor(batch.value_estimates, dtype=torch_module.float32, device=device),
        "value_estimate_mask": tensor(batch.value_estimate_mask, dtype=torch_module.bool, device=device),
        "ppo_advantages": tensor(batch.ppo_advantages, dtype=torch_module.float32, device=device),
        "ppo_advantage_mask": tensor(batch.ppo_advantage_mask, dtype=torch_module.bool, device=device),
        "ppo_value_targets": tensor(batch.ppo_value_targets, dtype=torch_module.float32, device=device),
        "ppo_value_target_mask": tensor(batch.ppo_value_target_mask, dtype=torch_module.bool, device=device),
        "opponent_action_indices": tensor(batch.opponent_action_indices, dtype=torch_module.long, device=device),
        "opponent_action_mask": tensor(batch.opponent_action_mask, dtype=torch_module.bool, device=device),
        "action_probabilities": tensor(batch.action_probabilities, dtype=torch_module.float32, device=device),
        "action_probability_mask": tensor(batch.action_probability_mask, dtype=torch_module.bool, device=device),
        "training_weights": tensor(batch.training_weights, dtype=torch_module.float32, device=device),
    }
    if batch.search_policy_targets is not None:
        for name in ("search_policy_targets", "search_policy_target_mask",
                     "search_value_targets", "search_value_target_mask"):
            tensors[name] = tensor(getattr(batch, name), dtype=(torch_module.bool if name.endswith("mask")
                                                               else torch_module.float32), device=device)
    if batch.window_row_indices is not None:
        tensors.update(
            {
                "row_categorical_ids": tensor(batch.row_categorical_ids, dtype=torch_module.long, device=device),
                "row_numeric_features": tensor(batch.row_numeric_features, dtype=torch_module.float32, device=device),
                "row_token_type_ids": tensor(batch.row_token_type_ids, dtype=torch_module.long, device=device),
                "row_attention_mask": tensor(batch.row_attention_mask, dtype=torch_module.bool, device=device),
                "window_row_indices": tensor(batch.window_row_indices, dtype=torch_module.long, device=device),
            }
        )
    else:
        tensors.update(
            {
                "categorical_ids": tensor(batch.categorical_ids, dtype=torch_module.long, device=device),
                "numeric_features": tensor(batch.numeric_features, dtype=torch_module.float32, device=device),
                "token_type_ids": tensor(batch.token_type_ids, dtype=torch_module.long, device=device),
                "attention_mask": tensor(batch.attention_mask, dtype=torch_module.bool, device=device),
            }
        )
    return tensors


def model_forward_from_training_tensors(model: Any, tensors: Mapping[str, Any]) -> TransformerPolicyOutput:
    if "window_row_indices" in tensors:
        return model(
            row_categorical_ids=tensors["row_categorical_ids"],
            row_numeric_features=tensors["row_numeric_features"],
            row_token_type_ids=tensors["row_token_type_ids"],
            row_attention_mask=tensors["row_attention_mask"],
            window_row_indices=tensors["window_row_indices"],
            history_mask=tensors["history_mask"],
        )
    return model(
        categorical_ids=tensors["categorical_ids"],
        numeric_features=tensors["numeric_features"],
        token_type_ids=tensors["token_type_ids"],
        attention_mask=tensors["attention_mask"],
        history_mask=tensors["history_mask"],
    )


def truncate_history_tensors(
    tensors: "Mapping[str, Any]", keep_recent_k: int
) -> dict[str, Any]:
    """Eval-only history-truncation probe (docs/history_truncation_probe_plan.md).

    Mask the transition-history region (tokens ``TRANSITION_TOKEN_OFFSET`` through the
    schema-specific end of the tensor) down to the most-recent ``keep_recent_k`` filled tokens:
    clear their attention-mask bit (True = attend) AND zero the matching categorical/numeric
    rows, so a truncated slot becomes byte-identical to an unfilled one — exactly the
    "attention-mask edit + matching token zeroing" the probe plan calls for.

    Transition tokens fill oldest-first (lowest region index = oldest turn, highest filled
    index = most recent), so the most-recent ``k`` are the highest-indexed attended slots;
    the older ones are dropped. The transformer carries no per-index positional embedding
    within a frame and the transition tokens share one token type, so blanking the oldest
    filled slots in place is equivalent to an encode-time ``transition_token_budget=k`` — the
    model is permutation-invariant across these tokens.

    A NEW dict is returned with cloned ``attention_mask``/``numeric_features``/
    ``categorical_ids``; the caller's tensors (and any encoder cache) are never mutated. This
    runs ONLY on the benchmark decision path, gated behind ``--history-mask-k``; env and
    training encode are untouched.
    """
    torch_module = require_torch()
    attention_mask = tensors["attention_mask"].clone()
    start = TRANSITION_TOKEN_OFFSET
    transition_token_capacity = int(attention_mask.shape[-1]) - start
    if transition_token_capacity <= 0:
        raise ValueError(
            "attention_mask does not contain a transition-history region after "
            f"offset {start}."
        )
    # k=0 is legitimate: a zero-history arm (transition_token_budget=0) reads no transition
    # tokens at all, so the whole region is masked. It is NOT the same as "no truncation".
    if keep_recent_k < 0 or keep_recent_k > transition_token_capacity:
        raise ValueError(
            f"history_mask_k must be in 0..{transition_token_capacity}, got {keep_recent_k}."
        )
    numeric = tensors["numeric_features"].clone()
    categorical = tensors["categorical_ids"].clone()
    stop = start + transition_token_capacity
    region = attention_mask[..., start:stop]
    batch_count, window_count = region.shape[0], region.shape[1]
    for batch_index in range(batch_count):
        for window_index in range(window_count):
            attended = torch_module.nonzero(
                region[batch_index, window_index], as_tuple=False
            ).flatten()
            if int(attended.numel()) <= keep_recent_k:
                continue
            # attended is ascending (oldest→newest); drop all but the newest k.
            drop_columns = attended[: int(attended.numel()) - keep_recent_k] + start
            attention_mask[batch_index, window_index, drop_columns] = False
            numeric[batch_index, window_index, drop_columns, :] = 0.0
            categorical[batch_index, window_index, drop_columns, :] = 0
    return {
        **tensors,
        "attention_mask": attention_mask,
        "numeric_features": numeric,
        "categorical_ids": categorical,
    }


def observation_window_to_torch(
    observations: Sequence[PokeZeroObservationV0],
    *,
    window_size: int,
    device: str | Any | None = None,
) -> dict[str, Any]:
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if not observations:
        raise ValueError("observations must contain at least one item.")
    torch_module = require_torch()
    observation = observations[-1]
    padding_count = max(0, window_size - len(observations))
    window = tuple(observations[-window_size:])
    categorical_padding = _zeros_like(observation.categorical_ids)
    numeric_padding = _zeros_like(observation.numeric_features)
    token_type_padding = _zeros_like(observation.token_type_ids)
    attention_padding = _zeros_like(observation.attention_mask)
    categorical_ids = tuple([categorical_padding] * padding_count) + tuple(item.categorical_ids for item in window)
    numeric_features = tuple([numeric_padding] * padding_count) + tuple(item.numeric_features for item in window)
    token_type_ids = tuple([token_type_padding] * padding_count) + tuple(item.token_type_ids for item in window)
    attention_mask = tuple([attention_padding] * padding_count) + tuple(item.attention_mask for item in window)
    history_mask = tuple(False for _ in range(padding_count)) + tuple(True for _ in window)
    return {
        "categorical_ids": torch_module.tensor((categorical_ids,), dtype=torch_module.long, device=device),
        "numeric_features": torch_module.tensor((numeric_features,), dtype=torch_module.float32, device=device),
        "token_type_ids": torch_module.tensor((token_type_ids,), dtype=torch_module.long, device=device),
        "attention_mask": torch_module.tensor((attention_mask,), dtype=torch_module.bool, device=device),
        "history_mask": torch_module.tensor((history_mask,), dtype=torch_module.bool, device=device),
        "legal_action_mask": torch_module.tensor((tuple(observation.legal_action_mask),), dtype=torch_module.bool, device=device),
    }


def observation_windows_to_torch(
    observation_histories: Sequence[Sequence[PokeZeroObservationV0]],
    *,
    window_size: int,
    device: str | Any | None = None,
) -> dict[str, Any]:
    """Tensorize independent observation histories into one transformer batch.

    Root-PUCT's mandatory action sweep creates independent post-branch
    histories. Keeping their padding/tensorization in this shared helper
    guarantees batched value leaves use the same input shape as scalar ones.
    """

    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if not observation_histories:
        raise ValueError("observation_histories must contain at least one history.")
    torch_module = require_torch()
    categorical_ids = []
    numeric_features = []
    token_type_ids = []
    attention_mask = []
    history_mask = []
    for observations in observation_histories:
        if not observations:
            raise ValueError("observation histories must not be empty.")
        observation = observations[-1]
        padding_count = max(0, window_size - len(observations))
        window = tuple(observations[-window_size:])
        categorical_padding = _zeros_like(observation.categorical_ids)
        numeric_padding = _zeros_like(observation.numeric_features)
        token_type_padding = _zeros_like(observation.token_type_ids)
        attention_padding = _zeros_like(observation.attention_mask)
        categorical_ids.append(tuple([categorical_padding] * padding_count) + tuple(item.categorical_ids for item in window))
        numeric_features.append(tuple([numeric_padding] * padding_count) + tuple(item.numeric_features for item in window))
        token_type_ids.append(tuple([token_type_padding] * padding_count) + tuple(item.token_type_ids for item in window))
        attention_mask.append(tuple([attention_padding] * padding_count) + tuple(item.attention_mask for item in window))
        history_mask.append(tuple(False for _ in range(padding_count)) + tuple(True for _ in window))
    return {
        "categorical_ids": torch_module.tensor(tuple(categorical_ids), dtype=torch_module.long, device=device),
        "numeric_features": torch_module.tensor(tuple(numeric_features), dtype=torch_module.float32, device=device),
        "token_type_ids": torch_module.tensor(tuple(token_type_ids), dtype=torch_module.long, device=device),
        "attention_mask": torch_module.tensor(tuple(attention_mask), dtype=torch_module.bool, device=device),
        "history_mask": torch_module.tensor(tuple(history_mask), dtype=torch_module.bool, device=device),
    }


def evaluate_transformer_observation_value(
    *,
    model: Any,
    result: TransformerTrainingResult,
    observations: Sequence[PokeZeroObservationV0],
    device: str | Any | None = None,
    timing: TransformerInferenceTimingAccumulator | None = None,
) -> float:
    """Evaluate the transformer's value head for a player-relative observation history."""

    return evaluate_transformer_observation_values(
        model=model,
        result=result,
        observation_histories=(observations,),
        device=device,
        timing=timing,
    )[0]


def evaluate_transformer_observation_values(
    *,
    model: Any,
    result: TransformerTrainingResult,
    observation_histories: Sequence[Sequence[PokeZeroObservationV0]],
    device: str | Any | None = None,
    timing: TransformerInferenceTimingAccumulator | None = None,
) -> tuple[float, ...]:
    """Evaluate independent observation histories through one value-head forward pass."""

    if not observation_histories:
        raise ValueError("observation_histories must contain at least one history.")
    torch_module = require_torch()
    if hasattr(model, "eval"):
        model.eval()
    if device is not None and hasattr(model, "to"):
        model.to(device)
    encoding_started_at = perf_counter()
    tensors = observation_windows_to_torch(
        observation_histories,
        window_size=result.model_config.window_size,
        device=device,
    )
    if timing is not None:
        timing.add_observation_encoding(perf_counter() - encoding_started_at)
    forward_started_at = perf_counter()
    with torch_module.no_grad():
        output = model(
            categorical_ids=tensors["categorical_ids"],
            numeric_features=tensors["numeric_features"],
            token_type_ids=tensors["token_type_ids"],
            attention_mask=tensors["attention_mask"],
            history_mask=tensors["history_mask"],
        )
        values = tuple(float(value.detach().cpu().item()) for value in output.value)
    if timing is not None:
        # Reading the scalar synchronizes asynchronous accelerators, so this
        # interval is the wall-clock inference cost rather than kernel enqueue time.
        timing.add_neural_forward(perf_counter() - forward_started_at, role="value")
    transform = getattr(result, "value_calibration_transform", None)
    if isinstance(transform, ValueCalibrationTransform):
        return tuple(transform.apply(value) for value in values)
    return values


def evaluate_transformer_action_priors(
    *,
    model: Any,
    result: TransformerTrainingResult,
    observations: Sequence[PokeZeroObservationV0],
    temperature: float = 1.0,
    device: str | Any | None = None,
    timing: TransformerInferenceTimingAccumulator | None = None,
) -> tuple[float, ...]:
    """Evaluate masked legal-action priors from the transformer's policy head."""

    if not observations:
        raise ValueError("observations must contain at least one item.")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")
    torch_module = require_torch()
    if hasattr(model, "eval"):
        model.eval()
    if device is not None and hasattr(model, "to"):
        model.to(device)
    encoding_started_at = perf_counter()
    tensors = observation_window_to_torch(
        observations[-result.model_config.window_size :],
        window_size=result.model_config.window_size,
        device=device,
    )
    if timing is not None:
        timing.add_observation_encoding(perf_counter() - encoding_started_at)
    forward_started_at = perf_counter()
    with torch_module.no_grad():
        output = model(
            categorical_ids=tensors["categorical_ids"],
            numeric_features=tensors["numeric_features"],
            token_type_ids=tensors["token_type_ids"],
            attention_mask=tensors["attention_mask"],
            history_mask=tensors["history_mask"],
        )
        probabilities = _masked_action_probabilities(
            output.policy_logits[0],
            tensors["legal_action_mask"][0],
            temperature=temperature,
        )
        values = tuple(float(probabilities[index].detach().cpu().item()) for index in range(ACTION_COUNT))
    if timing is not None:
        timing.add_neural_forward(perf_counter() - forward_started_at, role="action_prior")
    return values


def evaluate_transformer_opponent_action_priors(
    *,
    model: Any,
    result: TransformerTrainingResult,
    observations: Sequence[PokeZeroObservationV0],
    temperature: float = 1.0,
    device: str | Any | None = None,
    timing: TransformerInferenceTimingAccumulator | None = None,
) -> tuple[float, ...]:
    """Evaluate unmasked opponent-action priors from the auxiliary opponent head."""

    if not observations:
        raise ValueError("observations must contain at least one item.")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")
    torch_module = require_torch()
    if hasattr(model, "eval"):
        model.eval()
    if device is not None and hasattr(model, "to"):
        model.to(device)
    encoding_started_at = perf_counter()
    tensors = observation_window_to_torch(
        observations[-result.model_config.window_size :],
        window_size=result.model_config.window_size,
        device=device,
    )
    if timing is not None:
        timing.add_observation_encoding(perf_counter() - encoding_started_at)
    forward_started_at = perf_counter()
    with torch_module.no_grad():
        output = model(
            categorical_ids=tensors["categorical_ids"],
            numeric_features=tensors["numeric_features"],
            token_type_ids=tensors["token_type_ids"],
            attention_mask=tensors["attention_mask"],
            history_mask=tensors["history_mask"],
        )
        probabilities = _action_probabilities(
            output.opponent_action_logits[0],
            temperature=temperature,
        )
        values = tuple(float(probabilities[index].detach().cpu().item()) for index in range(ACTION_COUNT))
    if timing is not None:
        timing.add_neural_forward(
            perf_counter() - forward_started_at,
            role="opponent_action_prior",
        )
    return values


@dataclass
class TransformerSoftmaxPolicy:
    """Policy adapter that makes a transformer checkpoint playable in rollouts."""

    model: Any
    result: TransformerTrainingResult
    deterministic: bool = True
    exploration_epsilon: float = 0.0
    sampling_temperature: float = 1.0
    family_gated_selection: bool = False
    device: str | Any | None = None
    policy_id: str | None = None
    checkpoint_path: str | None = None
    weights_sha256: str | None = None
    # WS-L1 seam: the model forward. None → local self.model(...). A remote inference client
    # injects a forward_fn that RPCs the tensors to a batched GPU server and returns an
    # equivalent TransformerPolicyOutput, so the ENTIRE decision path (history, tensorize,
    # masking, rng sampling, behavior-prob, value) is shared verbatim between local and remote
    # — parity is structural, and determinism (sampling stays client-side) is untouched.
    forward_fn: "Callable[[Mapping[str, Any]], TransformerPolicyOutput] | None" = None
    # Optional shared sink for a Root-PUCT fallback or leaf rollout. It records
    # the same encode/forward boundary as the evaluator closures.
    inference_timing: TransformerInferenceTimingAccumulator | None = None
    # Diagnostic-only: expose the already-computed masked own-head row without
    # another forward. Ordinary decisions retain their existing metadata shape.
    record_policy_distribution: bool = False
    # Eval-only history-truncation probe (docs/history_truncation_probe_plan.md). When set,
    # the decision path masks the transition-history region down to the most-recent k tokens
    # before the forward — deliberately mismatched from the checkpoint's trained
    # transition_token_budget. None → no truncation (production behaviour). Benchmark-only.
    history_mask_k: int | None = None
    _history_by_player: dict[str, list[PokeZeroObservationV0]] | None = None

    def __post_init__(self) -> None:
        require_torch()
        if type(self.record_policy_distribution) is not bool:
            raise ValueError("record_policy_distribution must be a boolean.")
        if not 0.0 <= self.exploration_epsilon <= 1.0:
            raise ValueError("exploration_epsilon must be between 0 and 1.")
        if self.sampling_temperature <= 0.0:
            raise ValueError("sampling_temperature must be positive.")
        if self.family_gated_selection and not self.deterministic:
            raise ValueError("family_gated_selection currently requires deterministic selection.")
        if self.history_mask_k is not None:
            model_config = self.result.model_config
            schema_version = getattr(model_config, "observation_schema_version", None)
            transition_token_capacity = (
                observation_spec_for_schema(schema_version).transition_token_count
                if schema_version is not None
                else TRANSITION_TOKEN_COUNT
            )
            if not 0 <= self.history_mask_k <= transition_token_capacity:
                raise ValueError(
                    f"history_mask_k must be in 0..{transition_token_capacity}, "
                    f"got {self.history_mask_k}."
                )
        if self.policy_id is None:
            self.policy_id = self.result.model_config.policy_id
        if self._history_by_player is None:
            self._history_by_player = {}
        if hasattr(self.model, "eval"):
            self.model.eval()
        if self.device is not None and hasattr(self.model, "to"):
            self.model.to(self.device)
        if self.forward_fn is None:
            self.forward_fn = self._default_forward

    def _default_forward(self, tensors: "Mapping[str, Any]") -> "TransformerPolicyOutput":
        return self.model(
            categorical_ids=tensors["categorical_ids"],
            numeric_features=tensors["numeric_features"],
            token_type_ids=tensors["token_type_ids"],
            attention_mask=tensors["attention_mask"],
            history_mask=tensors["history_mask"],
        )

    def reset(self) -> None:
        if self._history_by_player is not None:
            self._history_by_player.clear()

    def select_action(
        self,
        observation: PokeZeroObservationV0,
        *,
        rng: random.Random,
    ) -> PolicyDecision:
        torch_module = require_torch()
        player_key = _observation_player_key(observation)
        history_by_player = self._history_by_player if self._history_by_player is not None else {}
        history = history_by_player.setdefault(player_key, [])
        history.append(observation)
        encoding_started_at = perf_counter()
        tensors = observation_window_to_torch(
            history[-self.result.model_config.window_size :],
            window_size=self.result.model_config.window_size,
            device=self.device,
        )
        if self.history_mask_k is not None:
            tensors = truncate_history_tensors(tensors, self.history_mask_k)
        if self.inference_timing is not None:
            self.inference_timing.add_observation_encoding(perf_counter() - encoding_started_at)
        forward_fn = self.forward_fn if self.forward_fn is not None else self._default_forward
        forward_started_at = perf_counter()
        with torch_module.no_grad():
            output = forward_fn(tensors)
            probabilities = _masked_action_probabilities(
                output.policy_logits[0],
                tensors["legal_action_mask"][0],
                temperature=self.sampling_temperature,
            )
            probability_values = tuple(
                float(probabilities[index].detach().cpu().item()) for index in range(ACTION_COUNT)
            )
            raw_value_estimate = float(output.value[0].detach().cpu().item())
        if self.inference_timing is not None:
            self.inference_timing.add_neural_forward(
                perf_counter() - forward_started_at,
                role="policy",
            )
        legal = legal_action_indices(observation.legal_action_mask)
        greedy_action = _greedy_action_index(
            probabilities=probability_values,
            legal=legal,
            family_gated=self.family_gated_selection,
        )
        random_exploration = self.exploration_epsilon and rng.random() < self.exploration_epsilon
        if random_exploration:
            action_index = rng.choice(legal)
        elif self.deterministic:
            action_index = greedy_action
        else:
            action_index = _sample_action(probability_values, legal, rng)
        value_estimate = raw_value_estimate if math.isfinite(raw_value_estimate) else None
        return PolicyDecision(
            action_index=action_index,
            policy_id=str(self.policy_id),
            action_probability=_behavior_probability(
                action_index=action_index,
                probabilities=probability_values,
                legal=legal,
                deterministic=self.deterministic,
                greedy_action=greedy_action,
                exploration_epsilon=self.exploration_epsilon,
            ),
            value_estimate=value_estimate,
            metadata={
                "policy_family": "transformer-softmax",
                "deterministic": self.deterministic,
                "exploration_epsilon": self.exploration_epsilon,
                "sampling_temperature": self.sampling_temperature,
                "family_gated_selection": self.family_gated_selection,
                **({"policy_distribution": probability_values}
                   if self.record_policy_distribution else {}),
                **(
                    {"value_estimate_dropped": "non_finite"}
                    if value_estimate is None
                    else {}
                ),
            },
        )


def load_transformer_policy(
    path: str | PathLike[str] | Path,
    *,
    deterministic: bool = True,
    exploration_epsilon: float = 0.0,
    sampling_temperature: float = 1.0,
    family_gated_selection: bool = False,
    device: str | Any | None = None,
    history_mask_k: int | None = None,
) -> TransformerSoftmaxPolicy:
    resolved_device = resolve_torch_device(device)
    checkpoint_path = Path(path)
    model, result = load_transformer_checkpoint(checkpoint_path, map_location=resolved_device)
    return TransformerSoftmaxPolicy(
        model=model,
        result=result,
        deterministic=deterministic,
        exploration_epsilon=exploration_epsilon,
        sampling_temperature=sampling_temperature,
        family_gated_selection=family_gated_selection,
        device=resolved_device,
        history_mask_k=history_mask_k,
        checkpoint_path=str(checkpoint_path.resolve(strict=False)),
        weights_sha256=_file_sha256(checkpoint_path),
    )


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_file_sha256(path: str | PathLike[str] | Path) -> str:
    """Hash a checkpoint input and fail loudly if immutable provenance is unavailable."""

    resolved = Path(path)
    digest = _file_sha256(resolved)
    if digest is None:
        raise FileNotFoundError(f"checkpoint not found for provenance hashing: {resolved}")
    return digest


def _amp_autocast_device_type(device: Any) -> str:
    """Map a resolved torch device to an autocast device_type for bf16 (WS-A1).

    Only cuda and cpu carry the bf16 autocast path today. Any other backend (e.g. mps)
    would otherwise be silently coerced and train in fp32 with no warning, so reject it
    explicitly rather than no-op.
    """
    torch_module = require_torch()
    device_type = torch_module.device(str(device)).type
    if device_type not in ("cuda", "cpu"):
        raise ValueError(
            f"amp='bf16' is only supported on cuda or cpu devices, not {device_type!r}."
        )
    return device_type


def train_transformer_policy(
    paths: str | PathLike[str] | Path | Iterable[str | PathLike[str] | Path],
    *,
    model_config: TransformerPolicyConfig | None = None,
    training_config: TransformerTrainingConfig | None = None,
    initial_model: Any | None = None,
    epoch_callback: Callable[[Any, TransformerTrainingResult], bool | None] | None = None,
    consumed_cache_callback: Callable[[Path], None] | None = None,
    auxiliary_paths: str | PathLike[str] | Path | Iterable[str | PathLike[str] | Path] | None = None,
    auxiliary_max_fraction: float = 0.0,
    distributed_context_override: DistributedTrainingContext | None = None,
) -> tuple[Any, TransformerTrainingResult]:
    torch_module = require_torch()
    resolved_training_config = training_config or TransformerTrainingConfig()
    context = distributed_context_override or distributed_training_context()
    if model_config is None:
        raise ValueError("model_config is required (build it with TransformerPolicyConfig.compact_category).")
    resolved_model_config = model_config
    if resolved_training_config.window_size != resolved_model_config.window_size:
        raise ValueError("training_config.window_size must match model_config.window_size.")
    if auxiliary_paths is None and auxiliary_max_fraction:
        raise ValueError("auxiliary_max_fraction requires auxiliary_paths.")
    if auxiliary_paths is not None and not 0.0 < auxiliary_max_fraction < 1.0:
        raise ValueError("auxiliary_max_fraction must be greater than 0 and less than 1.")
    device = torch_module.device(resolve_torch_device(resolved_training_config.device))
    if context.enabled and device.type == "cuda":
        # ``initialize_distributed_training`` already sets this, but keeping the
        # assignment local makes direct library callers safe as well.
        torch_module.cuda.set_device(context.local_rank)
        device = torch_module.device("cuda", context.local_rank)
    if context.enabled:
        torch_module.manual_seed(resolved_training_config.random_seed + context.rank)
    if initial_model is None:
        base_model = EntityTokenTransformerPolicy(resolved_model_config).to(device)
    else:
        _validate_initial_model_config(initial_model, resolved_model_config)
        base_model = initial_model.to(device) if hasattr(initial_model, "to") else initial_model
    trainable_parameters = _configure_trainable_parameters(
        base_model,
        freeze_non_value_parameters=resolved_training_config.freeze_non_value_parameters,
        freeze_policy_heads=resolved_training_config.freeze_policy_heads,
    )
    if resolved_training_config.freeze_non_value_parameters and hasattr(base_model, "eval"):
        base_model.eval()
    elif hasattr(base_model, "train"):
        base_model.train()
    if context.enabled:
        # Optional opponent/family/switch heads can have no valid examples in a
        # particular global batch, so DDP must tolerate intentionally unused
        # parameters while preserving their zero gradient contribution.
        ddp_kwargs: dict[str, Any] = {"broadcast_buffers": False, "find_unused_parameters": True}
        if device.type == "cuda":
            ddp_kwargs.update(device_ids=[context.local_rank], output_device=context.local_rank)
        model = torch_module.nn.parallel.DistributedDataParallel(base_model, **ddp_kwargs)
    else:
        model = base_model
    optimizer = torch_module.optim.AdamW(
        trainable_parameters,
        lr=resolved_training_config.learning_rate,
        weight_decay=resolved_training_config.weight_decay,
    )
    # WS-A1 bf16 autocast: wrap only the forward+loss compute. Master weights, grads, and
    # optimizer state stay fp32; bf16 needs no GradScaler (fp32-range exponent). A reusable
    # torch.autocast instance is safe to re-enter each iteration; fp32 uses a null context.
    if resolved_training_config.amp == "bf16":
        autocast_context: Any = torch_module.autocast(
            device_type=_amp_autocast_device_type(device), dtype=torch_module.bfloat16
        )
    else:
        autocast_context = contextlib.nullcontext()
    dataset_config = TrajectoryDatasetConfig(
        window_size=resolved_training_config.window_size,
        discount=resolved_training_config.discount,
        capped_terminal_value=resolved_training_config.capped_terminal_value,
        hp_delta_return_weight=resolved_training_config.hp_delta_return_weight,
        faint_delta_return_weight=resolved_training_config.faint_delta_return_weight,
        turn_penalty_after=resolved_training_config.turn_penalty_after,
        turn_penalty=resolved_training_config.turn_penalty,
        ppo_target_mode=resolved_training_config.ppo_target_mode,
        gae_lambda=resolved_training_config.gae_lambda,
        potential_shaping=resolved_training_config.resolved_shaping_config(),
    )
    epoch_metrics: list[TransformerEpochMetrics] = []
    # batch_replay: stream+collate once (epoch 1), replay the retained list afterwards. The
    # stream is deterministic file-order iteration, so replay is the identical batch sequence.
    # Epoch 1 records the consumed-cache paths via the iterator's own callback slot; the real
    # callback fires once after the final epoch (strictly later than the streaming path would,
    # so a cache is never released while any epoch still needs it).
    replay_enabled = resolved_training_config.batch_replay and resolved_training_config.epochs > 1
    if replay_enabled and auxiliary_paths is not None:
        raise ValueError(
            "batch_replay is not supported with auxiliary refutation caches yet "
            "(capped-interleave per-epoch determinism is unproven)."
        )
    replay_batches: list[TrainingBatch] = []
    replay_consumed_paths: list[Path] = []
    for epoch in range(1, resolved_training_config.epochs + 1):
        epoch_started = perf_counter()
        epoch_learning_rate = _learning_rate_for_epoch(resolved_training_config, epoch)
        _set_optimizer_learning_rate(optimizer, epoch_learning_rate)
        totals = _TorchMetricTotals()
        batch_count = 0
        batch_load_elapsed_seconds = 0.0
        tensorize_elapsed_seconds = 0.0
        model_forward_elapsed_seconds = 0.0
        loss_elapsed_seconds = 0.0
        backward_elapsed_seconds = 0.0
        optimizer_step_elapsed_seconds = 0.0
        previous_batch_finished = perf_counter()
        cache_callback_for_epoch = (
            consumed_cache_callback
            if consumed_cache_callback is not None and epoch == resolved_training_config.epochs
            else None
        )
        if replay_enabled and epoch > 1:
            training_batches = iter(replay_batches)
        elif replay_enabled:
            training_batches = iter_training_batches(
                paths,
                batch_size=resolved_training_config.batch_size,
                config=dataset_config,
                consumed_cache_callback=replay_consumed_paths.append,
                defer_cache_window_expansion=True,
                objective=resolved_training_config.objective,
            )
        elif auxiliary_paths is None:
            training_batches = iter_training_batches(
                paths,
                batch_size=resolved_training_config.batch_size,
                config=dataset_config,
                consumed_cache_callback=cache_callback_for_epoch,
                defer_cache_window_expansion=True,
                objective=resolved_training_config.objective,
            )
        else:
            training_batches = iter_training_batches_with_capped_auxiliary(
                paths,
                auxiliary_paths=auxiliary_paths,
                auxiliary_max_fraction=auxiliary_max_fraction,
                batch_size=resolved_training_config.batch_size,
                config=dataset_config,
                consumed_cache_callback=cache_callback_for_epoch,
                defer_cache_window_expansion=True,
                objective=resolved_training_config.objective,
            )
        for batch_index, batch in enumerate(training_batches, start=1):
            batch_count = batch_index
            batch_ready = perf_counter()
            batch_load_elapsed_seconds += batch_ready - previous_batch_finished
            if replay_enabled and epoch == 1:
                replay_batches.append(batch)
            local_examples = batch.batch_size
            local_batch = batch
            if context.enabled:
                local_batch, local_examples = _distributed_training_batch_shard(batch, context)
            tensorize_started = perf_counter()
            tensors = training_batch_to_torch(local_batch, device=device)
            tensorize_elapsed_seconds += perf_counter() - tensorize_started
            forward_started = perf_counter()
            with autocast_context:
                output = model_forward_from_training_tensors(model, tensors)
                model_forward_elapsed_seconds += perf_counter() - forward_started
                loss_started = perf_counter()
                if context.enabled:
                    loss, pieces = _distributed_transformer_loss(
                        output,
                        tensors,
                        resolved_training_config,
                        context=context,
                        local_examples=local_examples,
                        global_examples=batch.batch_size,
                    )
                else:
                    loss, pieces = _transformer_loss(output, tensors, resolved_training_config)
            loss_elapsed_seconds += perf_counter() - loss_started
            backward_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm_pre_clip = _global_gradient_norm(trainable_parameters, torch_module)
            gradient_was_clipped = (
                resolved_training_config.max_grad_norm is not None
                and gradient_norm_pre_clip > resolved_training_config.max_grad_norm
            )
            if resolved_training_config.max_grad_norm is not None:
                torch_module.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    resolved_training_config.max_grad_norm,
                )
            pieces = {
                **pieces,
                "gradient_norm_pre_clip_sum": gradient_norm_pre_clip,
                "gradient_norm_pre_clip_max": gradient_norm_pre_clip,
                "gradient_norm_samples": 1,
                "gradient_clip_count": int(gradient_was_clipped),
            }
            backward_elapsed_seconds += perf_counter() - backward_started
            optimizer_started = perf_counter()
            optimizer.step()
            optimizer_step_elapsed_seconds += perf_counter() - optimizer_started
            totals.add(batch.batch_size if context.enabled else local_batch.batch_size, pieces)
            previous_batch_finished = perf_counter()
            if resolved_training_config.max_batches is not None and batch_index >= resolved_training_config.max_batches:
                break
        if totals.examples == 0:
            raise ValueError("training data produced no examples.")
        epoch_elapsed_seconds = perf_counter() - epoch_started
        if context.enabled:
            epoch_elapsed_seconds = _distributed_reduce_max(context, epoch_elapsed_seconds, device=device)
            batch_load_elapsed_seconds = _distributed_reduce_max(context, batch_load_elapsed_seconds, device=device)
            tensorize_elapsed_seconds = _distributed_reduce_max(context, tensorize_elapsed_seconds, device=device)
            model_forward_elapsed_seconds = _distributed_reduce_max(context, model_forward_elapsed_seconds, device=device)
            loss_elapsed_seconds = _distributed_reduce_max(context, loss_elapsed_seconds, device=device)
            backward_elapsed_seconds = _distributed_reduce_max(context, backward_elapsed_seconds, device=device)
            optimizer_step_elapsed_seconds = _distributed_reduce_max(context, optimizer_step_elapsed_seconds, device=device)
        timing = {
            "batches": batch_count,
            "elapsed_seconds": epoch_elapsed_seconds,
            "batch_load_elapsed_seconds": batch_load_elapsed_seconds,
            "tensorize_elapsed_seconds": tensorize_elapsed_seconds,
            "model_forward_elapsed_seconds": model_forward_elapsed_seconds,
            "loss_elapsed_seconds": loss_elapsed_seconds,
            "backward_elapsed_seconds": backward_elapsed_seconds,
            "optimizer_step_elapsed_seconds": optimizer_step_elapsed_seconds,
            "average_batch_elapsed_seconds": epoch_elapsed_seconds / batch_count if batch_count else 0.0,
            "examples_per_second": totals.examples / epoch_elapsed_seconds if epoch_elapsed_seconds > 0 else 0.0,
        }
        epoch_metrics.append(totals.to_epoch_metrics(epoch, learning_rate=epoch_learning_rate, timing=timing))
        if epoch_callback is not None:
            _distributed_barrier(context)
            continue_training = True
            if not context.enabled or context.is_primary:
                callback_result = epoch_callback(
                    base_model,
                    TransformerTrainingResult(
                        model_config=resolved_model_config,
                        training_config=resolved_training_config,
                        epochs=tuple(epoch_metrics),
                    ),
                )
                continue_training = callback_result is not False
            continue_training = _distributed_callback_continue(
                context, continue_training, device=device
            )
            _distributed_barrier(context)
            if not continue_training:
                break
    if replay_enabled and consumed_cache_callback is not None:
        # Deferred consumed-cache release: every epoch trained from the retained batches, so
        # the caches recorded during the epoch-1 stream are only released once all epochs are
        # done (the streaming path releases them mid-final-epoch; this is strictly later).
        for consumed_path in replay_consumed_paths:
            consumed_cache_callback(consumed_path)
    _distributed_barrier(context)
    return base_model, TransformerTrainingResult(
        model_config=resolved_model_config,
        training_config=resolved_training_config,
        epochs=tuple(epoch_metrics),
    )


def _global_gradient_norm(parameters: Sequence[Any], torch_module: Any) -> float:
    """Return a detached global L2 norm without changing gradients or consuming RNG."""

    squared_norm = 0.0
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        detached = gradient.detach()
        if detached.is_sparse:
            detached = detached.coalesce().values()
        value = float(torch_module.linalg.vector_norm(detached).item())
        squared_norm += value * value
    return math.sqrt(squared_norm)


def _distributed_training_batch_shard(
    batch: TrainingBatch,
    context: DistributedTrainingContext,
) -> tuple[TrainingBatch, int]:
    """Contiguously shard a deterministic global batch for one DDP rank.

    Full 512-example batches split into four 128-example slices. A smaller final
    batch remains contiguous and unpadded; a rank with no examples receives a
    one-example placeholder only so DDP can execute its required collectives.
    That placeholder is assigned zero loss, metrics, and gradient below.
    """

    per_rank = (batch.batch_size + context.world_size - 1) // context.world_size
    start = context.rank * per_rank
    stop = min(batch.batch_size, start + per_rank)
    if start < stop:
        return slice_training_batch(batch, start, stop), stop - start
    return slice_training_batch(batch, 0, 1), 0


def _distributed_zero_loss(output: TransformerPolicyOutput) -> Any:
    """Touch every head for a zero-example rank without changing the update."""

    return (
        output.policy_logits.sum() * 0.0
        + output.value.sum() * 0.0
        + output.opponent_action_logits.sum() * 0.0
    )


def _distributed_loss_term(
    local_sum: Any,
    local_denominator: Any,
    *,
    context: DistributedTrainingContext,
) -> tuple[Any, float, float]:
    """Return a DDP-scaled gradient contribution and its global mean.

    DDP averages rank gradients. Multiplying each local numerator by
    ``world_size / global_denominator`` preserves the legacy global-batch
    objective up to normal floating-point reduction order, even when masks or
    sample weights differ by rank. The legacy denominator floor of one is part
    of that contract for sparse fractional training weights.
    """

    global_sum = _distributed_reduce_sum(context, local_sum)
    global_denominator = _distributed_reduce_sum(context, local_denominator)
    denominator = float(global_denominator.item())
    if denominator <= 0.0:
        return local_sum * 0.0, 0.0, 0.0
    normalizer = global_denominator.clamp(min=1.0)
    return (
        local_sum * (float(context.world_size) / normalizer),
        float((global_sum / normalizer).item()),
        denominator,
    )


def _distributed_int_sum(context: DistributedTrainingContext, value: int, *, device: Any) -> int:
    torch_module = require_torch()
    tensor = torch_module.tensor(float(value), dtype=torch_module.float32, device=device)
    return int(round(float(_distributed_reduce_sum(context, tensor).item())))


def _distributed_value_loss(
    output: TransformerPolicyOutput,
    tensors: Mapping[str, Any],
    config: TransformerTrainingConfig,
    *,
    context: DistributedTrainingContext,
    active: bool,
    zero: Any,
) -> tuple[Any, float, int, int]:
    """Exact global weighted value loss for one contiguous DDP shard."""

    torch_module = require_torch()
    values = output.value
    targets = _training_value_targets(tensors, config)
    training_weights = _training_sample_weights(tensors)
    if not active:
        training_weights = training_weights * 0.0
    unclipped_loss = (values - targets) ** 2
    eligible_local = 0
    clipped_local = 0
    per_example_loss = unclipped_loss
    if config.objective == "ppo" and config.value_clip_range is not None:
        old_values = tensors["value_estimates"]
        old_value_mask = tensors["value_estimate_mask"]
        eligible_local = int(old_value_mask.sum().detach().item()) if active else 0
        clipped_values = old_values + (values - old_values).clamp(
            -float(config.value_clip_range),
            float(config.value_clip_range),
        )
        clipped_local = (
            int((old_value_mask & ((values - old_values).abs() > float(config.value_clip_range))).sum().detach().item())
            if active
            else 0
        )
        clipped_loss = (clipped_values - targets) ** 2
        per_example_loss = torch_module.where(old_value_mask, torch_module.maximum(unclipped_loss, clipped_loss), unclipped_loss)
    local_sum = (per_example_loss * training_weights).sum() if active else zero
    local_denominator = training_weights.sum() if active else zero
    gradient, metric, _ = _distributed_loss_term(local_sum, local_denominator, context=context)
    eligible = _distributed_int_sum(context, eligible_local, device=values.device)
    clipped = _distributed_int_sum(context, clipped_local, device=values.device)
    return gradient, metric, eligible, clipped


def _distributed_value_ranking_loss(
    output: TransformerPolicyOutput,
    tensors: Mapping[str, Any],
    config: TransformerTrainingConfig,
    *,
    context: DistributedTrainingContext,
    active: bool,
    zero: Any,
) -> tuple[Any, float, int]:
    """Rank-local pairwise ranking loss with a global pair-count mean.

    V2 deliberately constructs ranking pairs only inside each contiguous local
    DDP shard.  It does not all-gather predictions or targets, so changing the
    world size changes which pairs are eligible; that is the registered V2
    objective rather than an accidental approximation of the single-process
    all-pairs objective.  The scalar pair loss is nevertheless reduced over
    the total number of those rank-local pairs so DDP gradient averaging has
    the intended global mean scale.
    """

    if config.value_ranking_loss_weight <= 0.0:
        return zero, 0.0, 0
    if not active:
        local_sum = zero
        local_count = 0
    else:
        local_sum, local_count = _value_ranking_loss_sum_and_count(
            output.value,
            _training_value_targets(tensors, config),
            config,
        )
    local_denominator = local_sum.new_tensor(float(local_count)) if local_count else zero
    gradient, metric, global_count_float = _distributed_loss_term(
        local_sum,
        local_denominator,
        context=context,
    )
    return gradient, metric, int(round(global_count_float))


def _distributed_cross_entropy_term(
    logits: Any,
    targets: Any,
    *,
    active: bool,
    zero: Any,
    context: DistributedTrainingContext,
) -> tuple[Any, float, int, int]:
    """Cross-entropy mean over a globally masked set of examples."""

    torch_module = require_torch()
    local_count = int(targets.numel()) if active else 0
    if local_count:
        local_sum = torch_module.nn.functional.cross_entropy(logits, targets, reduction="sum")
        local_correct = int((logits.argmax(dim=1) == targets).sum().detach().item())
        local_denominator = local_sum.new_tensor(float(local_count))
    else:
        local_sum = zero
        local_correct = 0
        local_denominator = zero
    gradient, metric, global_count_float = _distributed_loss_term(local_sum, local_denominator, context=context)
    global_count = int(round(global_count_float))
    global_correct = _distributed_int_sum(context, local_correct, device=logits.device)
    return gradient, metric, global_correct, global_count


# One sample's ceiling on the k3 KL estimator. k3 is unbounded above and masked logits fill
# with -1e9, so a recorded action that is illegal under the CURRENT mask would contribute ~1e9
# and swamp an epoch mean. 10.0 is far above any real per-update movement (a healthy update is
# ~1e-3) while bounding the pathological sample; ppo_kl_outliers reports how often it bit.
_PPO_KL_SAMPLE_CLAMP = 10.0


def _distributed_transformer_loss(
    output: TransformerPolicyOutput,
    tensors: Mapping[str, Any],
    config: TransformerTrainingConfig,
    *,
    context: DistributedTrainingContext,
    local_examples: int,
    global_examples: int,
) -> tuple[Any, dict[str, float | int]]:
    """PPO/BC loss with globally reduced scalar terms under DDP.

    Every term keeps its own global denominator because PPO validity masks,
    sample weights, opponent labels, and switch labels are not uniformly
    distributed across rank slices. Value-ranking is the explicit V2 exception:
    it uses rank-local pairs only, then reduces their scalar mean by the total
    number of rank-local pairs. It intentionally does not preserve the
    single-process all-pairs objective across different world sizes.
    """

    torch_module = require_torch()
    functional = torch_module.nn.functional
    active = local_examples > 0
    zero = _distributed_zero_loss(output)
    masked_policy_logits = output.policy_logits.masked_fill(~tensors["legal_action_mask"], -1e9)
    local_policy_correct = (
        int((masked_policy_logits.argmax(dim=1) == tensors["action_indices"]).sum().detach().item()) if active else 0
    )
    policy_correct = _distributed_int_sum(context, local_policy_correct, device=output.value.device)
    value_gradient, value_metric, value_clip_eligible, value_clip_count = _distributed_value_loss(
        output,
        tensors,
        config,
        context=context,
        active=active,
        zero=zero,
    )
    value_ranking_gradient, value_ranking_metric, value_ranking_pairs = _distributed_value_ranking_loss(
        output,
        tensors,
        config,
        context=context,
        active=active,
        zero=zero,
    )

    ppo_objective_examples = 0
    ppo_valid_examples = 0
    ppo_advantage_sum = 0.0
    ppo_advantage_square_sum = 0.0
    ppo_ratio_sum = 0.0
    ppo_clip_count = 0
    ppo_entropy_sum = 0.0
    ppo_kl_sum = 0.0
    ppo_kl_outliers = 0
    entropy_gradient = zero
    entropy_metric = 0.0

    # Plateau vitals: critic explained variance against the realized value targets.
    #
    # Read together with the PRE-normalization advantage statistics that already emit
    # (ppo_advantage_mean / ppo_advantage_std), this separates "the policy stopped moving"
    # from "the learning signal died" at a plateau. Deliberately NOT an advantage SNR:
    # advantages are globally normalized a few lines below, so |mean|/std is degenerate
    # post-normalization, and even pre-normalization a zero mean is what a WORKING baseline
    # produces -- an SNR-shaped vital would fire on a healthy run.
    #
    # Computed over the examples the critic actually trains on (non-zero training weight),
    # unweighted, so the statistic answers "how much of the return variance does the critic
    # explain" rather than a loss-weighted restatement of the value loss.
    #
    # COLLECTIVES ARE UNCONDITIONAL. Each reduction runs on every rank with a zeroed local
    # contribution when this rank has nothing to add -- the compute-or-zero shape the ppo metric
    # block below already uses. The first version issued these five reductions inside
    # `if active:` / `if ev_count:`, both RANK-LOCAL: a rank handed the documented one-example
    # placeholder (see _distributed_training_batch_shard) skipped them, every later collective on
    # the surviving ranks read the wrong buffer, and the job deadlocked. Reproduced on a real
    # 2-rank gloo group in review, where the shifted reductions ALSO corrupted global_weight_sum
    # -- the gradient normalizer, not just a metric. A rank-local condition around a collective is
    # a correctness bug, never a metrics bug.
    ev_count = 0
    local_ev_target_sum = zero
    local_ev_target_square_sum = zero
    local_ev_residual_sum = zero
    local_ev_residual_square_sum = zero
    if active:
        ev_mask = _training_sample_weights(tensors) > 0
        ev_count = int(ev_mask.sum().detach().item())
        if ev_count:
            # Same objective gate as every other _value_targets call site: under value-only the
            # target source differs from ppo, so an ungated call scores the critic against a
            # different target than the loss it is paired with.
            ev_targets = _training_value_targets(tensors, config)[ev_mask].detach()
            ev_residual = ev_targets - output.value[ev_mask].detach()
            local_ev_target_sum = ev_targets.sum()
            local_ev_target_square_sum = (ev_targets * ev_targets).sum()
            local_ev_residual_sum = ev_residual.sum()
            local_ev_residual_square_sum = (ev_residual * ev_residual).sum()
    value_ev_examples = _distributed_int_sum(context, ev_count, device=output.value.device)
    value_ev_target_sum = float(_distributed_reduce_sum(context, local_ev_target_sum).item())
    value_ev_target_square_sum = float(_distributed_reduce_sum(context, local_ev_target_square_sum).item())
    value_ev_residual_sum = float(_distributed_reduce_sum(context, local_ev_residual_sum).item())
    value_ev_residual_square_sum = float(_distributed_reduce_sum(context, local_ev_residual_square_sum).item())

    if config.objective == "value-only":
        policy_gradient = zero
        policy_metric = 0.0
        loss_gradient = value_gradient + (config.value_ranking_loss_weight * value_ranking_gradient)
        loss_metric = value_metric + (config.value_ranking_loss_weight * value_ranking_metric)
    elif config.objective == "ppo":
        ppo_objective_examples = global_examples
        training_weights = _training_sample_weights(tensors)
        valid_mask = tensors["action_probability_mask"] & (tensors["action_probabilities"] > 0)
        objective_weights = valid_mask.float() * training_weights
        if not active:
            objective_weights = objective_weights * 0.0
        raw_advantage = _ppo_advantages(output, tensors)
        local_weight_sum = objective_weights.sum() if active else zero
        global_weight_sum = _distributed_reduce_sum(context, local_weight_sum)
        global_weight_normalizer = global_weight_sum.clamp(min=1.0)
        local_advantage_sum = (raw_advantage * objective_weights).sum() if active else zero
        global_advantage_sum = _distributed_reduce_sum(context, local_advantage_sum)
        local_valid_count = int(valid_mask.sum().detach().item()) if active else 0
        ppo_valid_examples = _distributed_int_sum(context, local_valid_count, device=output.value.device)
        advantage = raw_advantage
        if config.normalize_advantage and ppo_valid_examples > 1 and float(global_weight_sum.item()) > 0.0:
            global_mean = global_advantage_sum / global_weight_normalizer
            # Match the legacy centered weighted-variance formulation instead
            # of E[x^2] - E[x]^2, which is less stable around a small variance.
            local_variance_sum = (((raw_advantage - global_mean) ** 2) * objective_weights).sum() if active else zero
            global_variance = _distributed_reduce_sum(context, local_variance_sum) / global_weight_normalizer
            advantage = (advantage - global_mean) / (global_variance.sqrt() + 1e-8)
        log_probs = functional.log_softmax(masked_policy_logits, dim=1)
        chosen_log_prob = log_probs.gather(1, tensors["action_indices"].unsqueeze(1)).squeeze(1)
        behavior_log_prob = tensors["action_probabilities"].clamp(min=1e-6).log()
        ratio = (chosen_log_prob - behavior_log_prob).exp()
        surrogate = torch_module.minimum(
            ratio * advantage,
            ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * advantage,
        )
        local_policy_sum = (-(surrogate * objective_weights)).sum() if active else zero
        policy_gradient, policy_metric, _ = _distributed_loss_term(
            local_policy_sum,
            local_weight_sum,
            context=context,
        )
        entropy = -(log_probs.exp() * log_probs).sum(dim=1)
        local_entropy_sum = (entropy * objective_weights).sum() if active else zero
        entropy_gradient, entropy_metric, _ = _distributed_loss_term(
            local_entropy_sum,
            local_weight_sum,
            context=context,
        )
        if active:
            valid_advantage = raw_advantage[valid_mask]
            valid_ratio = ratio[valid_mask]
            local_metric_advantage_sum = valid_advantage.sum()
            local_metric_advantage_square_sum = (valid_advantage * valid_advantage).sum()
            local_metric_ratio_sum = valid_ratio.sum()
            # Schulman's k3 estimator of KL(behavior || current) -- the standard PPO direction.
            # Non-negative by construction, far lower variance than the naive -log r mean.
            # Detached: a vital never contributes gradient. Clamped per sample (see the constant).
            valid_log_ratio = (chosen_log_prob - behavior_log_prob)[valid_mask].detach()
            raw_kl = (valid_ratio.detach() - 1.0) - valid_log_ratio
            local_metric_kl_outliers = int((raw_kl > _PPO_KL_SAMPLE_CLAMP).sum().detach().item())
            local_metric_kl_sum = raw_kl.clamp(max=_PPO_KL_SAMPLE_CLAMP).sum()
            local_metric_entropy_sum = entropy[valid_mask].sum()
            local_metric_clip_count = int(
                ((valid_ratio < (1.0 - config.clip_epsilon)) | (valid_ratio > (1.0 + config.clip_epsilon))).sum().detach().item()
            )
        else:
            local_metric_advantage_sum = zero
            local_metric_advantage_square_sum = zero
            local_metric_ratio_sum = zero
            local_metric_kl_sum = zero
            local_metric_kl_outliers = 0
            local_metric_entropy_sum = zero
            local_metric_clip_count = 0
        ppo_advantage_sum = float(_distributed_reduce_sum(context, local_metric_advantage_sum).item())
        ppo_advantage_square_sum = float(_distributed_reduce_sum(context, local_metric_advantage_square_sum).item())
        ppo_ratio_sum = float(_distributed_reduce_sum(context, local_metric_ratio_sum).item())
        ppo_kl_sum = float(_distributed_reduce_sum(context, local_metric_kl_sum).item())
        ppo_kl_outliers = _distributed_int_sum(context, local_metric_kl_outliers, device=output.value.device)
        ppo_entropy_sum = float(_distributed_reduce_sum(context, local_metric_entropy_sum).item())
        ppo_clip_count = _distributed_int_sum(context, local_metric_clip_count, device=output.value.device)
        loss_gradient = (
            policy_gradient
            + (config.value_loss_weight * value_gradient)
            + (config.value_ranking_loss_weight * value_ranking_gradient)
            - (config.entropy_coef * entropy_gradient)
        )
        loss_metric = (
            policy_metric
            + (config.value_loss_weight * value_metric)
            + (config.value_ranking_loss_weight * value_ranking_metric)
            - (config.entropy_coef * entropy_metric)
        )
    else:
        per_example_policy_loss = functional.cross_entropy(masked_policy_logits, tensors["action_indices"], reduction="none")
        if config.objective == "reward-weighted":
            weights = tensors["returns"].clamp(min=0.0) * _action_family_loss_weights(tensors, config)
        else:
            weights = _action_family_loss_weights(tensors, config)
        weights = weights * _training_sample_weights(tensors)
        if not active:
            weights = weights * 0.0
        local_policy_sum = (per_example_policy_loss * weights).sum() if active else zero
        local_denominator = weights.sum() if active else zero
        policy_gradient, policy_metric, _ = _distributed_loss_term(local_policy_sum, local_denominator, context=context)
        loss_gradient = (
            policy_gradient
            + (config.value_loss_weight * value_gradient)
            + (config.value_ranking_loss_weight * value_ranking_gradient)
        )
        loss_metric = (
            policy_metric
            + (config.value_loss_weight * value_metric)
            + (config.value_ranking_loss_weight * value_ranking_metric)
        )

    if config.objective == "value-only":
        opponent_gradient = zero
        opponent_metric = 0.0
        opponent_correct = 0
        opponent_examples = 0
        family_gradient = zero
        family_metric = 0.0
        family_correct = 0
        family_examples = 0
        switch_gradient = zero
        switch_metric = 0.0
        switch_correct = 0
        switch_examples = 0
    else:
        opponent_mask = tensors["opponent_action_mask"] if active else tensors["opponent_action_mask"] & False
        opponent_gradient, opponent_metric, opponent_correct, opponent_examples = _distributed_cross_entropy_term(
            output.opponent_action_logits[opponent_mask],
            tensors["opponent_action_indices"][opponent_mask],
            active=active and bool(config.opponent_action_loss_weight),
            zero=zero,
            context=context,
        )
        if not config.opponent_action_loss_weight:
            opponent_gradient = zero
            opponent_metric = 0.0
            opponent_correct = 0
            opponent_examples = 0
        move_family_logits = torch_module.logsumexp(masked_policy_logits[:, :MOVE_ACTION_COUNT], dim=1)
        switch_family_logits = torch_module.logsumexp(masked_policy_logits[:, MOVE_ACTION_COUNT:], dim=1)
        family_logits = torch_module.stack((move_family_logits, switch_family_logits), dim=1)
        family_targets = (tensors["action_indices"] >= MOVE_ACTION_COUNT).long()
        family_gradient, family_metric, family_correct, family_examples = _distributed_cross_entropy_term(
            family_logits,
            family_targets,
            active=active and bool(config.action_family_loss_weight),
            zero=zero,
            context=context,
        )
        if not config.action_family_loss_weight:
            family_gradient = zero
            family_metric = 0.0
            family_correct = 0
            family_examples = 0
        switch_mask = tensors["action_indices"] >= MOVE_ACTION_COUNT
        if active:
            switch_logits = masked_policy_logits[switch_mask, MOVE_ACTION_COUNT:]
            switch_targets = tensors["action_indices"][switch_mask] - MOVE_ACTION_COUNT
        else:
            switch_logits = masked_policy_logits[:0, MOVE_ACTION_COUNT:]
            switch_targets = tensors["action_indices"][:0]
        switch_gradient, switch_metric, switch_correct, switch_examples = _distributed_cross_entropy_term(
            switch_logits,
            switch_targets,
            active=active and bool(config.switch_target_loss_weight),
            zero=zero,
            context=context,
        )
        if not config.switch_target_loss_weight:
            switch_gradient = zero
            switch_metric = 0.0
            switch_correct = 0
            switch_examples = 0
        loss_gradient = (
            loss_gradient
            + (config.opponent_action_loss_weight * opponent_gradient)
            + (config.action_family_loss_weight * family_gradient)
            + (config.switch_target_loss_weight * switch_gradient)
        )
        loss_metric += (
            (config.opponent_action_loss_weight * opponent_metric)
            + (config.action_family_loss_weight * family_metric)
            + (config.switch_target_loss_weight * switch_metric)
        )

    search_metrics = {}
    if config.search_policy_loss_weight:
        search_sum, search_denominator = _search_policy_loss_sums(masked_policy_logits, tensors, active=active)
        search_gradient, search_metric, search_weight = _distributed_loss_term(
            search_sum, search_denominator, context=context)
        loss_gradient = loss_gradient + config.search_policy_loss_weight * search_gradient
        loss_metric += config.search_policy_loss_weight * search_metric
        search_metrics = {"search_policy_loss": search_metric, "search_policy_weight_sum": search_weight,
                          "search_policy_loss_sum": search_metric * max(search_weight, 1.0),
                          "search_policy_examples": _distributed_int_sum(context,
                              _search_label_count(tensors, "search_policy_target_mask", active=active), device=output.value.device)}
    if config.search_value_mix_weight:
        search_metrics["search_value_examples"] = _distributed_int_sum(context,
            _search_label_count(tensors, "search_value_target_mask", active=active), device=output.value.device)
    return loss_gradient, {
        **search_metrics,
        "loss": loss_metric,
        "policy_loss": policy_metric,
        "policy_correct": policy_correct,
        "value_loss": value_metric,
        "value_ranking_loss": value_ranking_metric,
        "value_ranking_pairs": value_ranking_pairs,
        "opponent_loss": opponent_metric,
        "opponent_correct": opponent_correct,
        "opponent_examples": opponent_examples,
        "action_family_loss": family_metric,
        "action_family_correct": family_correct,
        "action_family_examples": family_examples,
        "switch_target_loss": switch_metric,
        "switch_target_correct": switch_correct,
        "switch_target_examples": switch_examples,
        "ppo_objective_examples": ppo_objective_examples,
        "ppo_valid_examples": ppo_valid_examples,
        "ppo_advantage_sum": ppo_advantage_sum,
        "ppo_advantage_square_sum": ppo_advantage_square_sum,
        "ppo_ratio_sum": ppo_ratio_sum,
        "ppo_kl_sum": ppo_kl_sum,
        "ppo_kl_outliers": ppo_kl_outliers,
        "ppo_clip_count": ppo_clip_count,
        "ppo_value_clip_eligible_examples": value_clip_eligible,
        "ppo_value_clip_count": value_clip_count,
        "ppo_entropy_sum": ppo_entropy_sum,
        "value_ev_examples": value_ev_examples,
        "value_ev_target_sum": value_ev_target_sum,
        "value_ev_target_square_sum": value_ev_target_square_sum,
        "value_ev_residual_sum": value_ev_residual_sum,
        "value_ev_residual_square_sum": value_ev_residual_square_sum,
    }


def _validate_initial_model_config(model: Any, expected: TransformerPolicyConfig) -> None:
    initial_config = getattr(model, "config", None)
    if initial_config is None:
        return
    # policy_id is a label; reward_shaping is TARGET provenance, not architecture — a warm
    # start may legitimately re-target under different shaping (the new run's stamp wins).
    comparable_expected = replace(
        expected,
        policy_id=getattr(initial_config, "policy_id", expected.policy_id),
        reward_shaping=getattr(initial_config, "reward_shaping", expected.reward_shaping),
    )
    if initial_config != comparable_expected:
        raise ValueError("initial_model config must match model_config except for policy_id.")


def _configure_trainable_parameters(
    model: Any,
    *,
    freeze_non_value_parameters: bool,
    freeze_policy_heads: bool,
) -> list[Any]:
    if not hasattr(model, "named_parameters"):
        return list(model.parameters())
    trainable_parameters = []
    for name, parameter in model.named_parameters():
        trainable = not freeze_non_value_parameters or name.startswith("value_head.")
        if freeze_policy_heads and name.startswith(("policy_head.", "opponent_action_head.")):
            trainable = False
        parameter.requires_grad = trainable
        if trainable:
            trainable_parameters.append(parameter)
    if not trainable_parameters:
        raise ValueError("training configuration produced no trainable model parameters.")
    return trainable_parameters


def save_transformer_checkpoint(
    path: str | PathLike[str] | Path,
    model: Any,
    *,
    result: TransformerTrainingResult,
) -> None:
    torch_module = require_torch()
    # DDP owns a ``module`` wrapper solely for gradient synchronization. Persist
    # the underlying policy so checkpoints remain loadable by either one process
    # or a future DDP train job.
    model_to_save = getattr(model, "module", model)
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": neural_policy_schema_version_for_model_config(result.model_config),
        "training_schema_version": NEURAL_TRAINING_SCHEMA_VERSION,
        "model_config": result.model_config.to_dict(),
        "training_config": result.training_config.to_dict(),
        "epochs": [metrics.to_dict() for metrics in result.epochs],
        "value_calibration_transform": (
            result.value_calibration_transform.to_dict() if result.value_calibration_transform is not None else None
        ),
        "belief_set_source_hash": result.belief_set_source_hash,
        "value_calibration_source_checkpoint_sha256": result.value_calibration_source_checkpoint_sha256,
        "state_dict": model_to_save.state_dict(),
    }
    # Persist atomically: serialize into a temp file on the same filesystem, flush it
    # all the way to disk, then os.replace onto the final path. os.replace is atomic on
    # POSIX, so an interrupted write (crash, OOM, disk-full) can only leave a stray temp
    # file behind -- the destination is always either its previous contents or the fully
    # written new checkpoint, never a truncated/corrupt partial. Mirrors the temp-then-
    # replace pattern of _write_json in neural_cli.py, with an added fsync because
    # checkpoints are large and expensive to regenerate.
    temporary_path = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
    try:
        with open(temporary_path, "wb") as handle:
            torch_module.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, checkpoint_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def feature_masks_from_model_config(config: TransformerPolicyConfig) -> ObservationFeatureMasks:
    """Encode-time feature masks a checkpoint's observations were trained under.

    THE single derivation point from stamped provenance to env behavior. Every harness that
    builds an env for a loaded checkpoint must route through this (via
    ``local_showdown.env_config_from_checkpoint_provenance``) — provenance nothing reads back is
    how the #492 train/eval observation mismatch happened.
    """
    # V2 self_moves: a model config ALWAYS declares it (absent = off), so the OBS_SELF_MOVES measurement override never
    # flips a checkpoint's encoding; every flow that encodes for a checkpoint (eval, collection, training) refuses a set
    # override that contradicts it rather than encode against its declaration.
    from .observation import require_declared_self_moves

    self_moves = bool(getattr(config, "self_moves", False))
    require_declared_self_moves(self_moves, context="checkpoint model config")
    return ObservationFeatureMasks(
        opponent_tendency_stats_block=config.stats_block_enabled,
        exact_state=config.exact_state_enabled,
        transition_token_budget=config.transition_token_budget,
        tier2_residuals=config.tier2_residuals,
        tier2_investment=config.tier2_investment,
        feature_pack_last_move=bool(getattr(config, "feature_pack_last_move", True)),
        investment_belief_narrowing=bool(
            getattr(config, "investment_belief_narrowing", False)
        ),
        item_belief_narrowing=bool(getattr(config, "item_belief_narrowing", False)),
        self_moves=self_moves,
        set_posterior_narrowing=bool(getattr(config, "set_posterior_narrowing", False)),
    )


def observation_spec_from_model_config(config: TransformerPolicyConfig) -> ObservationSpec:
    """Encode-time observation spec a checkpoint's observations were trained under.

    The spec twin of :func:`feature_masks_from_model_config` and the other half of the
    checkpoint-driven dual-schema resolution: the SCHEMA comes from the checkpoint's stamped
    ``observation_schema_version`` (selecting the v2 or v2.1 encode branches), and the widths
    come from the checkpoint's own feature counts — preserving the long-standing "feed the
    model the observation shape it was trained on" narrowing for artifacts that predate later
    reserved slots within their schema (e.g. the 119-column pre-CB/investment v2 family,
    whose extra columns are all-zero under their latched masks). A checkpoint whose stamped
    schema is unsupported fails loudly in ``observation_spec_for_schema``.
    """
    base = observation_spec_for_schema(config.observation_schema_version)
    return replace(
        base,
        categorical_feature_count=config.categorical_feature_count,
        numeric_feature_count=config.numeric_feature_count,
        # Region-trim threading: a converted checkpoint stamps a smaller physical
        # transition region, and every consumer that resolves its spec from the
        # checkpoint (collectors, trainer, evals, online client) then produces and
        # expects trimmed arrays automatically. Inert for existing artifacts (the
        # parsed default is the schema's full region).
        transition_token_count=config.transition_token_count,
    )


def category_vocab_from_model_config(
    config: TransformerPolicyConfig, showdown_root: "str | PathLike[str] | Path"
) -> "CategoryVocabulary":
    """Encode-time category vocabulary a checkpoint's observations were trained under.

    The THIRD axis of checkpoint-driven encode resolution, alongside
    :func:`feature_masks_from_model_config` and :func:`observation_spec_from_model_config`.
    It was the axis nobody latched, and it is the one that silently mis-indexes embeddings.

    The vocabulary is a POSITIONAL list — row = index + 1 — so a token inserted in the
    middle renumbers every token after it. The model's embedding rows were learned against
    the positions in force at TRAINING time. Re-deriving the enumeration from the build is
    therefore correct only for a model the build itself created; for any older checkpoint it
    hands the encoder a map that resolves the same string to a row the model learned as
    something else. Measured on 2026-07-29: both 5M checkpoints trained on 1216 tokens while
    the build had grown to 1217 (``volatile:solarbeam`` inserted at index 1204), shifting the
    13 volatile tokens after it.

    ``showdown_root`` supplies only the ALIASES (cosmetic formes, dynamic-power moves), which
    are a build-side *mapping onto* rows rather than an enumeration of them: every alias is
    resolved through this vocabulary's own token index, and one whose base is absent from the
    checkpoint's tokens is dropped rather than inventing a row (``CategoryVocabulary.__post_init__``).
    So aliases cannot shift a trained row; only ``tokens`` can, and those come from the checkpoint.
    """
    from .category_vocab import CategoryVocabulary
    from .observation import (
        FEATURE_PACK_OBSERVATION_SCHEMA_VERSIONS,
        TURN_MERGED_OBSERVATION_SCHEMA_VERSIONS,
    )
    from .randbat_vocab import gen3_category_string_aliases

    # getattr, not attribute access: a config-shaped stub without the field must get the
    # explanatory error below rather than an AttributeError from a different layer.
    tokens = tuple(str(token) for token in (getattr(config, "category_vocab", ()) or ()))
    if not tokens:
        raise ValueError(
            "checkpoint has no stamped category_vocab; refusing to fall back to the build's "
            "enumeration (that is the row-drift bug this function exists to prevent). "
            "TransformerPolicyConfig.__post_init__ requires category_vocab on every valid "
            "config, so this indicates a hand-built or corrupted config."
        )
    return CategoryVocabulary(
        tokens=tokens,
        oov_buckets=int(getattr(config, "category_oov_buckets", 0) or 0),
        aliases=gen3_category_string_aliases(
            showdown_root,
            include_turn_merged=(
                getattr(config, "observation_schema_version", "")
                in TURN_MERGED_OBSERVATION_SCHEMA_VERSIONS
            ),
            include_feature_pack_v4=(
                getattr(config, "observation_schema_version", "")
                in FEATURE_PACK_OBSERVATION_SCHEMA_VERSIONS
            ),
        ),
    )


def transformer_model_configs_from_policies(policies: Iterable[Any]) -> tuple[TransformerPolicyConfig, ...]:
    """Model configs of every transformer-backed policy in ``policies`` (duck-typed sweep).

    Non-neural policies (scripted, linear, ...) contribute nothing — they read legal masks and
    metadata, not the observation tensors, so encode-time masks cannot affect them.
    """
    configs: list[TransformerPolicyConfig] = []
    for policy in policies:
        result = getattr(policy, "result", None)
        config = getattr(result, "model_config", None)
        if isinstance(config, TransformerPolicyConfig):
            configs.append(config)
    return tuple(configs)


def _refuse_declared_law(payload: Mapping[str, Any]) -> None:
    """The legacy checkpoint loader admits no artefact that declares a set-posterior law. Its model config keeps only the
    fields it knows (``TransformerPolicyConfig.from_dict``), so a declared law would be dropped silently and the
    checkpoint served by the Python reader, which does not thread the law (showdown.PythonLawNotThreaded). The
    authoritative provenance is read here, before that lossy conversion: the payload, its model config and any
    metadata mapping it carries. Lifted only by threading the law into the Python reader and passing the
    observation-parity leg with the Python view fully gated."""
    from .posterior_law_flag import KEY, SHA_KEY
    from .showdown import require_serving_law_threaded
    documents = [("checkpoint payload", payload)]
    for name in ("model_config", "metadata", "training_config"):
        value = payload.get(name) if isinstance(payload, Mapping) else None
        if isinstance(value, Mapping):
            documents.append((f"checkpoint {name}", value))
    for where, document in documents:
        declared = document.get(KEY)
        if declared is None and document.get(SHA_KEY) is not None:
            declared = f"(hash {document.get(SHA_KEY)})"
        require_serving_law_threaded(declared, context=f"legacy checkpoint loader ({where})")


def parse_transformer_model_config(payload: Mapping[str, Any]) -> TransformerPolicyConfig:
    """Validate the schema and extract the model config from an ALREADY-LOADED payload.

    Split out of ``load_transformer_model_config`` so a caller that needs a second field from
    the same checkpoint (the engine-search calibration fence needs
    ``value_calibration_transform``) can read one payload instead of calling ``torch.load``
    twice on a multi-megabyte file. The schema check stays here so it cannot be skipped by
    the shorter path.
    """
    if not is_supported_neural_policy_schema_version(payload.get("schema_version")):
        raise ValueError(f"Unsupported neural policy schema: {payload.get('schema_version')!r}.")
    _refuse_declared_law(payload)
    model_config = TransformerPolicyConfig.from_dict(payload["model_config"])
    expected_schema = neural_policy_schema_version_for_model_config(model_config)
    if payload.get("schema_version") != expected_schema:
        raise ValueError(
            f"Neural policy schema {payload.get('schema_version')!r} does not match its value-head "
            f"architecture (expected {expected_schema!r}). Refusing a checkpoint that an older "
            "reader could reload with a fresh random head."
        )
    return model_config


def load_transformer_checkpoint_payload(path: str | PathLike[str] | Path) -> Mapping[str, Any]:
    """The raw weights-only checkpoint payload.

    A named seam so a caller needing more than one field (engine-search reads the model config
    AND `value_calibration_transform`) loads the file once, and so tests can stub the whole
    read coherently instead of stubbing one field and leaving another reading real bytes.
    """
    torch_module = require_torch()
    return torch_module.load(Path(path), map_location="cpu", weights_only=True)


def load_transformer_model_config(path: str | PathLike[str] | Path) -> TransformerPolicyConfig:
    """Load ONLY the model config from a checkpoint (cheap provenance/mask inspection)."""
    return parse_transformer_model_config(load_transformer_checkpoint_payload(path))


class FreshValueHeadWarning(RuntimeWarning):
    """A checkpoint's value head could not be loaded and is UNTRAINED.

    Named so a caller can promote it: `warnings.simplefilter("error", FreshValueHeadWarning)`.
    """


def load_state_dict_allowing_fresh_value_head(model: Any, state_dict: Mapping[str, Any]) -> list[str]:
    """Load a checkpoint, tolerating a value-head change and nothing else.

    The V1 mechanism is a **rename**, not a reshape: ``nn.Linear`` stores ``value_head.weight``
    while ``nn.Sequential`` stores ``value_head.0.weight``, so no key appears in both and the
    tolerated difference is missing/unexpected KEYS. An earlier revision of this docstring said
    "SHAPE change", and an earlier gate keyed on one -- which refused the very case this
    function exists to allow.

    The Phase 3 V1 arm replaces the incumbent ``nn.Linear(embedding_dim, 1)`` value head with a
    2-layer MLP, so its parameter names and shapes differ from every existing checkpoint while
    the trunk is byte-identical. A strict ``load_state_dict`` refuses that outright.
    ``strict=False`` does NOT accept it either -- torch collects size mismatches into
    ``error_msgs`` and raises regardless of ``strict``, which an earlier version of this
    docstring got wrong when it claimed ``strict=False`` would "silently absorb a changed
    embedding width". What ``strict=False`` DOES absorb is a RENAMED tensor: missing and
    unexpected keys are reported and ignored, so a renamed trunk parameter arrives as a
    slightly worse training curve rather than an error. So the tolerance here is scoped:

      * when the checkpoint carries any ``value_head.`` tensor, value-head keys that are
        missing, unexpected, or reshaped are dropped and left at fresh initialisation, and
        their names are RETURNED so a caller can log them rather than discover them from a
        training curve;
      * when the checkpoint carries NO value-head tensor at all -- a truncated write, a partial
        converter -- everything raises, preserving the safety net ``main`` has;
      * any other missing or unexpected key, or any non-value-head shape mismatch, still
        raises.

    Returns the list of value-head parameter names that were reinitialised (empty on an
    ordinary load, so an unchanged head cannot silently become a fresh one).
    """
    own = model.state_dict()
    reinit: list[str] = []
    filtered = dict(state_dict)
    # `value_head.` WITH the dot: `startswith("value_head")` also swallowed a junk key merely
    # beginning with that string, e.g. `value_head_backdoor_trunk.weight`.
    prefix = "value_head."
    for name, tensor in list(state_dict.items()):
        if name not in own:
            continue
        if tuple(own[name].shape) == tuple(getattr(tensor, "shape", ())):
            continue
        if not name.startswith(prefix):
            raise ValueError(
                f"REFUSING to load: {name!r} has shape {tuple(getattr(tensor, 'shape', ()))} in "
                f"the checkpoint and {tuple(own[name].shape)} in the model. Only value-head "
                "shape changes are tolerated (the Phase 3 V1 arm); a mismatch anywhere else is "
                "a checkpoint-contract break and must not be silently absorbed."
            )
        filtered.pop(name)
        reinit.append(name)
    missing = [n for n in own if n not in filtered]
    unexpected = [n for n in filtered if n not in own]
    # The discriminator is whether the CHECKPOINT CARRIES A VALUE HEAD AT ALL, not whether a
    # shape mismatch was observed. In the real V1 case the keys are RENAMED, not reshaped --
    # `nn.Linear` stores `value_head.weight` while `nn.Sequential` stores `value_head.0.weight`
    # -- so no key appears in both and there is no shape mismatch to see. My first attempt at
    # this gate keyed on a shape mismatch and refused exactly the case it exists to allow.
    #
    # A checkpoint that simply LACKS a value head (truncated write, partial converter,
    # hand-built payload) has no `value_head.*` keys at all, which is the case `main` catches
    # with "Missing key(s)" and this function must keep catching.
    ckpt_carries_head = any(n.startswith(prefix) for n in state_dict)
    exempt = prefix if ckpt_carries_head else None
    bad_missing = [n for n in missing if not (exempt and n.startswith(exempt))]
    bad_unexpected = [n for n in unexpected if not (exempt and n.startswith(exempt))]
    if bad_missing or bad_unexpected:
        raise ValueError(
            f"REFUSING to load: missing={bad_missing} unexpected={bad_unexpected}. Value-head "
            "keys may differ only when the checkpoint carries a value-head tensor whose SHAPE "
            "differs or is renamed (a deliberate head change); the checkpoint here carries "
            f"value-head tensors: {ckpt_carries_head}."
        )
    reinit += [n for n in missing if exempt and n.startswith(exempt)]
    model.load_state_dict(filtered, strict=False)
    return sorted(set(reinit))


def load_transformer_checkpoint(path: str | PathLike[str] | Path, *, map_location: str | Any | None = None) -> tuple[Any, TransformerTrainingResult]:
    torch_module = require_torch()
    payload = torch_module.load(Path(path), map_location=map_location, weights_only=True)
    model_config = parse_transformer_model_config(payload)
    # Forward-compat: a checkpoint written by a newer trainer may carry training
    # config fields this build does not know (e.g. batch_replay). They describe
    # HOW the checkpoint was trained, never how to serve it, so drop them
    # instead of failing the load — a batch_replay checkpoint crashed every
    # older loader in the serving/eval path (infsvc /reload, foul-play probes).
    training_payload = dict(payload["training_config"])
    known_fields = {field.name for field in dataclass_fields(TransformerTrainingConfig)}
    training_payload = {key: value for key, value in training_payload.items() if key in known_fields}
    training_config = TransformerTrainingConfig(**training_payload)
    model = EntityTokenTransformerPolicy(model_config)
    reinitialised = load_state_dict_allowing_fresh_value_head(model, payload["state_dict"])
    if reinitialised:
        # LOUD, because this is the only signal that a head is untrained. Review found the
        # return value discarded here, which meant the documented mitigation ("names returned
        # so a caller can log them") existed nowhere in the repo, and every consumer -- the
        # warm-start path, self-play, the bridge, five eval paths and export_model -- inherited
        # a silently random value head.
        import warnings  # noqa: PLC0415

        # A NAMED subclass, so a caller can promote it to an error
        # (`simplefilter("error", FreshValueHeadWarning)`) without dragging in every unrelated
        # RuntimeWarning -- the pattern EngineSearchFallbackWarning already uses here.
        #
        # The dedupe is broken by putting the PATH in the message, not by forcing a filter.
        # `warnings.warn` under the default action keys on (text, category, module, lineno), so
        # an identical message warned ONCE across a scoring sweep and went silent for every
        # later checkpoint -- exactly the scenario this text names. A first attempt at that fix
        # called `simplefilter("always", ...)` inside this function, which is both rude (a
        # library mutating global filters) and self-defeating: it OVERRODE a caller's
        # `simplefilter("error", ...)` and made the warning unpromotable, which its own test
        # caught.
        warnings.warn(
            f"value head reinitialised on load from {path!r} ({len(reinitialised)} tensors: "
            f"{reinitialised}). These parameters are UNTRAINED. Expected only for a deliberate "
            "head-capacity change; if you are scoring or exporting this checkpoint, the value "
            "output is random.",
            FreshValueHeadWarning,
            stacklevel=2,
        )
    if map_location is not None:
        model.to(map_location)
    value_calibration_payload = payload.get("value_calibration_transform")
    result = TransformerTrainingResult(
        model_config=model_config,
        training_config=training_config,
        epochs=tuple(
            TransformerEpochMetrics(
                epoch=int(metrics["epoch"]),
                examples=int(metrics["examples"]),
                loss=float(metrics["loss"]),
                policy_loss=float(metrics["policy_loss"]),
                policy_accuracy=float(metrics["policy_accuracy"]),
                search_policy_loss=_optional_float(metrics.get("search_policy_loss")),
                search_policy_weight_sum=_optional_float(metrics.get("search_policy_weight_sum")),
                search_policy_examples=_optional_int(metrics.get("search_policy_examples")),
                search_value_examples=_optional_int(metrics.get("search_value_examples")),
                value_loss=_optional_float(metrics.get("value_loss")),
                value_ranking_loss=_optional_float(metrics.get("value_ranking_loss")),
                value_ranking_pairs=_optional_int(metrics.get("value_ranking_pairs")),
                opponent_loss=_optional_float(metrics.get("opponent_loss")),
                opponent_accuracy=_optional_float(metrics.get("opponent_accuracy")),
                action_family_loss=_optional_float(metrics.get("action_family_loss")),
                action_family_accuracy=_optional_float(metrics.get("action_family_accuracy")),
                switch_target_loss=_optional_float(metrics.get("switch_target_loss")),
                switch_target_accuracy=_optional_float(metrics.get("switch_target_accuracy")),
                ppo_valid_examples=_optional_int(metrics.get("ppo_valid_examples")),
                ppo_valid_fraction=_optional_float(metrics.get("ppo_valid_fraction")),
                ppo_advantage_mean=_optional_float(metrics.get("ppo_advantage_mean")),
                ppo_advantage_std=_optional_float(metrics.get("ppo_advantage_std")),
                ppo_ratio_mean=_optional_float(metrics.get("ppo_ratio_mean")),
                ppo_approx_kl=_optional_float(metrics.get("ppo_approx_kl")),
                ppo_kl_outliers=_optional_int(metrics.get("ppo_kl_outliers")),
                value_explained_variance=_optional_float(metrics.get("value_explained_variance")),
                ppo_clip_fraction=_optional_float(metrics.get("ppo_clip_fraction")),
                ppo_value_clip_eligible_examples=_optional_int(metrics.get("ppo_value_clip_eligible_examples")),
                ppo_value_clip_fraction=_optional_float(metrics.get("ppo_value_clip_fraction")),
                ppo_entropy=_optional_float(metrics.get("ppo_entropy")),
                gradient_norm_pre_clip_mean=_optional_float(metrics.get("gradient_norm_pre_clip_mean")),
                gradient_norm_pre_clip_max=_optional_float(metrics.get("gradient_norm_pre_clip_max")),
                gradient_norm_samples=_optional_int(metrics.get("gradient_norm_samples")),
                gradient_clipped_fraction=_optional_float(metrics.get("gradient_clipped_fraction")),
                learning_rate=_optional_float(metrics.get("learning_rate")),
                batches=_optional_int(metrics.get("batches")),
                elapsed_seconds=_optional_float(metrics.get("elapsed_seconds")),
                batch_load_elapsed_seconds=_optional_float(metrics.get("batch_load_elapsed_seconds")),
                tensorize_elapsed_seconds=_optional_float(metrics.get("tensorize_elapsed_seconds")),
                model_forward_elapsed_seconds=_optional_float(metrics.get("model_forward_elapsed_seconds")),
                loss_elapsed_seconds=_optional_float(metrics.get("loss_elapsed_seconds")),
                backward_elapsed_seconds=_optional_float(metrics.get("backward_elapsed_seconds")),
                optimizer_step_elapsed_seconds=_optional_float(metrics.get("optimizer_step_elapsed_seconds")),
                average_batch_elapsed_seconds=_optional_float(metrics.get("average_batch_elapsed_seconds")),
                examples_per_second=_optional_float(metrics.get("examples_per_second")),
            )
            for metrics in payload.get("epochs", ())
        ),
        value_calibration_transform=(
            ValueCalibrationTransform.from_dict(value_calibration_payload)
            if isinstance(value_calibration_payload, Mapping)
            else None
        ),
        belief_set_source_hash=(
            str(payload["belief_set_source_hash"]) if payload.get("belief_set_source_hash") else None
        ),
        value_calibration_source_checkpoint_sha256=(
            str(payload["value_calibration_source_checkpoint_sha256"])
            if payload.get("value_calibration_source_checkpoint_sha256")
            else None
        ),
    )
    return model, result


def require_compatible_transformer_value_checkpoint(
    *,
    policy_checkpoint: str | PathLike[str] | Path,
    policy_result: TransformerTrainingResult,
    value_checkpoint: str | PathLike[str] | Path,
    value_result: TransformerTrainingResult,
) -> dict[str, object]:
    """Ensure a leaf-only checkpoint cannot change the policy observation contract."""

    if policy_result.model_config != value_result.model_config:
        raise ValueError(
            "value checkpoint model config must exactly match the policy checkpoint: "
            f"{value_checkpoint} is incompatible with {policy_checkpoint}."
        )
    if policy_result.belief_set_source_hash != value_result.belief_set_source_hash:
        raise ValueError(
            "value checkpoint belief-set provenance must match the policy checkpoint: "
            f"{value_checkpoint} is incompatible with {policy_checkpoint}."
        )
    transform = value_result.value_calibration_transform
    if transform is None:
        raise ValueError(
            "value checkpoint has no calibration transform; explicit leaf checkpoints must be "
            "frozen calibrated copies."
        )
    policy_sha256 = checkpoint_file_sha256(policy_checkpoint)
    source_sha256 = value_result.value_calibration_source_checkpoint_sha256
    if source_sha256 is None:
        raise ValueError(
            "value checkpoint has no calibrated-copy source provenance; recreate it with "
            "the value-calibration command before using it for leaf evaluation."
        )
    if source_sha256 != policy_sha256:
        raise ValueError(
            "value checkpoint calibrated-copy source hash does not match the policy checkpoint: "
            f"{value_checkpoint} is incompatible with {policy_checkpoint}."
        )
    value_sha256 = checkpoint_file_sha256(value_checkpoint)
    return {
        "policy_checkpoint": str(Path(policy_checkpoint).resolve(strict=False)),
        "policy_checkpoint_sha256": policy_sha256,
        "value_checkpoint": str(Path(value_checkpoint).resolve(strict=False)),
        "value_checkpoint_sha256": value_sha256,
        "value_calibration_source_checkpoint_sha256": source_sha256,
        "model_config_match": True,
        "belief_set_source_hash_match": True,
        "value_calibration_transform": transform.to_dict() if transform is not None else None,
    }


@dataclass
class _TorchMetricTotals:
    examples: int = 0
    loss: float = 0.0
    policy_loss: float = 0.0
    policy_correct: int = 0
    value_loss: float = 0.0
    value_ranking_loss: float = 0.0
    value_ranking_pairs: int = 0
    opponent_loss: float = 0.0
    opponent_correct: int = 0
    opponent_examples: int = 0
    action_family_loss: float = 0.0
    action_family_correct: int = 0
    action_family_examples: int = 0
    switch_target_loss: float = 0.0
    switch_target_correct: int = 0
    switch_target_examples: int = 0
    ppo_objective_examples: int = 0
    ppo_valid_examples: int = 0
    ppo_advantage_sum: float = 0.0
    ppo_advantage_square_sum: float = 0.0
    ppo_ratio_sum: float = 0.0
    ppo_kl_sum: float = 0.0
    ppo_kl_outliers: int = 0
    ppo_clip_count: int = 0
    ppo_value_clip_eligible_examples: int = 0
    ppo_value_clip_count: int = 0
    ppo_entropy_sum: float = 0.0
    gradient_norm_pre_clip_sum: float = 0.0
    gradient_norm_pre_clip_max: float = 0.0
    gradient_norm_samples: int = 0
    gradient_clip_count: int = 0
    value_ev_examples: int = 0
    value_ev_target_sum: float = 0.0
    value_ev_target_square_sum: float = 0.0
    value_ev_residual_sum: float = 0.0
    value_ev_residual_square_sum: float = 0.0

    search_policy_loss_sum: float = 0.0
    search_policy_weight_sum: float | None = None
    search_policy_examples: int | None = None
    search_value_examples: int | None = None

    def add(self, batch_size: int, pieces: Mapping[str, float | int]) -> None:
        if "search_policy_weight_sum" in pieces:
            self.search_policy_weight_sum = (self.search_policy_weight_sum or 0) + float(pieces["search_policy_weight_sum"])
            self.search_policy_loss_sum += float(pieces["search_policy_loss_sum"])
            self.search_policy_examples = (self.search_policy_examples or 0) + int(pieces["search_policy_examples"])
        if "search_value_examples" in pieces:
            self.search_value_examples = (self.search_value_examples or 0) + int(pieces["search_value_examples"])
        self.examples += batch_size
        self.loss += float(pieces["loss"]) * batch_size
        self.policy_loss += float(pieces["policy_loss"]) * batch_size
        self.policy_correct += int(pieces["policy_correct"])
        self.value_loss += float(pieces["value_loss"]) * batch_size
        value_ranking_pairs = int(pieces.get("value_ranking_pairs", 0))
        if value_ranking_pairs:
            self.value_ranking_pairs += value_ranking_pairs
            self.value_ranking_loss += float(pieces.get("value_ranking_loss", 0.0)) * value_ranking_pairs
        opponent_examples = int(pieces["opponent_examples"])
        if opponent_examples:
            self.opponent_examples += opponent_examples
            self.opponent_loss += float(pieces["opponent_loss"]) * opponent_examples
            self.opponent_correct += int(pieces["opponent_correct"])
        action_family_examples = int(pieces["action_family_examples"])
        if action_family_examples:
            self.action_family_examples += action_family_examples
            self.action_family_loss += float(pieces["action_family_loss"]) * action_family_examples
            self.action_family_correct += int(pieces["action_family_correct"])
        switch_target_examples = int(pieces["switch_target_examples"])
        if switch_target_examples:
            self.switch_target_examples += switch_target_examples
            self.switch_target_loss += float(pieces["switch_target_loss"]) * switch_target_examples
            self.switch_target_correct += int(pieces["switch_target_correct"])
        self.ppo_objective_examples += int(pieces["ppo_objective_examples"])
        ppo_valid_examples = int(pieces["ppo_valid_examples"])
        if ppo_valid_examples:
            self.ppo_valid_examples += ppo_valid_examples
            self.ppo_advantage_sum += float(pieces["ppo_advantage_sum"])
            self.ppo_advantage_square_sum += float(pieces["ppo_advantage_square_sum"])
            self.ppo_ratio_sum += float(pieces["ppo_ratio_sum"])
            self.ppo_kl_sum += float(pieces.get("ppo_kl_sum", 0.0))
            self.ppo_kl_outliers += int(pieces.get("ppo_kl_outliers", 0))
            self.ppo_clip_count += int(pieces["ppo_clip_count"])
            self.ppo_entropy_sum += float(pieces["ppo_entropy_sum"])
        self.ppo_value_clip_eligible_examples += int(pieces.get("ppo_value_clip_eligible_examples", 0))
        self.ppo_value_clip_count += int(pieces.get("ppo_value_clip_count", 0))
        gradient_norm_samples = int(pieces.get("gradient_norm_samples", 0))
        if gradient_norm_samples:
            self.gradient_norm_pre_clip_sum += float(pieces["gradient_norm_pre_clip_sum"])
            self.gradient_norm_pre_clip_max = max(
                self.gradient_norm_pre_clip_max,
                float(pieces["gradient_norm_pre_clip_max"]),
            )
            self.gradient_norm_samples += gradient_norm_samples
            self.gradient_clip_count += int(pieces.get("gradient_clip_count", 0))
        value_ev_examples = int(pieces.get("value_ev_examples", 0))
        if value_ev_examples:
            self.value_ev_examples += value_ev_examples
            self.value_ev_target_sum += float(pieces["value_ev_target_sum"])
            self.value_ev_target_square_sum += float(pieces["value_ev_target_square_sum"])
            self.value_ev_residual_sum += float(pieces["value_ev_residual_sum"])
            self.value_ev_residual_square_sum += float(pieces["value_ev_residual_square_sum"])

    def to_epoch_metrics(
        self,
        epoch: int,
        *,
        learning_rate: float | None = None,
        timing: Mapping[str, float | int] | None = None,
    ) -> TransformerEpochMetrics:
        ppo_advantage_mean = None
        ppo_advantage_std = None
        ppo_ratio_mean = None
        ppo_approx_kl = None
        ppo_kl_outliers = None
        value_explained_variance = None
        ppo_clip_fraction = None
        ppo_value_clip_fraction = None
        ppo_entropy = None
        gradient_norm_pre_clip_mean = None
        gradient_norm_pre_clip_max = None
        gradient_clipped_fraction = None
        if self.ppo_value_clip_eligible_examples:
            ppo_value_clip_fraction = (
                self.ppo_value_clip_count / self.ppo_value_clip_eligible_examples
            )
        if self.ppo_valid_examples:
            ppo_advantage_mean = self.ppo_advantage_sum / self.ppo_valid_examples
            ppo_advantage_variance = max(
                0.0,
                (self.ppo_advantage_square_sum / self.ppo_valid_examples) - (ppo_advantage_mean**2),
            )
            ppo_advantage_std = math.sqrt(ppo_advantage_variance)
            ppo_ratio_mean = self.ppo_ratio_sum / self.ppo_valid_examples
            ppo_approx_kl = self.ppo_kl_sum / self.ppo_valid_examples
            ppo_kl_outliers = self.ppo_kl_outliers
            ppo_clip_fraction = self.ppo_clip_count / self.ppo_valid_examples
            ppo_entropy = self.ppo_entropy_sum / self.ppo_valid_examples
        if self.value_ev_examples > 1:
            ev_target_mean = self.value_ev_target_sum / self.value_ev_examples
            ev_residual_mean = self.value_ev_residual_sum / self.value_ev_examples
            ev_target_variance = max(
                0.0,
                (self.value_ev_target_square_sum / self.value_ev_examples) - (ev_target_mean**2),
            )
            ev_residual_variance = max(
                0.0,
                (self.value_ev_residual_square_sum / self.value_ev_examples) - (ev_residual_mean**2),
            )
            # Undefined when the targets carry no variance (nothing to explain); left None
            # rather than reported as a perfect or zero score.
            if ev_target_variance > 0.0:
                value_explained_variance = 1.0 - (ev_residual_variance / ev_target_variance)
        if self.gradient_norm_samples:
            gradient_norm_pre_clip_mean = self.gradient_norm_pre_clip_sum / self.gradient_norm_samples
            gradient_norm_pre_clip_max = self.gradient_norm_pre_clip_max
            gradient_clipped_fraction = self.gradient_clip_count / self.gradient_norm_samples
        timing_payload = dict(timing or {})
        return TransformerEpochMetrics(
            search_policy_loss=(self.search_policy_loss_sum / max(self.search_policy_weight_sum, 1.0)
                                if self.search_policy_weight_sum is not None else None),
            search_policy_weight_sum=self.search_policy_weight_sum,
            search_policy_examples=self.search_policy_examples,
            search_value_examples=self.search_value_examples,
            epoch=epoch,
            examples=self.examples,
            loss=self.loss / self.examples,
            policy_loss=self.policy_loss / self.examples,
            policy_accuracy=self.policy_correct / self.examples,
            learning_rate=learning_rate,
            value_loss=self.value_loss / self.examples,
            value_ranking_loss=(
                self.value_ranking_loss / self.value_ranking_pairs if self.value_ranking_pairs else None
            ),
            value_ranking_pairs=self.value_ranking_pairs if self.value_ranking_pairs else None,
            opponent_loss=(self.opponent_loss / self.opponent_examples) if self.opponent_examples else None,
            opponent_accuracy=(self.opponent_correct / self.opponent_examples) if self.opponent_examples else None,
            action_family_loss=(self.action_family_loss / self.action_family_examples) if self.action_family_examples else None,
            action_family_accuracy=(self.action_family_correct / self.action_family_examples) if self.action_family_examples else None,
            switch_target_loss=(self.switch_target_loss / self.switch_target_examples) if self.switch_target_examples else None,
            switch_target_accuracy=(self.switch_target_correct / self.switch_target_examples) if self.switch_target_examples else None,
            ppo_valid_examples=self.ppo_valid_examples if self.ppo_objective_examples else None,
            ppo_valid_fraction=(self.ppo_valid_examples / self.ppo_objective_examples) if self.ppo_objective_examples else None,
            ppo_advantage_mean=ppo_advantage_mean,
            ppo_advantage_std=ppo_advantage_std,
            ppo_ratio_mean=ppo_ratio_mean,
            ppo_approx_kl=ppo_approx_kl,
            ppo_kl_outliers=ppo_kl_outliers,
            value_explained_variance=value_explained_variance,
            ppo_clip_fraction=ppo_clip_fraction,
            ppo_value_clip_eligible_examples=(
                self.ppo_value_clip_eligible_examples if self.ppo_objective_examples else None
            ),
            ppo_value_clip_fraction=ppo_value_clip_fraction,
            ppo_entropy=ppo_entropy,
            gradient_norm_pre_clip_mean=gradient_norm_pre_clip_mean,
            gradient_norm_pre_clip_max=gradient_norm_pre_clip_max,
            gradient_norm_samples=self.gradient_norm_samples if self.gradient_norm_samples else None,
            gradient_clipped_fraction=gradient_clipped_fraction,
            batches=_optional_int_from_mapping(timing_payload, "batches"),
            elapsed_seconds=_optional_float_from_mapping(timing_payload, "elapsed_seconds"),
            batch_load_elapsed_seconds=_optional_float_from_mapping(timing_payload, "batch_load_elapsed_seconds"),
            tensorize_elapsed_seconds=_optional_float_from_mapping(timing_payload, "tensorize_elapsed_seconds"),
            model_forward_elapsed_seconds=_optional_float_from_mapping(timing_payload, "model_forward_elapsed_seconds"),
            loss_elapsed_seconds=_optional_float_from_mapping(timing_payload, "loss_elapsed_seconds"),
            backward_elapsed_seconds=_optional_float_from_mapping(timing_payload, "backward_elapsed_seconds"),
            optimizer_step_elapsed_seconds=_optional_float_from_mapping(timing_payload, "optimizer_step_elapsed_seconds"),
            average_batch_elapsed_seconds=_optional_float_from_mapping(timing_payload, "average_batch_elapsed_seconds"),
            examples_per_second=_optional_float_from_mapping(timing_payload, "examples_per_second"),
        )


def _optional_float_from_mapping(mapping: Mapping[str, float | int], key: str) -> float | None:
    value = mapping.get(key)
    if value is None:
        return None
    return float(value)


def _optional_int_from_mapping(mapping: Mapping[str, float | int], key: str) -> int | None:
    value = mapping.get(key)
    if value is None:
        return None
    return int(value)


def _decayed_learning_rate(base_learning_rate: float, schedule: str, progress: float) -> float:
    if schedule == CONSTANT_LEARNING_RATE_SCHEDULE:
        return float(base_learning_rate)
    return float(base_learning_rate) / (((8.0 * float(progress)) + 1.0) ** 1.5)


def learning_rate_for_progress(
    *,
    base_learning_rate: float,
    schedule: str,
    progress: float,
    warmup_progress: float = 0.0,
    resume_warmup_start_progress: "float | None" = None,
    resume_warmup_end_progress: "float | None" = None,
    resume_warmup_start_lr: "float | None" = None,
) -> float:
    """The scheduled learning rate at `progress`, with two DISTINCT warmup shapes.

    ``warmup_progress`` is the COLD-START ramp: 0 -> scheduled, over [0, warmup_progress].

    The ``resume_warmup_*`` triple is the WARM-RESUME ramp, and it exists because the
    cold-start one structurally cannot express a resume. A run continuing from 10M games
    against a widened 20M denominator starts at progress 0.5, so the cold-start branch
    (`progress < warmup_progress`) never fires for any sane window -- passing
    `--learning-rate-warmup-progress 0.01` for "200k games of warmup" yields the SAME learning
    rate as passing nothing, and the rendered command looks correct while the run takes the
    full 2.4x step cold. Making it fire would need warmup_progress > 0.5, which ramps from ZERO
    across half the schedule. The two shapes are therefore kept separate rather than one being
    bent to cover both.

    The resume ramp interpolates linearly from `resume_warmup_start_lr` -- the rate the
    checkpoint was actually last trained at, typically the OLD schedule's floor -- to the new
    schedule's value at `resume_warmup_end_progress`, and is continuous there by construction.

    A `progress` BELOW the window start RAISES rather than falling through to the schedule.
    Falling through would take the full cold step silently, which is the failure this mechanism
    exists to remove; and a resumed run's progress only advances from where the window was
    derived, so being below it means the window does not describe this run. Note the direction
    of that change: the condition used to yield a running job at the wrong rate, and now yields
    a job that refuses to start.
    """
    if base_learning_rate <= 0.0 or not math.isfinite(base_learning_rate):
        raise ValueError("base_learning_rate must be positive and finite.")
    if schedule not in LEARNING_RATE_SCHEDULES:
        raise ValueError(f"learning_rate_schedule must be one of: {', '.join(LEARNING_RATE_SCHEDULES)}.")
    if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
        raise ValueError("learning rate progress must be finite and between 0 and 1.")
    if not math.isfinite(warmup_progress) or not 0.0 <= warmup_progress <= 1.0:
        raise ValueError("warmup_progress must be finite and between 0 and 1.")
    resume_args = (
        resume_warmup_start_progress,
        resume_warmup_end_progress,
        resume_warmup_start_lr,
    )
    if any(a is not None for a in resume_args):
        if any(a is None for a in resume_args):
            raise ValueError(
                "resume_warmup_start_progress, resume_warmup_end_progress and "
                "resume_warmup_start_lr must be given together."
            )
        if warmup_progress > 0.0:
            # A run is either a cold start or a warm resume, never both. Silently applying one
            # while the operator configured the other is the failure this parameter exists to
            # prevent, so refuse instead of picking.
            raise ValueError(
                "warmup_progress (cold start) and the resume_warmup_* triple (warm resume) are "
                "mutually exclusive."
            )
        for name, value in zip(
            ("resume_warmup_start_progress", "resume_warmup_end_progress"), resume_args[:2]
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1.")
        if not resume_warmup_start_progress < resume_warmup_end_progress:
            raise ValueError(
                "resume_warmup_end_progress must be strictly greater than "
                "resume_warmup_start_progress."
            )
        if not math.isfinite(resume_warmup_start_lr) or resume_warmup_start_lr <= 0.0:
            raise ValueError("resume_warmup_start_lr must be positive and finite.")
        if progress < resume_warmup_start_progress:
            # Falling through here would take the FULL cold step, silently -- the exact class
            # this ramp exists to remove, reintroduced one branch over. A resumed run's progress
            # only advances from the point the window was derived at, so being below the window
            # means the window and the run disagree about where the lineage is (a rolled-back
            # checkpoint, or a window re-derived from an earlier iteration). There is no
            # legitimate case for it.
            raise ValueError(
                f"progress {progress!r} is below resume_warmup_start_progress "
                f"{resume_warmup_start_progress!r}: the warm-resume window does not describe "
                "this run's position."
            )
        if resume_warmup_start_progress <= progress < resume_warmup_end_progress:
            target = _decayed_learning_rate(
                base_learning_rate, schedule, resume_warmup_end_progress
            )
            span = resume_warmup_end_progress - resume_warmup_start_progress
            fraction = (float(progress) - resume_warmup_start_progress) / span
            return float(resume_warmup_start_lr) + fraction * (
                target - float(resume_warmup_start_lr)
            )
    # Linear warmup (WS-D): over [0, warmup_progress] ramp 0 -> the scheduled value at
    # warmup_progress, then follow the normal decay. Continuous at the boundary. warmup_progress=0
    # disables it (legacy behavior). Standard at ~50M+ to avoid the cold-start clip spikes we saw.
    if warmup_progress > 0.0 and progress < warmup_progress:
        target = _decayed_learning_rate(base_learning_rate, schedule, warmup_progress)
        return target * (float(progress) / float(warmup_progress))
    return _decayed_learning_rate(base_learning_rate, schedule, progress)


def _learning_rate_for_epoch(config: TransformerTrainingConfig, epoch: int) -> float:
    if epoch < 1 or epoch > config.epochs:
        raise ValueError("epoch is outside the configured training range.")
    if config.epochs == 1:
        progress = config.learning_rate_progress_start
    else:
        fraction = (epoch - 1) / (config.epochs - 1)
        progress = config.learning_rate_progress_start + (
            (config.learning_rate_progress_end - config.learning_rate_progress_start) * fraction
        )
    return learning_rate_for_progress(
        base_learning_rate=config.learning_rate,
        schedule=config.learning_rate_schedule,
        progress=progress,
        warmup_progress=config.learning_rate_warmup_progress,
        resume_warmup_start_progress=config.learning_rate_resume_warmup_start_progress,
        resume_warmup_end_progress=config.learning_rate_resume_warmup_end_progress,
        resume_warmup_start_lr=config.learning_rate_resume_warmup_start_lr,
    )


def _set_optimizer_learning_rate(optimizer: Any, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def _opponent_loss_terms(output: TransformerPolicyOutput, tensors: Mapping[str, Any], config: TransformerTrainingConfig):
    """Auxiliary opponent-action cross-entropy over examples with a recorded opponent label."""
    torch_module = require_torch()
    examples = int(tensors["opponent_action_mask"].sum().item())
    if not examples or not config.opponent_action_loss_weight:
        return None, 0.0, 0, examples
    logits = output.opponent_action_logits[tensors["opponent_action_mask"]]
    targets = tensors["opponent_action_indices"][tensors["opponent_action_mask"]]
    loss = torch_module.nn.functional.cross_entropy(logits, targets)
    correct = int((logits.argmax(dim=1) == targets).sum().item())
    return loss, float(loss.detach().item()), correct, examples


def _transformer_loss(output: TransformerPolicyOutput, tensors: Mapping[str, Any], config: TransformerTrainingConfig) -> tuple[Any, dict[str, float | int]]:
    torch_module = require_torch()
    functional = torch_module.nn.functional
    masked_policy_logits = output.policy_logits.masked_fill(~tensors["legal_action_mask"], -1e9)
    policy_correct = int((masked_policy_logits.argmax(dim=1) == tensors["action_indices"]).sum().item())
    value_targets = _training_value_targets(tensors, config)
    training_weights = _training_sample_weights(tensors)
    value_loss, ppo_value_clip_eligible_examples, ppo_value_clip_count = _value_loss_terms(
        output.value,
        value_targets,
        tensors,
        config,
        training_weights=training_weights,
    )
    # Plateau vitals: critic explained variance. Mirrors the distributed path (see the long
    # comment there for why this is NOT an advantage SNR); computed over the examples the
    # critic trains on, unweighted, and fully detached so it can never enter a gradient.
    value_ev_examples = 0
    value_ev_target_sum = 0.0
    value_ev_target_square_sum = 0.0
    value_ev_residual_sum = 0.0
    value_ev_residual_square_sum = 0.0
    _ev_mask = training_weights > 0
    _ev_count = int(_ev_mask.sum().item())
    if _ev_count:
        _ev_targets = value_targets[_ev_mask].detach()
        _ev_residual = _ev_targets - output.value[_ev_mask].detach()
        value_ev_examples = _ev_count
        value_ev_target_sum = float(_ev_targets.sum().item())
        value_ev_target_square_sum = float((_ev_targets * _ev_targets).sum().item())
        value_ev_residual_sum = float(_ev_residual.sum().item())
        value_ev_residual_square_sum = float((_ev_residual * _ev_residual).sum().item())

    value_ranking_loss, value_ranking_loss_value, value_ranking_pairs = _value_ranking_loss_terms(
        output.value,
        value_targets,
        config,
    )
    ppo_objective_examples = 0
    ppo_valid_examples = 0
    ppo_advantage_sum = 0.0
    ppo_advantage_square_sum = 0.0
    ppo_ratio_sum = 0.0
    ppo_kl_sum = 0.0
    ppo_kl_outliers = 0
    ppo_clip_count = 0
    ppo_entropy_sum = 0.0

    if config.objective == "value-only":
        policy_loss = value_loss * 0.0
        loss = value_loss + (config.value_ranking_loss_weight * value_ranking_loss)
        opponent_loss, opponent_loss_value, opponent_correct, opponent_examples = None, 0.0, 0, 0
        family_loss, family_loss_value, family_correct, family_examples = None, 0.0, 0, 0
        switch_loss, switch_loss_value, switch_correct, switch_examples = None, 0.0, 0, 0
    elif config.objective == "ppo":
        ppo_objective_examples = int(tensors["returns"].numel())
        # Clipped policy-gradient (PPO): importance-weight the chosen action's log-prob by a
        # value-baselined advantage, using the recorded behavior-policy probability. Only
        # examples with a recorded action probability contribute to the policy term.
        log_probs = functional.log_softmax(masked_policy_logits, dim=1)
        chosen_log_prob = log_probs.gather(1, tensors["action_indices"].unsqueeze(1)).squeeze(1)
        # Only examples with a recorded, strictly-positive behavior probability are valid for
        # importance sampling; a zero/missing behavior prob has an undefined ratio, so exclude it.
        mask = (tensors["action_probability_mask"] & (tensors["action_probabilities"] > 0)).float()
        objective_weights = mask * training_weights
        behavior_log_prob = tensors["action_probabilities"].clamp(min=1e-6).log()
        denom = objective_weights.sum().clamp(min=1.0)
        raw_advantage = _ppo_advantages(output, tensors)
        advantage = raw_advantage
        if config.normalize_advantage and int(mask.sum().item()) > 1:
            masked_mean = (advantage * objective_weights).sum() / denom
            masked_var = (((advantage - masked_mean) ** 2) * objective_weights).sum() / denom
            advantage = (advantage - masked_mean) / (masked_var.sqrt() + 1e-8)
        ratio = (chosen_log_prob - behavior_log_prob).exp()
        surrogate = torch_module.min(
            ratio * advantage,
            ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * advantage,
        )
        policy_loss = -(surrogate * objective_weights).sum() / denom
        entropy = -(log_probs.exp() * log_probs).sum(dim=1)
        entropy_mean = (entropy * objective_weights).sum() / denom
        valid_mask = mask.bool()
        ppo_valid_examples = int(valid_mask.sum().item())
        if ppo_valid_examples:
            valid_advantage = raw_advantage[valid_mask]
            valid_ratio = ratio[valid_mask]
            ppo_advantage_sum = float(valid_advantage.sum().detach().item())
            ppo_advantage_square_sum = float((valid_advantage * valid_advantage).sum().detach().item())
            ppo_ratio_sum = float(valid_ratio.sum().detach().item())
            # k3 KL(behavior || current), matching the distributed path exactly, clamp included.
            valid_log_ratio = (chosen_log_prob - behavior_log_prob)[valid_mask].detach()
            _raw_kl = (valid_ratio.detach() - 1.0) - valid_log_ratio
            ppo_kl_outliers = int((_raw_kl > _PPO_KL_SAMPLE_CLAMP).sum().item())
            ppo_kl_sum = float(_raw_kl.clamp(max=_PPO_KL_SAMPLE_CLAMP).sum().item())
            ppo_clip_count = int(
                (
                    (valid_ratio < (1.0 - config.clip_epsilon))
                    | (valid_ratio > (1.0 + config.clip_epsilon))
                ).sum().detach().item()
            )
            ppo_entropy_sum = float(entropy[valid_mask].sum().detach().item())
        loss = (
            policy_loss
            + (config.value_loss_weight * value_loss)
            + (config.value_ranking_loss_weight * value_ranking_loss)
            - (config.entropy_coef * entropy_mean)
        )
    elif config.objective == "reward-weighted":
        per_example_policy_loss = functional.cross_entropy(
            masked_policy_logits,
            tensors["action_indices"],
            reduction="none",
        )
        weights = tensors["returns"].clamp(min=0.0) * _action_family_loss_weights(tensors, config) * training_weights
        denom = weights.sum().clamp(min=1.0)
        policy_loss = (per_example_policy_loss * weights).sum() / denom
        loss = (
            policy_loss
            + (config.value_loss_weight * value_loss)
            + (config.value_ranking_loss_weight * value_ranking_loss)
        )
    else:
        per_example_policy_loss = functional.cross_entropy(
            masked_policy_logits,
            tensors["action_indices"],
            reduction="none",
        )
        weights = _action_family_loss_weights(tensors, config) * training_weights
        policy_loss = (per_example_policy_loss * weights).sum() / weights.sum().clamp(min=1.0)
        loss = (
            policy_loss
            + (config.value_loss_weight * value_loss)
            + (config.value_ranking_loss_weight * value_ranking_loss)
        )

    if config.objective != "value-only":
        opponent_loss, opponent_loss_value, opponent_correct, opponent_examples = _opponent_loss_terms(output, tensors, config)
        if opponent_loss is not None:
            loss = loss + (config.opponent_action_loss_weight * opponent_loss)
        family_loss, family_loss_value, family_correct, family_examples = _action_family_loss_terms(masked_policy_logits, tensors, config)
        if family_loss is not None:
            loss = loss + (config.action_family_loss_weight * family_loss)
        switch_loss, switch_loss_value, switch_correct, switch_examples = _switch_target_loss_terms(masked_policy_logits, tensors, config)
        if switch_loss is not None:
            loss = loss + (config.switch_target_loss_weight * switch_loss)
    search_metrics = {}
    if config.search_policy_loss_weight:
        search_sum, search_denominator = _search_policy_loss_sums(masked_policy_logits, tensors)
        search_policy_loss = search_sum / search_denominator.clamp(min=1.0)
        loss = loss + config.search_policy_loss_weight * search_policy_loss
        search_metrics = {"search_policy_loss": float(search_policy_loss.detach().item()),
                          "search_policy_weight_sum": float(search_denominator.detach().item()),
                          "search_policy_loss_sum": float(search_sum.detach().item()),
                          "search_policy_examples": _search_label_count(tensors, "search_policy_target_mask")}
    if config.search_value_mix_weight:
        search_metrics["search_value_examples"] = _search_label_count(tensors, "search_value_target_mask")
    return loss, {
        **search_metrics,
        "loss": float(loss.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "policy_correct": policy_correct,
        "value_loss": float(value_loss.detach().item()),
        "value_ranking_loss": value_ranking_loss_value,
        "value_ranking_pairs": value_ranking_pairs,
        "opponent_loss": opponent_loss_value,
        "opponent_correct": opponent_correct,
        "opponent_examples": opponent_examples,
        "action_family_loss": family_loss_value,
        "action_family_correct": family_correct,
        "action_family_examples": family_examples,
        "switch_target_loss": switch_loss_value,
        "switch_target_correct": switch_correct,
        "switch_target_examples": switch_examples,
        "ppo_objective_examples": ppo_objective_examples,
        "ppo_valid_examples": ppo_valid_examples,
        "ppo_advantage_sum": ppo_advantage_sum,
        "ppo_advantage_square_sum": ppo_advantage_square_sum,
        "ppo_ratio_sum": ppo_ratio_sum,
        "ppo_kl_sum": ppo_kl_sum,
        "ppo_kl_outliers": ppo_kl_outliers,
        "ppo_clip_count": ppo_clip_count,
        "ppo_value_clip_eligible_examples": ppo_value_clip_eligible_examples,
        "ppo_value_clip_count": ppo_value_clip_count,
        "ppo_entropy_sum": ppo_entropy_sum,
        "value_ev_examples": value_ev_examples,
        "value_ev_target_sum": value_ev_target_sum,
        "value_ev_target_square_sum": value_ev_target_square_sum,
        "value_ev_residual_sum": value_ev_residual_sum,
        "value_ev_residual_square_sum": value_ev_residual_square_sum,
    }


def _search_label_count(tensors, mask_name, *, active=True):
    if not active or mask_name not in tensors:
        return 0
    return int((tensors[mask_name] & (_training_sample_weights(tensors) > 0)).sum().detach().item())


def _search_policy_loss_sums(masked_logits, tensors, *, active=True):
    """Select labels before arithmetic, so masked-out NaNs never enter a loss."""
    zero = masked_logits.sum() * 0.0
    if not active or "search_policy_target_mask" not in tensors:
        return zero, zero
    mask = tensors["search_policy_target_mask"]
    if not bool(mask.any()):
        return zero, zero
    target = tensors["search_policy_targets"][mask].detach()
    log_prob = masked_logits[mask].log_softmax(dim=1)
    weights = _training_sample_weights(tensors)[mask]
    return (-(target * log_prob).sum(dim=1) * weights).sum(), weights.sum()


def _training_value_targets(tensors, config):
    base = _value_targets(tensors, config.objective)
    if not config.search_value_mix_weight or "search_value_target_mask" not in tensors:
        return base
    mask = tensors["search_value_target_mask"]
    if not bool(mask.any()):
        return base
    blended = base.clone()
    mix = config.search_value_mix_weight
    blended[mask] = (1.0 - mix) * base[mask] + mix * tensors["search_value_targets"][mask].detach()
    return blended


def _value_targets(tensors: Mapping[str, Any], objective: str = "ppo"):
    """The value head's regression target.

    OBJECTIVE-GATED, and that gate is load-bearing. `ppo_value_targets` holds GAE bootstrap
    targets anchored to the collecting checkpoint's own value estimates; `returns` holds the
    outcome return. Only the PPO objective wants the former.

    Review caught this after the objective guard was widened to admit
    `value-only` + `ppo_target_mode='gae'`: this function took no objective, so a value-only
    fine-tune pointed at a GAE-collected cache would TRAIN toward bootstrap targets while
    `evaluate_value_calibration` -- which reads `returns` only -- selected the epoch and
    reported calibration. Training against one target and selecting on another is silent, and
    it moves the loss (measured: 0.4948 vs 1.0000 on a rollout whose outcome is a loss and
    whose recorded estimates are 0.9). A value-only run is scored against `returns`.
    """
    torch_module = require_torch()
    if objective != "ppo":
        return tensors["returns"]
    if "ppo_value_target_mask" not in tensors or "ppo_value_targets" not in tensors:
        return tensors["returns"]
    return torch_module.where(
        tensors["ppo_value_target_mask"],
        tensors["ppo_value_targets"],
        tensors["returns"],
    )


def _value_loss_terms(
    values: Any,
    targets: Any,
    tensors: Mapping[str, Any],
    config: TransformerTrainingConfig,
    *,
    training_weights: Any,
) -> tuple[Any, int, int]:
    torch_module = require_torch()
    functional = torch_module.nn.functional
    unclipped_loss = functional.mse_loss(values, targets, reduction="none")
    weight_denom = training_weights.sum().clamp(min=1.0)
    if config.objective != "ppo" or config.value_clip_range is None:
        return (unclipped_loss * training_weights).sum() / weight_denom, 0, 0
    if "value_estimates" not in tensors or "value_estimate_mask" not in tensors:
        return (unclipped_loss * training_weights).sum() / weight_denom, 0, 0
    # PPO value clipping assumes rollout V_old, current V_new, and value targets are all
    # in the raw value-head space. Do not feed calibrated values into this path.
    old_values = tensors["value_estimates"]
    old_value_mask = tensors["value_estimate_mask"]
    eligible_examples = int(old_value_mask.sum().detach().item())
    if not eligible_examples:
        return (unclipped_loss * training_weights).sum() / weight_denom, 0, 0
    clipped_values = old_values + (values - old_values).clamp(
        -float(config.value_clip_range),
        float(config.value_clip_range),
    )
    value_clip_count = int(
        (
            old_value_mask
            & ((values - old_values).abs() > float(config.value_clip_range))
        ).sum().detach().item()
    )
    clipped_loss = (clipped_values - targets) ** 2
    per_example_loss = torch_module.where(
        old_value_mask,
        torch_module.maximum(unclipped_loss, clipped_loss),
        unclipped_loss,
    )
    return (per_example_loss * training_weights).sum() / weight_denom, eligible_examples, value_clip_count


def _training_sample_weights(tensors: Mapping[str, Any]):
    torch_module = require_torch()
    if "training_weights" not in tensors:
        return torch_module.ones_like(tensors["returns"])
    return tensors["training_weights"].clamp(min=0.0)


def _value_ranking_loss_sum_and_count(values: Any, targets: Any, config: TransformerTrainingConfig) -> tuple[Any, int]:
    """Return the unnormalised pair loss and pair count for one tensor shard."""

    if config.value_ranking_loss_weight <= 0.0:
        return values.sum() * 0.0, 0
    torch_module = require_torch()
    functional = torch_module.nn.functional
    target_delta = targets.unsqueeze(1) - targets.unsqueeze(0)
    pair_mask = (target_delta.abs() > 1e-6) & torch_module.triu(
        torch_module.ones_like(target_delta, dtype=torch_module.bool),
        diagonal=1,
    )
    pair_count = int(pair_mask.sum().item())
    if not pair_count:
        return values.sum() * 0.0, 0
    direction = target_delta[pair_mask].sign()
    prediction_delta = values.unsqueeze(1) - values.unsqueeze(0)
    loss_sum = functional.softplus(config.value_ranking_margin - (direction * prediction_delta[pair_mask])).sum()
    return loss_sum, pair_count


def _value_ranking_loss_terms(values: Any, targets: Any, config: TransformerTrainingConfig) -> tuple[Any, float, int]:
    """Single-process mean ranking loss over every eligible pair."""

    loss_sum, pair_count = _value_ranking_loss_sum_and_count(values, targets, config)
    if not pair_count:
        return loss_sum, 0.0, 0
    loss = loss_sum / float(pair_count)
    return loss, float(loss.detach().item()), pair_count


def _ppo_advantages(output: TransformerPolicyOutput, tensors: Mapping[str, Any]):
    torch_module = require_torch()
    fallback = tensors["returns"] - output.value.detach()
    if "ppo_advantage_mask" not in tensors or "ppo_advantages" not in tensors:
        return fallback
    return torch_module.where(
        tensors["ppo_advantage_mask"],
        tensors["ppo_advantages"],
        fallback,
    )


def _action_family_loss_terms(masked_policy_logits: Any, tensors: Mapping[str, Any], config: TransformerTrainingConfig):
    """Auxiliary move-vs-switch loss over the model's legal action logits."""
    if not config.action_family_loss_weight:
        return None, 0.0, 0, 0
    torch_module = require_torch()
    functional = torch_module.nn.functional
    move_family_logits = torch_module.logsumexp(masked_policy_logits[:, :MOVE_ACTION_COUNT], dim=1)
    switch_family_logits = torch_module.logsumexp(masked_policy_logits[:, MOVE_ACTION_COUNT:], dim=1)
    family_logits = torch_module.stack((move_family_logits, switch_family_logits), dim=1)
    family_targets = (tensors["action_indices"] >= MOVE_ACTION_COUNT).long()
    loss = functional.cross_entropy(family_logits, family_targets)
    correct = int((family_logits.argmax(dim=1) == family_targets).sum().item())
    return loss, float(loss.detach().item()), correct, int(family_targets.numel())


def _switch_target_loss_terms(masked_policy_logits: Any, tensors: Mapping[str, Any], config: TransformerTrainingConfig):
    """Auxiliary conditional switch-target loss over examples whose teacher action switches."""
    if not config.switch_target_loss_weight:
        return None, 0.0, 0, 0
    torch_module = require_torch()
    functional = torch_module.nn.functional
    switch_mask = tensors["action_indices"] >= MOVE_ACTION_COUNT
    examples = int(switch_mask.sum().item())
    if not examples:
        return None, 0.0, 0, 0
    logits = masked_policy_logits[switch_mask, MOVE_ACTION_COUNT:]
    targets = tensors["action_indices"][switch_mask] - MOVE_ACTION_COUNT
    loss = functional.cross_entropy(logits, targets)
    correct = int((logits.argmax(dim=1) == targets).sum().item())
    return loss, float(loss.detach().item()), correct, examples


def _action_family_loss_weights(tensors: Mapping[str, Any], config: TransformerTrainingConfig):
    torch_module = require_torch()
    weights = torch_module.ones_like(tensors["returns"])
    if config.switch_action_loss_weight == 1.0:
        return weights
    return torch_module.where(
        tensors["action_indices"] >= MOVE_ACTION_COUNT,
        weights * float(config.switch_action_loss_weight),
        weights,
    )


def _numeric_shape_message(observed_shape: tuple, config: "TransformerPolicyConfig", *, batched: bool) -> str:
    """A LOUD, specific message for numeric-width mismatches (never a silent matmul).

    The numeric column census differs across the two supported schemas
    ({OBSERVATION_SCHEMA_VERSION_V2}: 121 columns, 119 before the reserved Tier-2
    CB/investment slots materialized; {OBSERVATION_SCHEMA_VERSION_V2_1}: 140 columns —
    PP-validity bits + substitute HP + per-mon pinned Tier-2 conclusions + the
    carried-forward investment reserves), so v2 data meeting a v2.1 model (or any
    cross-census pairing) must name the exact disagreement, both schema versions, and the
    likely cause.
    """
    observed_width = observed_shape[-1] if observed_shape else None
    message = (
        f"{'numeric_features' if batched else 'row_numeric_features'} shape does not match "
        f"TransformerPolicyConfig: observed inner shape {observed_shape}, expected "
        f"{'(window_size, token_count, numeric_feature_count)' if batched else '(token_count, numeric_feature_count)'} = "
        f"{(config.window_size, config.token_count, config.numeric_feature_count) if batched else (config.token_count, config.numeric_feature_count)}."
    )
    if observed_width is not None and observed_width != config.numeric_feature_count:
        message += (
            f" Numeric column count {observed_width} != model's {config.numeric_feature_count}: "
            f"the numeric census is schema-keyed — {OBSERVATION_SCHEMA_VERSION_V2!r} is the "
            "121-column family (119 before the reserved Tier-2 CB/investment slots "
            f"materialized), {OBSERVATION_SCHEMA_VERSION_V2_1!r} is the 140-column family "
            "(revealed-move PP-validity bits + substitute HP fraction + per-mon pinned "
            f"Tier-2 conclusions + the investment surfaces), and "
            f"{OBSERVATION_SCHEMA_VERSION_V2_2!r} is the 155-column family (turn-merged "
            "transition tokens: the appended second-sub-block block). This artifact and "
            "this model were built against different censuses "
            "and must not be mixed; the schema + width an env encodes resolve from the "
            "loaded checkpoint's model_config (observation_spec_from_model_config)."
        )
    return message


def _validate_tensor_shapes(
    categorical_ids: Any,
    numeric_features: Any,
    token_type_ids: Any,
    attention_mask: Any,
    history_mask: Any,
    config: TransformerPolicyConfig,
) -> None:
    categorical_shape = tuple(categorical_ids.shape[1:])
    if (
        len(categorical_shape) != 3
        or categorical_shape[0] != config.window_size
        or categorical_shape[1] != config.token_count
        or categorical_shape[2] <= 0
        or categorical_shape[2] > config.categorical_feature_count
    ):
        raise ValueError("categorical_ids shape does not match TransformerPolicyConfig.")
    if tuple(numeric_features.shape[1:]) != (config.window_size, config.token_count, config.numeric_feature_count):
        raise ValueError(_numeric_shape_message(tuple(numeric_features.shape[1:]), config, batched=True))
    if tuple(token_type_ids.shape[1:]) != (config.window_size, config.token_count):
        raise ValueError("token_type_ids shape does not match TransformerPolicyConfig.")
    if tuple(attention_mask.shape[1:]) != (config.window_size, config.token_count):
        raise ValueError("attention_mask shape does not match TransformerPolicyConfig.")
    if tuple(history_mask.shape[1:]) != (config.window_size,):
        raise ValueError("history_mask shape does not match TransformerPolicyConfig.")


def _validate_row_indexed_tensor_shapes(
    row_categorical_ids: Any,
    row_numeric_features: Any,
    row_token_type_ids: Any,
    row_attention_mask: Any,
    window_row_indices: Any,
    history_mask: Any,
    config: TransformerPolicyConfig,
) -> None:
    categorical_shape = tuple(row_categorical_ids.shape[1:])
    if (
        len(categorical_shape) != 2
        or categorical_shape[0] != config.token_count
        or categorical_shape[1] <= 0
        or categorical_shape[1] > config.categorical_feature_count
    ):
        raise ValueError("row_categorical_ids shape does not match TransformerPolicyConfig.")
    row_count = int(row_categorical_ids.shape[0])
    if tuple(row_numeric_features.shape) != (row_count, config.token_count, config.numeric_feature_count):
        raise ValueError(_numeric_shape_message(tuple(row_numeric_features.shape[1:]), config, batched=False))
    if tuple(row_token_type_ids.shape) != (row_count, config.token_count):
        raise ValueError("row_token_type_ids shape does not match TransformerPolicyConfig.")
    if tuple(row_attention_mask.shape) != (row_count, config.token_count):
        raise ValueError("row_attention_mask shape does not match TransformerPolicyConfig.")
    if tuple(window_row_indices.shape[1:]) != (config.window_size,):
        raise ValueError("window_row_indices shape does not match TransformerPolicyConfig.")
    if tuple(history_mask.shape) != tuple(window_row_indices.shape):
        raise ValueError("history_mask shape must match window_row_indices.")
    if int(window_row_indices.min().item()) < 0 or int(window_row_indices.max().item()) >= row_count:
        raise ValueError("window_row_indices contains an out-of-range row reference.")


def _masked_mean(values: Any, mask: Any) -> Any:
    torch_module = require_torch()
    # Weight in the values dtype: identical under fp32, and avoids promoting
    # reduced-precision (fp16/bf16) activations to fp32 mid-forward, which
    # would dtype-mismatch the downstream heads on a real half/bf16 copy.
    weights = mask.to(values.dtype).unsqueeze(-1)
    denominator = weights.sum(dim=1).clamp(min=1.0)
    return (values * weights).sum(dim=1) / denominator


def _masked_action_probabilities(logits: Any, legal_action_mask: Any, *, temperature: float) -> Any:
    torch_module = require_torch()
    masked_logits = logits.masked_fill(~legal_action_mask.bool(), -1e9)
    return torch_module.nn.functional.softmax(masked_logits / temperature, dim=0)


def _action_probabilities(logits: Any, *, temperature: float) -> Any:
    torch_module = require_torch()
    return torch_module.nn.functional.softmax(logits / temperature, dim=0)


def _sample_action(probabilities: Sequence[float], legal: Sequence[int], rng: random.Random) -> int:
    threshold = rng.random()
    cumulative = 0.0
    for action_index in legal:
        cumulative += probabilities[action_index]
        if threshold <= cumulative:
            return action_index
    return legal[-1]


def _greedy_action_index(*, probabilities: Sequence[float], legal: Sequence[int], family_gated: bool) -> int:
    if not family_gated:
        return max(legal, key=lambda index: (float(probabilities[index]), -index))
    legal_moves = tuple(index for index in legal if index < MOVE_ACTION_COUNT)
    legal_switches = tuple(index for index in legal if index >= MOVE_ACTION_COUNT)
    if not legal_moves or not legal_switches:
        return max(legal, key=lambda index: (float(probabilities[index]), -index))
    move_mass = sum(float(probabilities[index]) for index in legal_moves)
    switch_mass = sum(float(probabilities[index]) for index in legal_switches)
    family_legal = legal_switches if switch_mass > move_mass else legal_moves
    return max(family_legal, key=lambda index: (float(probabilities[index]), -index))


def _behavior_probability(
    *,
    action_index: int,
    probabilities: Sequence[float],
    legal: Sequence[int],
    deterministic: bool,
    greedy_action: int,
    exploration_epsilon: float,
) -> float:
    if deterministic:
        exploit_probability = 1.0 - exploration_epsilon if action_index == greedy_action else 0.0
        explore_probability = exploration_epsilon / len(legal)
        return exploit_probability + explore_probability
    # Sampling branch: behavior policy mixes softmax sampling with epsilon-uniform exploration,
    # so the true probability is (1 - epsilon) * pi(a) + epsilon / |legal| (reduces to pi(a) when
    # epsilon == 0). PPO importance ratios rely on this being the actual behavior probability.
    return (1.0 - exploration_epsilon) * probabilities[action_index] + (exploration_epsilon / len(legal))


def _observation_player_key(observation: PokeZeroObservationV0) -> str:
    if observation.perspective is None:
        return "default"
    return observation.perspective.player_id or observation.perspective.showdown_slot


def resolve_torch_device(device: str | Any | None = None) -> str | Any:
    if device is not None and device != "":
        return device
    torch_module = require_torch()
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _int_field(payload: Mapping[str, Any], key: str, default: int) -> int:
    if key not in payload:
        return default
    return int(payload[key])


def _int_tuple_field(
    payload: Mapping[str, Any], key: str, default: tuple[int, ...]
) -> tuple[int, ...]:
    if key not in payload:
        return default
    raw = payload[key]
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{key} must be a sequence of integer widths.")
    return tuple(int(value) for value in raw)


def _float_field(payload: Mapping[str, Any], key: str, default: float) -> float:
    if key not in payload:
        return default
    return float(payload[key])


def _str_field(payload: Mapping[str, Any], key: str, default: str) -> str:
    if key not in payload:
        return default
    return str(payload[key])
