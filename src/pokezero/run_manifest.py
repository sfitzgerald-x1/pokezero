"""Shared manifest helpers for self-play run metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

# The declarable Torch float32 matmul precisions of the learner: 'highest' is IEEE FP32, 'high' allows TF32. 'highest'
# is the default everywhere; a manifest records the key only when a run declares it.
LEARNER_MATMUL_KEY = "learner_matmul_precision"
LEARNER_MATMUL_PRECISIONS = ("highest", "high")
DEFAULT_LEARNER_MATMUL_PRECISION = "highest"


def check_learner_matmul_precision(value: Any, *, context: str) -> str | None:
    """``value`` as declared: None (undeclared) or exactly one of the declarable precisions."""
    if value is None:
        return None
    if type(value) is not str or value not in LEARNER_MATMUL_PRECISIONS:
        raise ValueError(f"{context}: {LEARNER_MATMUL_KEY} is one of {LEARNER_MATMUL_PRECISIONS}, not {value!r}")
    return value


def write_learner_matmul_precision(document: dict[str, Any], value: Any) -> dict[str, Any]:
    """``document`` (in place) recording a declared precision; unchanged when undeclared."""
    value = check_learner_matmul_precision(value, context="run manifest")
    if value is not None:
        document[LEARNER_MATMUL_KEY] = value
    return document


def path_value(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path)


def opponent_pool_config_dict(
    *,
    fixed_opponent_policy_specs: Iterable[str],
    max_historical_opponents: int,
    promotion_registry_path: Path | None,
    promotion_pool_registry_path: Path | None,
    required_promoted_opponent_pool_size: int | None,
    promoted_checkpoint_policy_specs: Iterable[str] = (),
    historical_opponent_selection: str = "recent",
) -> dict[str, Any]:
    return {
        "fixed_opponent_policy_specs": [str(spec) for spec in fixed_opponent_policy_specs],
        "max_historical_opponents": max_historical_opponents,
        "historical_opponent_selection": historical_opponent_selection,
        "promotion_registry_path": path_value(promotion_registry_path),
        "promotion_pool_registry_path": path_value(promotion_pool_registry_path),
        "required_promoted_opponent_pool_size": required_promoted_opponent_pool_size,
        "promoted_checkpoint_policy_specs": [str(spec) for spec in promoted_checkpoint_policy_specs],
    }


def auto_promotion_config_dict(
    *,
    enabled: bool,
    registry_path: Path | None,
    artifact_dir: Path | None,
    label_prefix: str | None,
    notes: str | None,
    allow_duplicate: bool,
) -> dict[str, Any]:
    return {
        "enabled": enabled,
        "registry_path": path_value(registry_path),
        "artifact_dir": path_value(artifact_dir),
        "label_prefix": label_prefix,
        "notes": notes,
        "allow_duplicate": allow_duplicate,
    }
