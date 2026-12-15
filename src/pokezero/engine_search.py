"""Native-engine MCTS over belief-sampled worlds (engine swap plan v3).

FoulPlay's architecture on pokezero's belief engine: per decision, sample K
determinized worlds from the public belief (the existing
``gen3_randbat_belief_start_override`` planner), construct each as a
poke-engine state via the track-A world constructor, search each world
natively, and aggregate the acting side's root visit distributions across
worlds. Two leaf-eval modes, selected by ``EngineMctsConfig.leaf_eval``:

- ``"hp_fraction"`` (default, the POC path): poke-engine's built-in MCTS
  with its handcrafted evaluation for a fixed time budget — no learned
  model, no policy priors. Kept as the default until the paired read.
- ``"model"`` (the full in-crate pipeline): per world, the crate's
  ``search_batched_multi_encoded`` — the LIVE root fold state (maintained
  incrementally here, see ``_advance_live_fold``) plus per-branch
  synthesized events, per-outcome fold advance, checkpoint-latched native
  leaf encode,
  batched TorchScript leaf evaluation, and the acting seat's decision arms
  weighted by the model's masked policy priors (opponent arms stay uniform
  — see docs/crate_search_design.md "Model priors"). NO strength claim is
  attached to this mode until the 200-seed paired FoulPlay read.

Shared boundaries (both modes):

- **Fail-closed construction.** Decisions whose worlds cannot be expressed
  exactly (see ``engine_world``'s reason taxonomy) fall back to uniform
  legal; the bench reports the rate and taxonomy rather than hiding it.
- **Uniform world weights.** FoulPlay weights worlds by sample likelihood;
  the belief planner does not expose one yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
from queue import Queue
from threading import Lock
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

from .dex import ShowdownDex, normalize_id
from .determinization import (
    _gen3_randbat_belief_start_override_result,
    _move_from_public_event_line,
)
from .public_action_capture import public_action_rounds_from_trajectory_metadata
from .engine_world import EngineWorld, EngineWorldUnsupported, world_battle_spec
from .failure_capture import (boundary, captured_decision, configured_quarantine, current,
                              record_native_refusals, record_refusal, require_capture_admission,
                              snapshot as capture_snapshot)
from .randbat import canonical_gen3_randbat_species_id
from .replay_rules import described_rules
from .search_world import context_revision, require_undeclared, require_undeclared_source
from .poke_engine_adapter import (
    PokeEngineAttractUnsupportedError,
    PokeEngineMoveTrapUnsupportedError,
    PokeEngineUnavailableError,
    build_poke_engine_state,
)
from .policy import PolicyContext, PolicyDecision, legal_action_indices

_fallback_logger = logging.getLogger("pokezero.engine_search.fallback")


class EngineSearchFallbackWarning(UserWarning):
    """A search decision fell back to uniform-legal instead of searching.

    Loud by design: any process running engine search (benches, sweeps,
    collection, integration tests) sees these in test output and default
    logging, can escalate them to hard errors with
    ``warnings.simplefilter("error", EngineSearchFallbackWarning)`` or
    ``EngineMctsConfig(strict_fallbacks=True)``, and can grep the stable
    logger name ``pokezero.engine_search.fallback``. Every occurrence must
    be attributable through the fallback/world-failure reason taxonomy —
    benches report the rate and the reasons rather than hiding either.
    (The one-time 0.0% bench rate does not hold on all seed trajectories:
    battles where the opponent publicly Transforms fail worlds closed for
    the rest of the battle by design — both leaf-eval modes hit the same
    wall on the same battles. Item mutations no longer wall: Knock-Off
    REMOVALS and public consumptions clear the sampled item
    (``removed_item_species``), and Trick SWAPS substitute the
    protocol-confirmed current item (``current_item_overrides``); only a
    mutation with no confirmed current item still fails closed.)
    """


class EngineSearchFallbackError(RuntimeError):
    """Raised instead of falling back when ``strict_fallbacks`` is set."""


def _note_policy_opponent_refusal(error: Exception) -> None:
    """Retain bounded legal-surface facts in stderr without logging a world.

    Python tracebacks omit custom exception attributes. The native constructor
    already attaches this diagnostic; notes make its safe subset durable when
    the refusal propagates before the first completed-game summary. This is
    instrumentation only: it cannot relax either legal surface or acceptance.
    """
    try:
        raw = getattr(error, "policy_opponent_diagnostic", None)
        if not isinstance(raw, str) or len(raw) > 131072:
            return
        diagnostic = json.loads(raw)
        if (not isinstance(diagnostic, dict)
                or diagnostic.get("schema") != "policy-opponent-refusal-v1"
                or diagnostic.get("kind") != "legal_surface_mismatch"
                or diagnostic.get("diagnostic_only_not_policy_input") is not True):
            return
        safe = {"schema": diagnostic["schema"], "kind": diagnostic["kind"],
                "diagnostic_only_not_policy_input": True}
        for key in ("root", "force_switch", "waiting", "recharging"):
            if type(diagnostic.get(key)) is bool:
                safe[key] = diagnostic[key]
        for key in ("active_index", "node_depth"):
            value = diagnostic.get(key)
            if type(value) is int and 0 <= value <= 65535:
                safe[key] = value
        if diagnostic.get("seat") in ("p1", "p2"):
            safe["seat"] = diagnostic["seat"]
        for key in ("native_action_indices", "private_action_indices"):
            value = diagnostic.get(key)
            if (isinstance(value, list) and len(value) <= 9
                    and all(type(x) is int and 0 <= x < 9 for x in value)):
                safe[key] = value
        # No free-form native labels: malformed transport can hide a state
        # payload even under an otherwise expected volatile/last-move key.
        # Also omit sampled_own_side, request_order, branch lines and extensions.
        error.add_note("policy_opponent_refusal: " + json.dumps(safe, sort_keys=True))
    except Exception:
        # Diagnostic failure never masks/reclassifies the original refusal.
        return


def validate_native_joint_action_witness(report: Mapping[str, Any]) -> dict[str, Any]:
    """Validate finalized, node-local pairs; never infer them from arm visits.

    A pair count summed over native trees is incidence, not a union of actions
    across different sampled worlds. A collapsed world's belief multiplicity
    must not reweight this compute receipt.
    """
    witness = report.get("joint_action_witness")
    if not isinstance(witness, Mapping):
        raise EngineSearchWitnessError("native joint-action witness missing")
    if (witness.get("schema") != "completed-joint-actions-v1"
            or witness.get("scope") != "single_native_tree"
            or witness.get("basis") != "finalized_backups_not_reservations"):
        raise EngineSearchWitnessError("native joint-action schema/scope/basis mismatch")
    fields = ("root_completed_traversals", "root_distinct_pairs", "root_side_one_options",
              "root_side_two_options", "tree_distinct_node_pairs", "tree_completed_selections")
    if (any(type(witness.get(field)) is not int or witness[field] < 0 for field in fields)
            or type(report.get("iterations")) is not int or report["iterations"] < 0
            or witness["root_completed_traversals"] != report["iterations"]
            or min(witness["root_side_one_options"], witness["root_side_two_options"]) <= 0):
        raise EngineSearchWitnessError("native joint-action counts/iterations malformed")
    pairs = witness.get("root_pairs")
    if not isinstance(pairs, list) or len(pairs) != witness["root_distinct_pairs"]:
        raise EngineSearchWitnessError("native joint-action pair coverage malformed")
    marginals = [[0] * witness[f"root_{side}_options"] for side in ("side_one", "side_two")]
    keys = []
    completed = 0
    for row in pairs:
        if (not isinstance(row, Mapping)
                or any(type(row.get(field)) is not int for field in
                       ("side_one_option", "side_two_option", "completed_visits"))
                or row["completed_visits"] <= 0):
            raise EngineSearchWitnessError("native joint-action pair row malformed")
        key = (row["side_one_option"], row["side_two_option"])
        for seat, index in enumerate(key):
            if not 0 <= index < len(marginals[seat]):
                raise EngineSearchWitnessError("native joint-action option out of range")
            marginals[seat][index] += row["completed_visits"]
        keys.append(key)
        completed += row["completed_visits"]
    if (keys != sorted(set(keys)) or completed != report["iterations"]
            or not witness["root_distinct_pairs"] <= witness["tree_distinct_node_pairs"] <= witness["tree_completed_selections"]
            or witness["tree_completed_selections"] < completed
            or (completed == 0) != (witness["tree_completed_selections"] == 0)):
        raise EngineSearchWitnessError("native joint-action completed work does not conserve")
    for seat, side in enumerate(("side_one", "side_two")):
        visits = witness.get(f"root_{side}_visits")
        if (not isinstance(visits, list) or len(visits) != len(marginals[seat])
                or any(type(count) is not int or count < 0 for count in visits)
                or visits != marginals[seat]):
            raise EngineSearchWitnessError("native joint-action marginals differ from completed arm visits")
        moves = witness.get(f"root_{side}_moves")
        order = witness.get(f"root_{side}_report_order")
        if (not isinstance(moves, list) or len(moves) != len(visits)
                or any(not isinstance(move, str) or not move for move in moves)
                or not isinstance(order, list) or any(type(index) is not int for index in order)
                or order != sorted(range(len(visits)), key=lambda index: -visits[index])):
            raise EngineSearchWitnessError("native joint-action option identity/report order malformed")
        # Reports are visit-sorted, not native-option-ordered. Explicit indices
        # retain identity even for duplicate display labels and tied visits.
        if side in report:
            arms = report[side]
            if (not isinstance(arms, list) or len(arms) != len(order)
                    or any(not isinstance(row, Mapping) or row.get("move") != moves[index]
                           or type(row.get("visits")) is not int or row["visits"] != visits[index]
                           for row, index in zip(arms, order))):
                raise EngineSearchWitnessError("native joint-action marginals differ from reported root arms")
    return dict(witness)


def policy_opponent_world_seed(config: Any, context: Any, record: Mapping[str, Any]) -> int:
    """Versioned deterministic stream split; consumes no decision/chance draws."""
    payload = json.dumps([
        "pokezero-own-policy-opponent-v1", config.policy_opponent_seed,
        context.battle_id, context.decision_round_index, context.player_id,
        record["seed"],
    ], separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


class EngineSearchWitnessError(RuntimeError):
    """A decision's metadata does not match the ARM that produced it.

    Not a fallback and deliberately not warning-shaped: a fallback is a decision
    that could not be measured, whereas this is a decision that WAS measured and
    then described wrongly. The run refuses rather than banking it, because a
    banked row is the artifact every downstream reading is built from and there is
    no later stage at which a missing witness becomes recoverable -- the
    measurement is gone once the search returns.

    Raised in both directions, because both have been observed:

    * a decision claiming the rollout arm that carries no rollout witness -- the
      shape that let a mostly-handcrafted evaluator bank as an "oracle" with no
      fallback column at all. Measured 0.96503 fallback at the gate's 40-PLY FIXTURE
      cap; the arm as launched runs a 200-ply cap and its own banked whole-game run
      measures 0.018139547833834504, so the fixture figure is a statement about the
      cap and not about the arm;
    * a decision NOT running the arm that carries one anyway -- the false witness,
      whose live instance was ``--arm raw --engine-rollout-leaf`` writing
      ``"rollout_leaf": true`` onto a raw-arm row.
    """


class EngineSearchFoldMismatchWarning(UserWarning):
    """The live incremental root fold diverged from the whole-log batch refold
    (or an advance failed outright).

    Same loudness contract as the fallback warning: visible in test output
    and default logging, escalatable to a hard error via
    ``warnings.simplefilter("error", ...)`` or ``strict_fallbacks``, and
    greppable on the stable logger name ``pokezero.engine_search.fold``. The
    incremental fold is closure-proven (PR #718) and byte-exact over both
    corpora, so any occurrence is a real regression signal.
    """


_fold_logger = logging.getLogger("pokezero.engine_search.fold")


def _root_toxic_action_phase_reset(replay: object, slot: str) -> bool:
    """Whether ``slot``'s active holds the action-phase Toxic reset proof.

    Same public fact as the second zero in
    ``local_showdown._materialization_toxic_stage``: this active entered badly
    poisoned during the current turn's ACTION phase, so Showdown's
    ``tox.onSwitchIn`` has zeroed ``statusState.stage`` and no residual has been
    charged since.

    The Rust leaf spends that fact on a different job — ``toxic_reentry_pending``
    is what lets a rounded ``/100`` residual be priced as stage one — so the two
    lanes have to agree. If only the materialization lane learned it, a world this
    change newly constructs would render a Toxic stint whose counter never leaves
    zero, which is a world that stopped refusing without starting to count.
    """

    def slot_value(name: str) -> Any:
        values = getattr(replay, name, None)
        return values.get(slot) if isinstance(values, Mapping) else None

    ident = slot_value("toxic_stage_reset_ident")
    active = slot_value("public_active")
    stage = slot_value("toxic_stage")
    return (
        isinstance(ident, str)
        and ident.startswith(f"{slot}a: ")
        and getattr(active, "ident", None) == ident
        and slot_value("toxic_stage_known") is True
        and type(stage) is int
        and stage == 0
        and getattr(replay, "post_upkeep_window", None) is False
    )


def _root_toxic_zero_after_upkeep_attestation(replay: object) -> dict[str, dict[str, bool | None]]:
    """Serialize only exact proof booleans for the Rust root handoff.

    The leaf has no replay snapshot to inspect.  Preserve malformed values as
    JSON ``null`` rather than coercing them with ``bool(...)`` so its decoder
    can fail closed before creating a Toxic re-entry latch.
    """

    def exact_bool_field(name: str, slot: str) -> bool | None:
        values = getattr(replay, name, None)
        value = values.get(slot) if isinstance(values, Mapping) else None
        return value if type(value) is bool else None

    def zero_counter_proof(slot: str) -> bool | None:
        # A malformed post-upkeep field still serializes as ``None`` so the leaf
        # decoder keeps failing closed; only an exact ``False`` — "no post-upkeep
        # replacement proof here" — is allowed to be answered by the action-phase
        # reset proof instead.
        after_upkeep = exact_bool_field("toxic_stage_zero_after_upkeep", slot)
        if after_upkeep is not False:
            return after_upkeep
        return _root_toxic_action_phase_reset(replay, slot)

    post_upkeep_window = getattr(replay, "post_upkeep_window", None)
    exact_post_upkeep_window = (
        post_upkeep_window if type(post_upkeep_window) is bool else None
    )
    return {
        slot: {
            "proof": zero_counter_proof(slot),
            "pending": exact_bool_field("toxic_faint_replacement_pending", slot),
            "invalid": exact_bool_field("toxic_faint_replacement_invalid", slot),
            "post_upkeep_window": exact_post_upkeep_window,
        }
        for slot in ("p1", "p2")
    }


def _checkpoint_feature_masks_payload(model_config: Any) -> dict[str, Any]:
    """Encoder-table mask payload derived from checkpoint provenance."""

    return {
        "stats_block": bool(model_config.stats_block_enabled),
        "exact_state": bool(model_config.exact_state_enabled),
        "transition_token_budget": int(model_config.transition_token_budget),
        "tier2_residuals": bool(model_config.tier2_residuals),
        "tier2_investment": bool(model_config.tier2_investment),
    }


def _latch_encoder_tables_to_model_config(tables_json: str, model_config: Any) -> str:
    """Bind native leaf encoding to the checkpoint's exact observation contract.

    Encoder-table exports describe a schema's full capacity and carry library-default masks.
    A checkpoint may have trained on a narrower history or another mask combination. Search
    leaves must use that trained contract rather than the exporter defaults, or the root and
    leaves can disagree inside one tree.
    """

    try:
        payload = json.loads(tables_json)
        layout = payload["layout"]
        masks = layout["default_feature_masks"]
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid encoder tables contract: {error}") from error
    if not isinstance(layout, dict) or not isinstance(masks, dict):
        raise ValueError("encoder tables layout/default_feature_masks must be objects.")

    expected = {
        "schema_version": str(model_config.observation_schema_version),
        "token_count": int(model_config.token_count),
        "categorical_feature_count": int(model_config.categorical_feature_count),
        "numeric_feature_count": int(model_config.numeric_feature_count),
    }
    mismatches = {
        key: {"checkpoint": value, "tables": layout.get(key)}
        for key, value in expected.items()
        if layout.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "encoder tables do not match the checkpoint observation contract: "
            + json.dumps(mismatches, sort_keys=True)
        )

    latched_masks = _checkpoint_feature_masks_payload(model_config)
    layout["default_feature_masks"] = latched_masks
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _world_visit_shares(
    side_key: str, report: Mapping[str, Any]
) -> Optional[dict[str, float]]:
    """One world's per-arm visit SHARES, or None if the report cannot be read.

    Shares, not raw visits, so worlds searched at different budgets (a collapsed
    group runs at multiplicity x sims) weigh equally -- the same normalisation
    `_locked_aggregate_choice` applies, minus its unspent-simulation bound, which
    is meaningless once a rung has run to completion.
    """
    entries = report.get(side_key)
    if not isinstance(entries, Sequence):
        return None
    visits: dict[str, int] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        choice = str(entry.get("move") or "")
        count = int(entry.get("visits", -1))
        if not choice or count < 0:
            return None
        visits[choice] = visits.get(choice, 0) + count
    total = sum(visits.values())
    if total <= 0:
        return None
    return {choice: count / total for choice, count in visits.items()}


def _locked_aggregate_choice(
    world_reports: Sequence[tuple[str, Mapping[str, Any]]],
) -> Optional[str]:
    """Return the final aggregate argmax only when skipped visits cannot change it."""

    lower: Counter[str] = Counter()
    upper: Counter[str] = Counter()
    choices: set[str] = set()
    for side_key, report in world_reports:
        requested = int(report.get("requested_iterations", report.get("iterations", 0)))
        completed = int(report.get("iterations", 0))
        if requested <= 0 or completed < 0 or completed > requested:
            return None
        remaining = requested - completed
        entries = report.get(side_key)
        if not isinstance(entries, Sequence):
            return None
        visit_total = 0
        for entry in entries:
            if not isinstance(entry, Mapping):
                return None
            choice = str(entry.get("move") or "")
            visits = int(entry.get("visits", -1))
            if not choice or visits < 0:
                return None
            visit_total += visits
            choices.add(choice)
            # Each world's final aggregate weight is normalized by its full
            # requested budget. Every skipped visit may conservatively land
            # on any arm when constructing that arm's upper bound.
            lower[choice] += visits / requested
            upper[choice] += (visits + remaining) / requested
        if visit_total != completed:
            return None
    if not choices:
        return None
    leader = max(choices, key=lambda choice: lower[choice])
    if all(lower[leader] > upper[choice] for choice in choices if choice != leader):
        return leader
    return None


class EnvTier2AnnotationSource:
    """Env→policy surface for the live fold's Tier-2 annotation overlay.

    Tracker conclusions are ENV-side state (as-of-first-assessment —
    ``local_showdown._tier2_tracker_for``; they cannot be re-derived at
    decision time because a fresh tracker would assess as-of-now). This
    adapter reads the env's own per-player state derivation — the exact
    pattern corpus capture uses (``golden_corpus_fold.FoldSurfaceRecorder``;
    deterministic and tracker-idempotent) — and reduces the ANNOTATED
    per-action stream to a ``FoldState.apply_annotations`` overlay with
    ``build_fold_rows``' exact rule. It also exposes the boundary state for
    the strengthened fold cross-check (live fold products vs the production
    encoder state's surfaces — corpus generation's production-binding
    assertion, run live).
    """

    def __init__(self, env: Any) -> None:
        self._env = env

    def active(self) -> bool:
        probe = getattr(self._env, "tier2_residuals_active", None)
        return bool(probe()) if callable(probe) else False

    def boundary_state(self, player_id: str) -> Any:
        return self._env._state_for_player(player_id)  # noqa: SLF001 — FoldSurfaceRecorder pattern

    def overlay_for(self, player_id: str) -> dict[int, tuple]:
        """The env trackers' per-index conclusions, cumulative from battle
        start (``build_fold_rows``' derivation rule, verbatim)."""

        state = self.boundary_state(player_id)
        return {
            index: (token.residual, token.residual_valid, token.cb_bit, token.investment)
            for index, token in enumerate(state.transition_tokens)
            if token.residual is not None
            or token.residual_valid
            or token.cb_bit
            or token.investment
        }


def _is_identity_calibration(transform: Any) -> bool:
    """True only if ``transform`` is a no-op on EVERY field it carries.

    Two review findings are encoded here, both worth stating because both produced a guard
    that looked correct and covered nothing:

    * ``save_transformer_checkpoint`` persists ``to_dict()`` -- a plain **dict**. A first
      version read the fields with ``getattr`` and so saw ``None`` for every key on every
      real artifact, which made this identity branch unreachable: it would have refused every
      calibrated checkpoint, including an explicitly identity one, and no test caught it
      because the tests pickled a live dataclass, a shape production never writes.
    * That version also compared 3 of the 6 fields, so a clip-narrowed transform
      (``clip_min=-0.2, clip_max=0.2``) passed the guard while mapping 0.9 -> 0.2.

    So: normalise the dict to the dataclass, then compare every field against the default.

    A third finding, from the review of the fixed version: ``from_dict`` reads only the six
    keys it knows and **silently drops the rest**, so an identity-looking dict carrying an
    unknown ``gamma: 3.0`` parsed to the identity and passed. The day the on-disk shape gains
    a field and ``from_dict`` is not updated in lockstep, that is the ``getattr`` failure over
    again. Unknown keys, and dicts missing keys ``to_dict`` always writes, are refused: the
    rule is *not provably identity => refuse*, and a shape we do not fully understand is not
    provably anything.
    """
    from .neural_policy import ValueCalibrationTransform  # noqa: PLC0415

    known = {spec.name for spec in fields(ValueCalibrationTransform)}
    if isinstance(transform, Mapping):
        unknown = set(transform) - known
        if unknown:
            return False
        # A dict missing any key `to_dict` always writes is not a shape this code produced,
        # so identity cannot be established from it. Derived from an actual identity object
        # rather than a hardcoded literal, so it tracks the writer automatically (`points` is
        # excluded by construction: `to_dict` emits it only for isotonic).
        if not set(ValueCalibrationTransform().to_dict()) <= set(transform):
            return False
        try:
            transform = ValueCalibrationTransform.from_dict(transform)
        except (TypeError, ValueError, KeyError):
            # Unparseable => not PROVABLY identity => refuse. Never treat a shape we
            # failed to understand as benign.
            return False
    identity = ValueCalibrationTransform()
    for spec in fields(ValueCalibrationTransform):
        sentinel = object()
        if getattr(transform, spec.name, sentinel) != getattr(identity, spec.name):
            return False
    return True


def _fence_calibration_seam(payload: Mapping[str, Any], where: str) -> None:
    """Refuse a model-leaf search whose checkpoint carries a calibration the crate ignores.

    The crate applies NO calibration: ``model.rs`` maps the raw tanh through ``0.5*(v+1.0)``
    and nothing else touches a leaf value. ``scripts/export_model.py`` does not bake the
    transform into the trace either. So a checkpoint carrying one has a Python value axis and
    a crate value axis that differ, with nothing reporting the difference.

    SCOPE, corrected after review. Under ``leaf_eval="model"`` every value-axis quantity is
    crate-produced (``arm_q``, the root Q gap, early-stop on visit counts), so a transform
    does not by itself desync crate values from Python-side thresholds -- an earlier version
    of this docstring claimed that, and it was wrong. What it does break is any comparison
    that puts a crate-valued seat beside a Python-valued one, which the bridge permits
    directly (``--policy-mode engine-mcts`` vs ``--opponent-policy-mode root-puct``), and any
    figure read off the head in Python and attributed to search. On the current checkpoint
    the field is ``None``, so this fence is inert TODAY; it exists so the seam cannot open
    silently later.

    LIMITATION, stated because the fence's reach is narrower than its name suggests. It reads
    ``checkpoint_path``; the crate runs ``model_path`` via ``CModule::load_on_device``. So it
    catches "the checkpoint this trace came from declares a calibration" and does NOT catch a
    trace exported from some *other* checkpoint, nor a calibration baked into the trace
    itself. Pairing ``model_path`` to ``checkpoint_path`` is a separate provenance question
    and is not settled here. Nor does it cover the two benches that build
    ``pokezero_search.NativeLeafModel`` directly and never construct an ``EngineMctsPolicy``
    at all -- ``scripts/bench_leaf_search.py`` and ``scripts/bench_crate_search.py`` -- which
    bypass this fence entirely. An earlier revision of this list also named
    ``scripts/depth_tactics_probe.py``; that was WRONG. It builds an ``EngineMctsPolicy``
    (``depth_tactics_probe.py:891``) and so is fenced, as is
    ``truth_differential_census.py``; both merely mention ``NativeLeafModel`` in a docstring.
    A disclosure that over-states which paths are unguarded is its own kind of wrong.
    """
    from .neural_policy import is_supported_neural_policy_schema_version

    if "value_calibration_transform" not in payload:
        # Absence is benign ONLY on a schema that predates the field. On the CURRENT schema
        # every checkpoint carries it (verified: all 13 in checkpoints/), so a missing key
        # means the field was renamed or dropped -- which would give a real calibration a
        # silent path through the fence. Review found this branch failing open with no
        # artifact justifying it.
        if is_supported_neural_policy_schema_version(payload.get("schema_version")):
            raise ValueError(
                f"REFUSING model-leaf search: {where} declares the current schema "
                f"({payload.get('schema_version')!r}) but carries no "
                "'value_calibration_transform' key. Every checkpoint on this schema writes "
                "one, so the field has been renamed or dropped and this fence can no longer "
                "see it. Update the fence alongside the schema."
            )
        return  # pre-provenance checkpoint: the field did not exist when it was written
    transform = payload["value_calibration_transform"]
    if transform is None or _is_identity_calibration(transform):
        return
    raise ValueError(
        f"REFUSING model-leaf search: {where} carries a value calibration transform "
        f"({transform!r}) and the search crate applies NONE -- it maps the raw tanh through "
        "0.5*(v+1.0). Crate leaf values would then sit on a different axis from any "
        "Python-evaluated seat compared against them, silently. Either add calibration to "
        "the crate, or run leaf_eval='hp_fraction_crate', or strip the transform "
        "deliberately and record that choice in the campaign config."
    )


#: EVERY ``leaf_eval`` mode the config accepts, mapped to the search method that
#: runs it -- or ``None`` for the in-process module tree, which talks to no crate
#: and reports no crate telemetry at all.
#:
#: A REGISTRY rather than a chain of literals, because a guard that has to say
#: something about "the leaf-eval paths that exist" cannot derive that from a
#: hand-written tuple. `ModelPathDepthInstrumentationTest` claimed that "a NEW
#: leaf-eval path fails here until it is instrumented"; that was FALSE -- its
#: method list was a literal and its file-wide total was compared against the
#: length of that same literal, so a fourth uninstrumented search method left the
#: total at 3 and survived a 39-module sweep. Both halves of the check were
#: self-referential.
#:
#: Registration is what makes a mode SELECTABLE (``__post_init__`` validates
#: against these keys), so an unregistered method cannot be reached by any config
#: and is not a leaf-eval path; a registered one is required by the guard to carry
#: its own reached-depth accumulation. That is what makes the claim true rather
#: than aspirational.
LEAF_EVAL_SEARCH_METHODS: "Mapping[str, Optional[str]]" = MappingProxyType(
    {
        # The in-process `monte_carlo_tree_search` tree. No crate report, hence no
        # reached-depth histogram to accumulate -- stated as None rather than
        # omitted, so "not instrumented" is a recorded decision and not an absence.
        "hp_fraction": None,
        "hp_fraction_crate": "_search_hp_fraction_crate",
        "rollout_crate": "_search_rollout_crate",
        # `model` dispatches to `_search_ladder`, which calls `_search_model` once
        # per rung. The crate report -- and therefore the instrumentation -- lives
        # on `_search_model`, so that is the method registered here.
        "model": "_search_model",
    }
)

#: The leaf-eval search methods that MUST each accumulate the reached-depth
#: histogram exactly once, DERIVED from the registry above rather than enumerated.
DEPTH_INSTRUMENTED_SEARCH_METHODS: tuple[str, ...] = tuple(
    name for name in LEAF_EVAL_SEARCH_METHODS.values() if name is not None
)

#: The ONE mode whose implementation is the in-process fall-through at the end of
#: `_search`'s dispatch rather than a named method. Every other registered mode must
#: have a dispatch branch, and the dispatch raises rather than substituting this
#: one's leaf value -- see `require_leaf_eval_dispatched`, and A4's
#: register-and-starve.
LEAF_EVAL_IN_PROCESS_MODE = "hp_fraction"


def require_leaf_eval_dispatched(leaf_eval: str) -> None:
    """Refuse a registered mode that reached the end of `_search`'s dispatch.

    A4'S REGISTER-AND-STARVE, and the reason it produced ZERO new failures. The
    claim was that "a new leaf-eval path is either unregistered and unreachable, or
    registered and required to carry its own reached-depth accumulation". Adding
    ``"anything": None`` to `LEAF_EVAL_SEARCH_METHODS` satisfies neither horn: the
    `None` sentinel exempts it from `DEPTH_INSTRUMENTED_SEARCH_METHODS` (which
    filters the `None`s out), `EngineMctsConfig.__post_init__` accepts it because
    membership is all it checks, and `_search`'s dispatch had NO final branch -- so
    the config was accepted, no branch matched, and control fell into the in-process
    tree. The leaves were then priced by `hp_fraction` while every shard, decision
    row and cell id recorded the new mode's NAME. That is the false-witness class
    arrived at from the registry side.

    A NAMED FUNCTION rather than an inline `else: raise`, for the reason this module
    already records for `_rollout_leaf_witness`: a named call is a mutation a battery
    can delete and kill, and it can be driven directly with a synthetic mode instead
    of only through a full search.

    Scoped by VALUE. The `None` sentinel is a recorded decision not to instrument a
    path that EXISTS; it is not a licence to have no path at all, and exactly one
    mode's implementation is the fall-through.
    """

    if leaf_eval != LEAF_EVAL_IN_PROCESS_MODE:
        raise EngineSearchWitnessError(
            f"leaf_eval={leaf_eval!r} is REGISTERED in LEAF_EVAL_SEARCH_METHODS and "
            "reached the end of `_search`'s dispatch without a branch, so its leaves "
            f"would have been priced by {LEAF_EVAL_IN_PROCESS_MODE!r}'s in-process "
            "tree while every shard, decision row and cell id recorded its own name. "
            "Registration makes a mode SELECTABLE; it does not give it a search. Add "
            "the dispatch branch, or remove the registry entry so the config refuses "
            "the mode instead of silently substituting another path's leaf value."
        )


@dataclass(frozen=True)
class EngineMctsConfig:
    worlds: int = 4
    search_time_ms: int = 100
    threads: int = 1
    # Documented approximation (see engine_world): model publicly-asleep mons
    # as freshly asleep instead of failing the whole world closed. Without it
    # the fallback rate is dominated by sleep (~60% of decisions in smokes).
    approximate_sleep_turns: bool = True
    # Belief sampling is stochastic; failed draws are retried up to
    # worlds * sample_retry_factor total attempts (mirrors the W1 retry fix).
    sample_retry_factor: int = 4
    # Permit a public Substitute only when the replay proves it is freshly
    # created at floor(maxhp/4). A surviving hit makes its remaining HP
    # unknowable, so engine_world fails closed instead of approximating it.
    approximate_substitute_health: bool = True
    # Documented approximation: a public partial trap (Wrap and kin) is modeled
    # with the engine's own no-duration shape, which holds the trap until the
    # trapper switches instead of the real 2-5 turn roll. Pessimistic about
    # escaping, but a searched world beats the uniform-legal fallback it
    # replaces (96 world failures in the 2026-07-26 depth study).
    approximate_partial_trap_turns: bool = True
    # Documented approximation: public confusion and Yawn are searched with the
    # engine's own clock, because the payload carries no remaining duration.
    # Confusion never expires inside a search (pessimistic); Yawn's counter
    # starts at 0, so an already-aged Yawn sleeps a turn late.
    approximate_hidden_duration_volatiles: bool = True
    # Escalate any decision-level fallback to EngineSearchFallbackError.
    # For sweeps/CI that require zero fallbacks; production keeps the safe
    # uniform-legal fallback (a crash mid-collection is worse than a miss).
    strict_fallbacks: bool = False
    # A source-audited opponent-prior diagnostic may retain the uniform
    # opponent prior only when the public trajectory proves that the active
    # permutation was lost. This is deliberately not a general fallback
    # escape hatch: it does not permit self-prior, mapping, or any other
    # opponent-order fallback in a strict run.
    allow_lost_active_permutation_opponent_root_fallback: bool = False
    # A separate, narrower source-audited case: the public trajectory proves
    # that the active permutation was lost *and this root has no real opponent
    # choice to seed*. Native search therefore correctly leaves that seat
    # uniform without creating a prior fallback.
    allow_lost_active_permutation_opponent_prior_omission: bool = False
    # --- full in-crate pipeline (plan v3 "Integration endgame") ---
    # "hp_fraction": poke-engine's native MCTS + handcrafted eval (the POC
    # path; stays the default until the paired read). "model": per belief
    # world, the crate's search_batched_multi_encoded — live root fold +
    # per-branch observations + in-crate TorchScript leaf eval + self-side
    # model priors in PUCT selection.
    # "hp_fraction_crate": the CRATE's own multi-ply PUCT tree
    # (pokezero_search.puct_search_multi) with the handcrafted HP-fraction leaf
    # evaluator instead of the model. Measurement instrument for the depth-decay
    # study (docs/mcts_handcrafted_leaf_depth_findings.md): it holds the search
    # STRUCTURE fixed — identical traverse/expand/finalize, identical
    # decision/chance node shape, identical depth and c_puct semantics — and
    # swaps only the leaf value function, which is what separates "the defect is
    # in the tree" from "the defect is in the learned value".
    # "rollout_crate": the SAME crate tree as "hp_fraction_crate" with leaf
    # values replaced by R terminal rollouts (search-ceiling program Phase 1
    # instrument 2 -- the arbiter). It exists to separate "the sensor is the
    # bottleneck" from "the mechanism is broken", so it must differ from the
    # production crate search in leaf valuation and NOTHING else; the crate's
    # `rollout_batch1_matches_sequential_report` gate is what discharges that,
    # and `fidelity_gate_reads_false_on_batch_and_on_pricer` is its
    # demonstrated failing input.
    #
    # ESTIMAND WARNING, to be quoted wherever a number from this path is:
    # rollout_policy="uniform" prices P(side one wins | both seats play
    # uniformly at random from here). That is NOT the vhprobe shards' `true_*`
    # (terminal win probability under POLICY continuation). A null on this arm
    # is confounded with rollout-policy bias and does not by itself convict the
    # search mechanism.
    leaf_eval: str = "hp_fraction"
    # --- rollout_crate knobs (inert on every other leaf_eval) ---
    # R per leaf. Per-leaf label SE near 0.5 is 0.5/sqrt(R); a root arm's Q
    # pools over its distinct-leaf count, so the quantity that must sit under
    # the sibling gaps is 0.5/sqrt(R * distinct_leaves_per_arm), not 0.5/sqrt(R).
    rollout_count: int = 32
    # Ply cap per rollout. A capped rollout is NOT a terminal observation: it
    # falls back to the handcrafted leaf, and the per-decision metadata carries
    # `rollout_fallback_fraction` so a blend can never be reported as an oracle.
    rollout_max_plies: int = 200
    rollout_policy: str = "uniform"
    # Rollout RNG root. Disjoint from the search RNG by construction: rollouts
    # never draw from the stream `traverse` uses to sample chance branches.
    #
    # What that does and does not buy, stated exactly because the looser version
    # of this sentence was measurably false. It buys: at a FIXED leaf-value
    # vector the selection sequence is bit-identical to production's. It does
    # NOT buy invariance of the tree to this knob -- moving it reprices the
    # leaves, repriced leaves change selection, and changed selection samples
    # different chance branches. Measured, search seed held, this knob 1 -> 2:
    # chance_nodes 344 -> 348, decision_nodes 139 -> 149. That is the
    # instrument working; it is not a leak between the streams.
    rollout_seed: int = 0
    # Throughput only -- priced values are thread-count invariant (crate test
    # `thread_count_does_not_change_values`).
    #
    # THE TIMING HAZARD, and why this defaults to 1 behind an acknowledgement
    # flag rather than to the core count. In the paired-eval harness the
    # reference opponent is TIME-budgeted (`FoulPlayConfig.search_time_ms`,
    # default 1000 ms, two sampled battles per decision) and its search
    # OVERLAPS ours on the same pod: the bridge forwards foul-play's request
    # before running our search in a worker thread, so foul-play's clock is
    # already ticking while we think. Nothing in the shard schema records the
    # work foul-play actually accomplished -- only the budget it was given --
    # so CPU stolen from it shows up as a weaker opponent and reads as a
    # strength gain for whichever arm spends more CPU. That is a confound in
    # the flattering direction, on an arm whose whole purpose is to arbitrate
    # a disputed effect.
    #
    # HOW MUCH MORE CPU, MEASURED -- because an earlier revision of this comment
    # asserted "3-4 orders of magnitude" and that is not what the arm costs. At
    # the priors-on panel's own per-world budget (d4, b64, s4096) on one core, arm
    # wall against the same search with model leaves lands in the SINGLE DIGITS,
    # not the thousands. That is the whole content of the retraction and it is the
    # only part quoted here.
    #
    # NO POINT RATIO, because the two measurements of it disagree and neither is
    # reproducible from a checkout: a single-seed smoke read 1.8x at R=8 / 4.3x at
    # R=32, and an independent re-derivation on two seeds read 1.25-3.98x. Both
    # need the pinned panel checkpoint and its CPU export, which live in
    # `staged-models/` and are not in the repo -- so a number written here cannot
    # be checked by anyone reading the file, which is how the retracted figure
    # survived as long as it did.
    #
    # The correction cuts both ways and neither way is comfortable. It makes the
    # arm far cheaper than advertised -- but it also means the contention
    # confound cannot be dismissed as "swamped by our own cost", and the ratio is
    # DEPLOYMENT-DEPENDENT: this baseline runs the model's forwards on the same
    # CPU, so on a pod where the raw arm's forwards go to a GPU the raw arm gets
    # faster and the ratio grows. The number is not a property of this config.
    #
    # The control is therefore unchanged: keep the arm's CORE footprint identical
    # to the raw arm's (one core) and pay the cost in wall-clock instead, where
    # it cannot reach the opponent. Raising this number is a legitimate
    # throughput choice ONLY when the arm has cores that no opponent process is
    # contending for, which is a property of the deployment, not of this config
    # -- so it must be asserted explicitly. And the standing instruction is to
    # MEASURE the contention rather than fence it: time the opponent's think and
    # parse its realized iteration count, so "our CPU did not weaken it" is a
    # reading rather than an argument.
    rollout_threads: int = 1
    #: Acknowledge that `rollout_threads > 1` has been checked against the
    #: shard concurrency of the run it is used in. Required, so the hazard
    #: above cannot be walked into by editing one number.
    rollout_threads_cpu_budget_ack: bool = False
    #: Compose the rollout leaf with MODEL PRIORS: run `leaf_eval="model"`'s
    #: `_search_ladder` -> `search_batched_multi_encoded` path with leaf values
    #: replaced by R rollouts. This -- not `leaf_eval="rollout_crate"` -- is the
    #: search-ceiling program's arbiter arm, because the campaign's surviving
    #: config is priors ON and priors live only on the model path. The knobs
    #: above (`rollout_count`, `rollout_max_plies`, `rollout_policy`,
    #: `rollout_seed`, `rollout_threads` and its ack) are shared by both paths.
    #:
    #: The estimand warning on `leaf_eval` applies here UNCHANGED, and so does
    #: the CPU-contention hazard: the opponent is time-budgeted and thinks
    #: concurrently with this search, so `rollout_threads > 1` still needs the
    #: acknowledgement.
    #:
    #: The fidelity claim on this path is NOT inherited from the sequential
    #: one. `tests/test_rollout_model_priors.py` re-establishes it against the
    #: model driver: `rollout_leaf_mode="model_value"` reproduces production
    #: field for field, and the gate reads False on the rollout pricer and on a
    #: changed batch.
    rollout_leaf_eval: bool = False
    #: Observational companion to ``rollout_leaf_eval``: retain the production
    #: model values in backup, while pricing the exact reached leaves with the
    #: rollout oracle and emitting only split aggregate agreement statistics.
    #: It is deliberately separate from the replacement arm so a calibration
    #: probe cannot alter the tree whose frontier it claims to audit.
    rollout_leaf_shadow: bool = False
    #: Damage-roll branching INSIDE rollouts. Independent of the search's own
    #: `branch_on_damage`: a rollout samples one outcome either way, so this only
    #: refines the sampled damage distribution.
    rollout_branch_on_damage: bool = False
    # Rows priced per round. On THIS (sequential) path 1 is the production
    # regime and the only value the fidelity gate certifies; >1 is a measured
    # fidelity LOSS, not an approximation.
    #
    # THE GATE WAS ON THE WRONG KNOB. `rollout_threads` -- proven value-invariant
    # by `thread_count_does_not_change_values` -- required an acknowledgement,
    # while this one, the only uncertified regime the arm has, was accepted
    # silently with no warning. Measured magnitude on `symmetric.state`:
    # root_value 0.518034 at 1, 0.505411 at 8, 0.435800 at 64 -- 8.2 pp on the
    # reported quantity, which is LARGER than the ~0.6 pp vs ~13 pp contrast this
    # arm exists to resolve. So an unacknowledged batch could swamp the arbiter's
    # own signal.
    leaf_batch: int = 1
    #: Acknowledge that `leaf_batch > 1` trades selection fidelity for pricer
    #: amortisation on the sequential path, and that the fidelity gate does not
    #: cover the chosen value. Required, so the arm's one uncertified regime
    #: cannot be entered by editing a number.
    #:
    #: Scope note: this is a SEQUENTIAL-path fence. On the model-priors path the
    #: campaign's production configuration is itself batched (the panel ran
    #: b64), so there `search_batch > 1` IS production and the control
    #: reproduces production at the panel's own batch -- no ack applies.
    leaf_batch_fidelity_loss_ack: bool = False
    # TorchScript artifact (scripts/export_model.py; per-device trace — a CPU
    # artifact must run on cpu) and the encoder tables JSON
    # (scripts/export_encoder_tables.py), plus the source checkpoint whose
    # observation contract must govern both root and leaf encodes.
    model_path: str | None = None
    checkpoint_path: str | None = None
    model_device: str = "cpu"
    tables_path: str | None = None
    # Per-world search budget (model mode). Keep search_batch << search_sims
    # (virtual-loss fidelity; docs/crate_search_design.md review caveats).
    search_sims: int = 256
    search_batch: int = 16
    search_depth: int = 2
    c_puct: float = 1.4
    deep_ko_split: bool = True
    # Self-side model priors in selection (the opponent side stays uniform in
    # this integration; docs/crate_search_design.md "Model priors").
    model_priors: bool = True
    # Seed the OPPONENT seat's PUCT priors from the checkpoint's opponent
    # action head instead of leaving them uniform. Default OFF: flag-off is
    # the uniform-opponent search every recorded result was produced under.
    #
    # The opponent head has always been exported and batched (export_model.py
    # OUTPUT_NAMES) and was discarded in the crate; the uniform-opponent design
    # is a known modelling gap that findings 13.4 cleared of causing the SEAT
    # RESIDUAL but did not clear as harmless against an EXTERNAL opponent,
    # whose non-uniform policy is exactly what uniform play mismodels.
    use_opponent_priors: bool = False
    # Isolated paper-semantics experiment: sample the reached opponent's OWN
    # policy, not its auxiliary head or opposing PUCT. Never enabled implicitly.
    policy_opponent: bool = False
    policy_opponent_seed: int | None = None
    # Opt-in measurement only: finalized node-local joint action backups.
    record_joint_actions: bool = False
    # Reporting only; the label-only collector consumes exact native targets.
    record_training_targets: bool = False
    # First-play urgency for UNVISITED arms in the native PUCT selection.
    # None = the flat 0.5 the crate has always used (`MoveStats::mean` at zero
    # visits); a float r prices an unvisited arm at
    # clamp(parent mean in that seat's frame - r, 0, 1), which is KataGo/Leela's
    # `fpuReductionMax` minus the sqrt-of-visited-policy-mass scaling the
    # selection-tuning plan defers on purpose (one new mechanism per stage).
    #
    # Default None for the same reason `use_opponent_priors` defaults False:
    # flag-off must be the search every recorded result was produced under, and
    # that equivalence is asserted bit-for-bit, not argued.
    fpu_reduction: float | None = None
    # Phase 1 instantaneous positive-advantage sampling, not cumulative regret
    # matching. PUCT remains the exact legacy default. Only encoded model
    # adversarial search supports the opt-in; independent chance RNG unchanged.
    selection: str = "puct"
    # Per-decision override telemetry: does search play something other than the
    # raw policy head's argmax? Pure measurement -- it asks the crate for the
    # per-arm `prior` column and reads it; nothing on the search's path changes,
    # and flag-off is byte-identical for that reason rather than by recomputation.
    #
    # It also turns on the absorption the plan's offline legs were blocked on:
    # the root Q/visit gaps between the top two arms (H2) and the in-tree
    # opponent's top arm (H4), both of which the crate already emitted and this
    # module discarded.
    #
    # Default OFF like every other new axis here, and for one more reason
    # besides: turning it on appends a positional to the native call, so a stale
    # image would refuse every world (`native_override_telemetry_unsupported`).
    # An on-by-default field would make a Python-only update break a running
    # image.
    override_telemetry: bool = False
    # Opt-in unrounded prior witness; legacy sealed telemetry envelopes stay
    # byte/schema compatible when disabled. Does not feed search or selection.
    root_prior_exact_aggregate: bool = False
    # Read, but never play, the acting-seat Q-max root recommendation beside the
    # production visit-max recommendation.  This is deliberately narrower than
    # a selectable policy: it is the one-world, full-budget experiment from the
    # MCTS search-improvement plan.  The completed tree is shared; this flag
    # must not spend another simulation, alter the native call, or alter the
    # returned action.
    #
    # It requires override telemetry because that is the existing durable
    # per-decision root-arm channel.  The raw-prior comparison is incidental to
    # this experiment, but requiring that channel means the shard witnesses the
    # exact root arms rather than creating a parallel, under-specified record.
    root_selector_shadow: bool = False
    # Opt-in safe STOP rule. A tree may stop at a completed batch only after
    # this floor and only when the unspent simulations cannot change its root
    # visit argmax. Multi-world aggregation applies a second safety bound.
    early_stop: bool = False
    early_stop_min_sims: int = 64
    # A whole-decision wall budget for the model path. This is intentionally
    # distinct from ``search_time_ms``: that older knob belongs to the
    # handcrafted path, while model search historically has been work-capped by
    # ``search_sims``. ``None`` preserves that historical contract exactly.
    #
    # When enabled, the clock starts before live-fold advancement and belief
    # construction. The native tree is allowed to finish the one batch it has
    # already started, then declines to begin another; this makes an overrun
    # bounded, observable, and tree-consistent instead of returning virtual-loss
    # traversals without their evaluation/backups.
    model_decision_time_ms: int | None = None
    # Reserve this much of a whole-decision model deadline before beginning a
    # native batch.  The native engine may finish its final started batch, so
    # this is an explicit, opt-in allowance for that observed batch-boundary
    # behavior; it is not an interrupt or a hard wall-time cap.  Zero leaves
    # the existing deadline dispatch unchanged.
    model_native_batch_guard_ms: int = 0
    # Fixed-work model searches normally visit independent belief worlds
    # serially. A value above one dispatches those completed-world trees
    # together, then absorbs their reports in the original sampling order.
    #
    # In fixed-work mode this is throughput only: it never changes a world's
    # seed, requested iterations, root fold, or aggregation weight.  Under a
    # whole-decision deadline each worker instead receives the *actual
    # remaining* wall budget immediately before its native invocation.  A task
    # that has not started by the deadline is recorded as a skipped belief
    # world, never started with a stale budget.  This preserves the deadline as
    # a whole-decision policy contract while making the completed-prefix work
    # available for concurrent execution.  Early stopping and the dynamic
    # ladder remain unavailable because their later work depends on completed
    # world order.
    model_world_workers: int = 1
    # DYNAMIC BUDGET LADDER (docs/dynamic-search-budget-plan-20260812.md).
    #
    # `search_depth` and `worlds` remain the MAXIMA, unchanged in meaning. These
    # are the floors, and setting either turns that axis dynamic: the decision is
    # searched at the floor and escalated toward the cap only while its aggregate
    # choice is still ambiguous. Both unset is today's fixed budget exactly -- one
    # rung, one search per world, byte-identical positionals.
    #
    # "depth 3 min 6 max" is depth_min=3 with search_depth=6; "worlds 2 min 16
    # max" is worlds_min=2 with worlds=16.
    depth_min: int | None = None
    worlds_min: int | None = None
    #: Share of a rung's worlds that must reach the depth ceiling (D-1, since
    #: `depth_reached == cap` is unreachable by construction) before DEPTH is
    #: allowed to advance. NEAR-FULL by default, deliberately: a deeper search that
    #: did not fully fill the shallower depth can be WORSE than the shallower one,
    #: because the extra plies are explored too thinly to be backed up reliably.
    #: Depth marches forward on saturation pressure alone, so this threshold is the
    #: only thing standing between the ladder and a thin deep tree.
    #:
    #: This is the rule that makes the ladder coherent. Depth is meaningless
    #: relative to an unfilled budget: measured on this campaign's own canary,
    #: s1024 at depth 4 saturates (96.7% of samples at D-1) while the SAME budget
    #: at depth 6 reaches its ceiling on 4.8% -- so deepening without the sims to
    #: fill the new plies buys a thinly-populated deep tree and pays ~2x per
    #: decision for it. Depth therefore waits until the current depth is actually
    #: saturated, and saturation is bought by scaling WORLDS DOWN, which funds more
    #: sims per world at constant total compute.
    ladder_saturation: float = 0.9
    # Debug cross-check: per decision, batch-refold the whole public log
    # (production's per-observe path, turn_merged.extract_transition_products)
    # and compare its surfaces against the live incremental fold's products.
    fold_cross_check: bool = False

    def __post_init__(self) -> None:
        if type(self.record_training_targets) is not bool:
            raise ValueError("record_training_targets must be a bool.")
        if self.record_training_targets and self.leaf_eval != "model":
            raise ValueError("training targets require model-leaf search.")
        if type(self.selection) is not str or self.selection not in ("puct", "regret"):
            raise ValueError("selection must be 'puct' or 'regret'.")
        if self.selection == "regret" and (
                self.leaf_eval != "model" or self.policy_opponent
                or self.fpu_reduction is not None or self.rollout_leaf_eval
                or self.rollout_leaf_shadow or not math.isfinite(self.c_puct)
                or self.c_puct < 0):
            raise ValueError("regret selection requires adversarial model search, no FPU/rollout seam, and finite nonnegative c_puct.")
        if type(self.policy_opponent) is not bool:
            raise ValueError("policy_opponent must be a boolean.")
        if type(self.record_joint_actions) is not bool or (self.record_joint_actions and (
                self.leaf_eval != "model" or not self.strict_fallbacks)):
            raise ValueError("record_joint_actions must be boolean and requires model leaves with strict_fallbacks.")
        if self.policy_opponent:
            if (type(self.policy_opponent_seed) is not int
                    or not 0 <= self.policy_opponent_seed < 2**64):
                raise ValueError("policy_opponent requires an explicit unsigned 64-bit seed.")
            if (self.leaf_eval != "model" or not self.model_priors
                    or self.use_opponent_priors or self.rollout_leaf_eval
                    or self.rollout_leaf_shadow):
                raise ValueError("policy_opponent requires model leaves and subject priors, without auxiliary opponent priors or rollout leaves.")
            if (not self.strict_fallbacks or self.early_stop
                    or self.depth_min is not None or self.worlds_min is not None):
                raise ValueError("policy_opponent requires strict_fallbacks and a fixed allocation without early stopping.")
        elif self.policy_opponent_seed is not None:
            raise ValueError("policy_opponent_seed requires policy_opponent=True.")
        if self.worlds <= 0 or self.search_time_ms <= 0 or self.threads <= 0:
            raise ValueError("worlds, search_time_ms, and threads must be positive.")
        if self.model_world_workers <= 0:
            raise ValueError("model_world_workers must be positive.")
        if self.model_world_workers > self.worlds:
            raise ValueError(
                "model_world_workers must be <= worlds: one worker cannot improve a "
                "single belief world."
            )
        # This composition has a stronger contract than the generic leaf-mode
        # registry: when the rollout leaf seam is requested, every non-model
        # mode is invalid, including an unregistered spelling. Check it first so
        # a configuration cannot obscure that safety refusal behind a registry
        # error.
        if self.rollout_leaf_eval and self.leaf_eval != "model":
            raise ValueError(
                "rollout_leaf_eval=True requires leaf_eval='model': the rollout "
                "seam with MODEL PRIORS lives on the encoded search path "
                "(_search_ladder -> search_batched_multi_encoded), and the "
                f"campaign's surviving config is priors ON. Got leaf_eval="
                f"{self.leaf_eval!r}. For the uniform-priors sequential arm use "
                "leaf_eval='rollout_crate' instead."
            )
        # AGAINST THE REGISTRY, not against a second copy of the same literals. A
        # leaf-eval mode is selectable if and only if it is registered in
        # `LEAF_EVAL_SEARCH_METHODS`, which is what lets the instrumentation guard
        # derive "every leaf-eval path" instead of restating a list that can go
        # stale in the flattering direction.
        if self.leaf_eval not in LEAF_EVAL_SEARCH_METHODS:
            raise ValueError(
                "leaf_eval must be one of "
                f"{', '.join(repr(name) for name in LEAF_EVAL_SEARCH_METHODS)}, "
                f"got {self.leaf_eval!r}. A new leaf-eval path is registered in "
                "LEAF_EVAL_SEARCH_METHODS -- which is also what requires it to "
                "carry its own reached-depth accumulation."
            )
        if self.leaf_eval in ("hp_fraction_crate", "rollout_crate"):
            if self.search_sims <= 0 or self.search_depth <= 0:
                raise ValueError(
                    "search_sims and search_depth must be positive for "
                    f"leaf_eval={self.leaf_eval!r}."
                )
        if self.leaf_eval == "rollout_crate":
            if self.rollout_count <= 0:
                # A zero-rollout "Monte-Carlo" leaf is the handcrafted fallback
                # wearing the oracle's name in the report.
                raise ValueError(
                    "rollout_count must be > 0 for leaf_eval='rollout_crate' "
                    f"(got {self.rollout_count})."
                )
            if self.rollout_max_plies <= 0:
                raise ValueError(
                    "rollout_max_plies must be > 0 for leaf_eval='rollout_crate' "
                    f"(got {self.rollout_max_plies})."
                )
            if self.rollout_threads <= 0:
                raise ValueError(
                    "rollout_threads must be > 0 for leaf_eval='rollout_crate' "
                    f"(got {self.rollout_threads})."
                )
            if self.rollout_threads > 1 and not self.rollout_threads_cpu_budget_ack:
                # See the field comment: the reference opponent is time-budgeted
                # and its search overlaps ours on the same pod, so extra cores
                # here weaken the opponent specifically -- in the direction that
                # flatters this arm -- and nothing in the shard schema would
                # record it.
                raise ValueError(
                    f"rollout_threads={self.rollout_threads} > 1 requires "
                    "rollout_threads_cpu_budget_ack=True. The paired-eval opponent is "
                    "TIME-budgeted and thinks concurrently with this search on the same "
                    "host, and its realized work is not recorded anywhere, so cores taken "
                    "here weaken the opponent in the direction that flatters this arm. Set "
                    "the ack only after checking cores against the run's shard concurrency."
                )
            if self.leaf_batch <= 0:
                raise ValueError(
                    "leaf_batch must be > 0 for leaf_eval='rollout_crate' "
                    f"(got {self.leaf_batch})."
                )
            if self.leaf_batch > 1 and not self.leaf_batch_fidelity_loss_ack:
                raise ValueError(
                    f"leaf_batch={self.leaf_batch} > 1 requires "
                    "leaf_batch_fidelity_loss_ack=True. leaf_batch=1 is the only value "
                    "the fidelity gate certifies on the sequential path, and batching is "
                    "a measured fidelity LOSS rather than an approximation: root_value "
                    "moved 0.518034 -> 0.505411 -> 0.435800 at leaf_batch 1 -> 8 -> 64 on "
                    "one fixture, i.e. 8.2 pp on the reported quantity -- larger than the "
                    "effect contrast this arm exists to resolve. Set the ack only if the "
                    "amortisation is worth an uncertified selection regime."
                )
            if self.rollout_policy != "uniform":
                raise ValueError(
                    "rollout_policy must be 'uniform' (the only in-crate policy "
                    f"implemented), got {self.rollout_policy!r}."
                )
        if self.rollout_leaf_eval and self.rollout_leaf_shadow:
            raise ValueError(
                "rollout_leaf_eval and rollout_leaf_shadow are mutually exclusive: "
                "one replaces the leaf value and the other must preserve it."
            )
        if self.rollout_leaf_eval:
            # The model-path requirement was checked before generic leaf-mode
            # validation above; the remaining contract is that the model priors
            # are actually present on that path.
            if not self.model_priors:
                # The WHOLE REASON this composition exists. The sequential
                # `leaf_eval="rollout_crate"` seam already prices rollout leaves
                # at UNIFORM priors; this path was built because the campaign's
                # surviving config is priors ON (plan section 7), and an arm that
                # arbitrates the priors-on panel has to run priors. Accepting
                # `model_priors=False` here silently produces the sequential
                # path's estimand while carrying this path's name into the
                # report -- and it would also make the encode skip cover every
                # leaf, since no leaf needs a prior map, so the arm would run
                # with no model forward at all.
                raise ValueError(
                    "rollout_leaf_eval=True requires model_priors=True: this path exists "
                    "because the campaign's surviving search config is priors ON, and an "
                    "arm that arbitrates the priors-on panel must run the panel's priors. "
                    "For the uniform-priors estimand use leaf_eval='rollout_crate', which "
                    "is that arm and says so."
                )
            if self.rollout_count <= 0:
                raise ValueError(
                    "rollout_count must be > 0 for rollout_leaf_eval=True "
                    f"(got {self.rollout_count})."
                )
            if self.rollout_max_plies <= 0:
                raise ValueError(
                    "rollout_max_plies must be > 0 for rollout_leaf_eval=True "
                    f"(got {self.rollout_max_plies})."
                )
            if self.rollout_threads <= 0:
                raise ValueError(
                    "rollout_threads must be > 0 for rollout_leaf_eval=True "
                    f"(got {self.rollout_threads})."
                )
            if self.rollout_policy != "uniform":
                raise ValueError(
                    "rollout_policy must be 'uniform' (the only in-crate policy "
                    f"implemented), got {self.rollout_policy!r}."
                )
            if self.rollout_threads > 1 and not self.rollout_threads_cpu_budget_ack:
                # Identical hazard, identical fence, and it must be repeated on
                # THIS path rather than inherited: the paired-eval opponent is
                # time-budgeted and thinks concurrently with this search on the
                # same host, its realized work is recorded nowhere, and this arm
                # spends more CPU per decision than the raw arm it is paired
                # against. Cores taken here weaken the opponent in the direction
                # that flatters this arm.
                #
                # NO RATIO IS QUOTED HERE, deliberately. This comment used to state
                # a cost magnitude that the sibling fence on `rollout_threads`
                # RETRACTS by measurement -- so the file asserted a figure and called
                # the same figure wrong three hundred lines apart, and a reader
                # landing on either had no way to tell which was live. The
                # measurement, its two disagreeing derivations and the reason neither
                # is checkable from a checkout live in ONE place, at that fence; read
                # it there. Nothing is restated here, because a second copy is a
                # second thing to go stale and this fence's argument does not need
                # the magnitude: cores taken from a time-budgeted opponent whose
                # realized work is recorded nowhere flatter this arm at any ratio
                # above one.
                raise ValueError(
                    f"rollout_threads={self.rollout_threads} > 1 requires "
                    "rollout_threads_cpu_budget_ack=True. The paired-eval opponent is "
                    "TIME-budgeted and thinks concurrently with this search on the same "
                    "host, and its realized work is not recorded anywhere, so cores taken "
                    "here weaken the opponent in the direction that flatters this arm. Set "
                    "the ack only after checking cores against the run's shard concurrency."
                )
        if type(self.root_prior_exact_aggregate) is not bool or (
            self.root_prior_exact_aggregate and not self.override_telemetry
        ):
            raise ValueError("root_prior_exact_aggregate requires boolean opt-in and override_telemetry")
        if self.rollout_leaf_shadow:
            if self.leaf_eval != "model":
                raise ValueError(
                    "rollout_leaf_shadow=True requires leaf_eval='model': it audits "
                    "the production encoded model-leaf search, not the sequential "
                    f"path (got leaf_eval={self.leaf_eval!r})."
                )
            if not self.model_priors:
                raise ValueError(
                    "rollout_leaf_shadow=True requires model_priors=True: the "
                    "diagnostic must traverse the same model-prior tree as the "
                    "production configuration it audits."
                )
            if self.rollout_count <= 0 or self.rollout_max_plies <= 0 or self.rollout_threads <= 0:
                raise ValueError(
                    "rollout_leaf_shadow=True requires positive rollout_count, "
                    "rollout_max_plies, and rollout_threads."
                )
            if self.rollout_policy != "uniform":
                raise ValueError(
                    "rollout_leaf_shadow=True requires rollout_policy='uniform' "
                    "(the only in-crate oracle currently implemented)."
                )
            if self.rollout_threads > 1 and not self.rollout_threads_cpu_budget_ack:
                raise ValueError(
                    f"rollout_threads={self.rollout_threads} > 1 requires "
                    "rollout_threads_cpu_budget_ack=True for rollout_leaf_shadow: "
                    "the paired opponent is time-budgeted and must not be silently "
                    "weakened by shadow rollout CPU contention."
                )
        if self.leaf_eval == "model":
            if not self.model_path or not self.checkpoint_path or not self.tables_path:
                raise ValueError(
                    "leaf_eval='model' requires model_path, checkpoint_path, and tables_path."
                )
            if self.search_sims <= 0 or self.search_batch <= 0 or self.search_depth <= 0:
                raise ValueError(
                    "search_sims, search_batch, and search_depth must be positive."
                )
            if self.search_batch > self.search_sims:
                raise ValueError(
                    "search_batch must be <= search_sims (keep batch << sims; "
                    "docs/crate_search_design.md review caveats)."
                )
            if self.early_stop and not 0 < self.early_stop_min_sims <= self.search_sims:
                # Against `search_sims`, which on a DYNAMIC cell is the TOTAL for
                # the decision rather than a per-world budget -- so passing here
                # does not mean the floor fits every rung. `_search_model` clamps it
                # to the rung; see the note there for why clamping is the
                # conservative direction and not a relaxed bar.
                raise ValueError(
                    "early_stop_min_sims must be in 1..=search_sims when early_stop "
                    "is enabled. On a dynamic cell search_sims is the TOTAL budget "
                    "for a decision, so a floor that passes here can still exceed an "
                    "individual rung's per-world share; it is clamped to the rung."
                )
            if (
                isinstance(self.model_native_batch_guard_ms, bool)
                or not isinstance(self.model_native_batch_guard_ms, int)
                or self.model_native_batch_guard_ms < 0
            ):
                raise ValueError(
                    "model_native_batch_guard_ms must be a nonnegative integer."
                )
            if (
                self.model_native_batch_guard_ms > 0
                and self.model_decision_time_ms is None
            ):
                raise ValueError(
                    "model_native_batch_guard_ms requires model_decision_time_ms to be set."
                )
            if self.model_decision_time_ms is not None:
                if self.model_decision_time_ms <= 0:
                    raise ValueError(
                        "model_decision_time_ms must be positive when set."
                    )
                if self.model_native_batch_guard_ms >= self.model_decision_time_ms:
                    raise ValueError(
                        "model_native_batch_guard_ms must be smaller than "
                        "model_decision_time_ms."
                    )
                if self.early_stop:
                    raise ValueError(
                        "model_decision_time_ms requires early_stop=False: both "
                        "mechanisms can end a search early, but certify different "
                        "properties and must not share a result in v1."
                    )
                if self.depth_min is not None or self.worlds_min is not None:
                    raise ValueError(
                        "model_decision_time_ms requires a fixed search allocation; "
                        "depth_min/worlds_min can issue later rungs after a deadline."
                    )
            if self.model_world_workers > 1:
                if self.early_stop:
                    raise ValueError(
                        "model_world_workers > 1 requires early_stop=False: a stopped "
                        "world's replay set depends on completed-world order."
                    )
                if self.model_device != "cpu":
                    raise ValueError(
                        "model_world_workers > 1 currently requires model_device='cpu': "
                        "each worker owns an independent model, and multi-device scheduling "
                        "has not been qualified."
                    )
                if self.depth_min is not None or self.worlds_min is not None:
                    raise ValueError(
                        "model_world_workers > 1 requires a fixed search allocation; "
                        "the dynamic ladder's later rungs are order-sensitive."
                    )
            if (self.depth_min is not None or self.worlds_min is not None) and (
                self.search_sims < self.worlds
            ):
                # A LADDER cell divides `search_sims` across its worlds, so a
                # budget below the world cap cannot give every world a simulation.
                # An earlier revision clamped instead, and the clamp was worse than
                # the config it was rescuing: at search_sims=2, worlds=4,
                # worlds_min=3 it ran TWO worlds while the floor said three -- it
                # broke the very floor that turned the axis dynamic -- and it left
                # rung 0 asking for fewer worlds than `decide()` had already
                # charged, which put a FALSE 0.25 into `world_search_abort_rate`
                # (the mirror of the -1.75 that review found). Refused instead:
                # this is not a config anyone wants, and degrading it silently
                # produces a cell whose name does not describe what ran.
                raise ValueError(
                    "search_sims must be >= worlds on a dynamic cell "
                    f"(got search_sims={self.search_sims}, worlds={self.worlds}); "
                    "search_sims is the TOTAL budget divided across belief worlds, "
                    "so a smaller budget cannot give every world one simulation."
                )
            if self.depth_min is not None and not (
                LADDER_MIN_DEPTH_FLOOR <= self.depth_min <= self.search_depth
            ):
                # The floor is 2, not 1, and that is a STRENGTH constraint rather
                # than a taste: a one-ply search is no better than the raw policy,
                # so a ladder allowed to start at depth 1 would spend its cheapest
                # and most common rung forfeiting the entire search advantage --
                # measured in this programme at raw ~44% against search ~54%.
                raise ValueError(
                    f"depth_min must be in {LADDER_MIN_DEPTH_FLOOR}..=search_depth "
                    f"when set (got {self.depth_min} with "
                    f"search_depth={self.search_depth}); depth 1 is one-ply and no "
                    "better than the raw policy."
                )
            if not 0.0 <= self.ladder_saturation <= 1.0:
                raise ValueError(
                    f"ladder_saturation must be in 0.0..=1.0 (got {self.ladder_saturation})."
                )
            if self.worlds_min is not None and not 0 < self.worlds_min <= self.worlds:
                raise ValueError(
                    "worlds_min must be in 1..=worlds when set "
                    f"(got {self.worlds_min} with worlds={self.worlds})."
                )
        elif self.early_stop:
            raise ValueError("early_stop is supported only with leaf_eval='model'.")
        elif self.model_decision_time_ms is not None:
            raise ValueError(
                "model_decision_time_ms is supported only with leaf_eval='model'."
            )
        elif (
            isinstance(self.model_native_batch_guard_ms, bool)
            or not isinstance(self.model_native_batch_guard_ms, int)
            or self.model_native_batch_guard_ms != 0
        ):
            # Like the whole-decision clock, the guard has no implementation
            # outside the encoded model-search path.  Accepting a non-default
            # or malformed value there would make a serialized policy appear
            # to have a deadline behavior that it cannot execute.
            raise ValueError(
                "model_native_batch_guard_ms is supported only with leaf_eval='model'."
            )
        elif self.model_world_workers != 1:
            raise ValueError(
                "model_world_workers is supported only with leaf_eval='model'."
            )
        elif self.depth_min is not None or self.worlds_min is not None:
            # Same standing as early_stop: the ladder re-invokes the native model
            # search, so outside leaf_eval='model' it would do nothing and the
            # cell would claim a dynamic budget it never had.
            raise ValueError(
                "depth_min/worlds_min are supported only with leaf_eval='model'."
            )
        if self.override_telemetry and self.leaf_eval != "model":
            # Refused rather than silently zero. The measurement needs the
            # model's root priors, which only the model path computes, so on any
            # other leaf_eval every counter would read 0 -- indistinguishable
            # from "search never overrides the model", which is the exact
            # always-reads-zero failure this counter exists to avoid.
            raise ValueError(
                "override_telemetry is supported only with leaf_eval='model'."
            )
        if self.root_selector_shadow:
            if self.leaf_eval != "model":
                raise ValueError(
                    "root_selector_shadow is supported only with leaf_eval='model'."
                )
            if not self.override_telemetry:
                raise ValueError(
                    "root_selector_shadow requires override_telemetry=True so its "
                    "per-decision root-arm witness is retained."
                )
            if self.worlds != 1:
                raise ValueError(
                    "root_selector_shadow requires worlds=1: the first selector "
                    "comparison is one-world only, before any belief aggregation "
                    "rule is designed."
                )
            if self.early_stop:
                raise ValueError(
                    "root_selector_shadow requires early_stop=False: a visit-lock "
                    "stopping rule certifies visit-max, not Q-max stability."
                )
            if self.depth_min is not None or self.worlds_min is not None:
                raise ValueError(
                    "root_selector_shadow requires a fixed search allocation; "
                    "depth_min/worlds_min would make its completed-tree budget dynamic."
                )
            if self.model_decision_time_ms is not None:
                raise ValueError(
                    "root_selector_shadow requires model_decision_time_ms=None: "
                    "the shadow reads a completed fixed-work tree, not a deadline "
                    "prefix."
                )
        if self.fpu_reduction is not None and not 0.0 <= self.fpu_reduction <= 1.0:
            # Refused here as well as in the crate: Q is a win probability, so a
            # negative reduction is a first-play BONUS -- the opposite of the
            # mechanism -- and a shard that typed one would otherwise discover
            # it only from the search behaving backwards.
            raise ValueError(
                "fpu_reduction must be in 0.0..=1.0 when set, "
                f"got {self.fpu_reduction!r}."
            )


def _world_failure_key(error: EngineWorldUnsupported) -> str:
    """Return a telemetry key that keeps the CAUSE while bounding cardinality.

    Fallback attribution is only useful at the granularity you can act on. An
    allowlist of reasons-that-carry-detail used to leave the rest as bare slugs,
    which is how ``materialization_blocker`` reached 2811 failures in the
    2026-07-26 study with no indication of WHICH blocker — the taxonomy that
    would have named the fix on day one. So detail is now the default.

    Cardinality is the reason the allowlist existed, and it is real: details
    naming a species or a slot would mint a key per species. Rather than drop
    those causes, strip the per-instance operand and keep the token KIND, so
    ``item-state-removed:Zapdos`` and ``item-state-removed:Snorlax`` share one
    actionable bucket.
    """

    detail = error.detail
    if error.reason == "materialization_blocker":
        _, _, tokens = detail.partition(":")
        kinds = sorted(
            {_blocker_bucket(str(token)) for token in tokens.split(",") if token.strip()}
        )
        return f"{error.reason}: {', '.join(kinds)}" if kinds else error.reason
    return f"{error.reason}: {detail}"


def _blocker_bucket(token: str) -> str:
    """Bucket one blocker token at the granularity that names its fix.

    Stripping the operand is right for ``item-state-*``, whose operand is a
    species -- one bucket per species is unbounded noise and the species is not
    what you would change. It is wrong for ``baton-pass``, where the operand is
    the VOLATILE and is the entire actionable content: the 2026-07-28 power run
    reported a bare ``materialization_blocker: baton-pass`` and gave no way to
    tell whether it was a Substitute worth supporting or a Bide worth refusing.
    The volatile ids are a small closed set, so keeping them stays bounded.
    """

    kind, _, operand = token.strip().partition(":")
    if kind == "baton-pass" and operand:
        return f"{kind}:{operand}"
    return kind


# Budget for one crate-error `world_failure_reasons` key. Was 160, which the
# attract sub-case split (#1030) outgrew: the refusal message is
# `attribution-unsafe renderer branch rejected before <lane>: <slugs>`, whose
# prefix alone eats ~68 chars, and one fully-live attract slug is 68 more
# (`attract_empty_tail_ambiguous:paralyzed+miss+noop+volatile+cannot_act`). Two
# sides refusing with DIFFERENT slug sets is routine and blew straight past 160.
_REASON_DETAIL_LIMIT = 512

# Addresses retained per fallback CLASS. Three is enough to replay one, confirm it
# reproduces, and see whether a second instance is the same shape.
#
# Bounds the report at 3 x distinct keys. That multiplicand is DATA-DEPENDENT, not a
# fixed taxonomy: crate reason keys interpolate operands (species in `'Pelipper' has
# public Rest skippedTime`, and engine_world.py mints keys carrying turn numbers and
# max-HP values), so the key space is bounded in LENGTH by _bounded_reason_detail but
# never in COUNT. Era 57 MEASURED 79 distinct raw keys (72 after the analyzer collapses
# the `crate_search: ` prefix), so ~237 small entries. Both counts come from
# analyze_probe.py over the era-57 shard reports, which survive on the shared PVC --
# it is the fallback ADDRESSES that were lost with the pods, since those were only ever
# written to pod stdout. An earlier version of this comment said the reports died too,
# and called the raw count unmeasured on that basis; it took one query to disprove.
#
# 79 is comfortably under the ceiling below, but it is a MEASUREMENT of one campaign,
# not a property of the key space, which is why the ceiling exists. Independently
# corroborated during review from 124 world_failure_reasons dumps recovered from pod
# logs on a different (51-patch) build: 33 raw -> 30 collapsed, a 1.10x ratio against
# this 79/72 = 1.097. Corroboration, not reproduction -- that recovery had no PVC
# access. In those 33 keys, 19 carried a species, 1 a move, and NONE carried a number,
# so the turn-number and max-HP key generators have zero observed instances.
_FALLBACK_SAMPLES_PER_CLASS = 3

# Ceiling on distinct keys, so the report size is bounded UNCONDITIONALLY rather than
# by however many classes the data happens to mint. 256 is ~3x the 79 raw keys era 57
# actually produced. Reason keys are EXEMPT (see _fallback), so the key total is the
# ceiling plus at most 7 and the worst case is ~790 entries -- measured 262 keys / 786
# entries / 124 KB. Overflow is COUNTED and emitted, never silently dropped: a truncated
# sample that looks complete is how a coverage claim goes wrong.
_FALLBACK_SAMPLE_KEY_CEILING = 256

# The attribute an ABORTING native search hangs its accumulated sub-case counts on, so a
# world that dies still reports what it observed. Must equal `ABORT_PAYLOAD_ATTR` in
# `rust/pokezero-search/src/abort_telemetry.rs`; a rename on either side silently zeroes
# the abort arm, which is the failure mode this whole change exists to fix, so the two
# spellings are asserted against each other in tests/test_engine_search.py.
#
# NAMESPACED rather than named after the report key (`lossy_subcases`). This is read off
# an arbitrary caught exception, and a generic name would let an unrelated exception that
# happens to carry that attribute inject counts into a measurement channel.
_ABORT_LOSSY_SUBCASES_ATTR = "pokezero_lossy_subcases"


def _bounded_reason_detail(text: str, limit: int = _REASON_DETAIL_LIMIT) -> str:
    """Bound a telemetry reason so overflow is VISIBLE, never silently aliasing.

    A plain ``text[:limit]`` is the wrong instrument for a measurement key. It
    drops the tail without saying so, and — worse — two different reasons that
    share a prefix collapse onto the SAME key: the attract sub-case sets
    ``{paralyzed+cannot_act, paralyzed+miss}`` and
    ``{paralyzed+cannot_act, paralyzed+miss+volatile}`` both truncated to the
    identical ``...paralyzed+mis`` bucket at 160. The `+volatile` arm is exactly
    the non-downgradeable mass the split exists to find, so the old seam could
    hide the answer inside a bucket that looked like a different question.

    Overflow now carries a digest of the FULL text, so distinct reasons keep
    distinct keys and the truncation announces itself in the label rather than
    having to be inferred from a suspiciously round length.
    """

    if len(text) <= limit:
        return text
    digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:12]
    suffix = f"~trunc:{digest}"
    # A limit too small to hold the suffix keeps the digest and drops the head:
    # the identity of the reason is worth more than a few leading characters,
    # and returning something LONGER than the requested bound would defeat the
    # only job this function has. `max(..., 0)` alone did not guard this.
    if limit <= len(suffix):
        return suffix[:limit]
    return f"{text[: limit - len(suffix)]}{suffix}"


# The closed vocabulary for `EngineSearchStats.choices_unmapped_causes`.
#
# Closed and greppable on purpose, the same discipline `UNRENDERABLE_FAMILY_ORDER` applies in
# the Rust renderer: a diagnosis counter whose keys are open-ended cannot be aggregated across
# an era, and an unregistered token is how a class silently stops being rankable.
# Named constants, so a typo is a NameError rather than a silently unregistered key. Review
# mutated the bare `"no_action_candidates"` literal at the call site to
# `"no_action_candidate"` and all 293 tests passed -- the vocabulary was enforced only by
# tests that never touched the production path.
_CAUSE_NO_ACTION_CANDIDATES = "no_action_candidates"
_CAUSE_AGGREGATED_EMPTY = "aggregated_empty"
_CAUSE_SWITCH_ONLY = "all_unmapped_switch_only"
_CAUSE_LEGALITY_MISMATCH = "all_unmapped_legality_mismatch"

#: Normalized ids for the crate's display of `MoveChoice::None` -- the engine's forced no-move.
#: Showdown names the same forced action `recharge` on a recharge turn and `struggle` when the
#: request would otherwise offer no move at all. ONE engine token, TWO request spellings; both
#: translations, and the admission test the Struggle one needs, live in `_map_choices`.
_ENGINE_FORCED_NO_MOVE_IDS = frozenset({"nomove", "none"})
_CAUSE_NO_LEGAL_ACTION = "no_legal_action_offered"
_CAUSE_NO_POSITIVE_WEIGHT = "mapped_but_no_positive_weight"
_CAUSE_UNCLASSIFIED = "unclassified_cause"

_CHOICES_UNMAPPED_CAUSES = (
    # The request carried no `action_candidates` at all. Not a legality mismatch -- the
    # observation itself is missing the field, so this is a plumbing failure, not a
    # belief/engine disagreement.
    _CAUSE_NO_ACTION_CANDIDATES,
    # The search produced no choices to map. Distinct from every choice failing: there was
    # nothing to fail. Reachable when every world aborted but the caller did not take the
    # `crate_search_failed` exit first.
    _CAUSE_AGGREGATED_EMPTY,
    # Every proposed choice failed to map AND no move was legal in the request. This is a
    # SWITCH-ONLY decision -- a force switch, or an active mon with no usable move -- and the
    # engine proposed only moves. The fix belongs on the policy side: propose a switch.
    _CAUSE_SWITCH_ONLY,
    # Every proposed choice failed to map WHILE some move WAS legal. The engine's world and
    # the request disagree about WHICH move is legal: PP exhaustion, Taunt, Disable, or a
    # choice/Encore lock. A belief or PP-derivation bug, not a policy one.
    _CAUSE_LEGALITY_MISMATCH,
    # Choices mapped, but every weight was non-positive, so `weight > best_weight` never
    # fired against the 0.0 seed. A zero-visit search rather than a mapping failure.
    #
    # PRECEDENCE, NOT EXCLUSIVITY. An earlier comment claimed this is "invisible in
    # `unmapped_choices`, since nothing was unmapped". False: with
    # `{"surf": 1.0, "earthquake": 0.0}` where only `earthquake` maps, this token fires AND
    # `unmapped_choices` records `surf`. The token names the PROXIMATE blocker -- the weight
    # comparison -- so a tail where most choices failed to map and one mapped at 0.0 is filed
    # here rather than as a legality mismatch. Defensible, but it means the two counters
    # overlap, and any inference of the form "unmapped_choices is non-empty, therefore this
    # cause is ruled out" is invalid.
    _CAUSE_NO_POSITIVE_WEIGHT,
    # NO legal action of any kind -- neither a move nor a switch. Split out of
    # `all_unmapped_switch_only`, which was reporting "policy: propose a switch" for an empty
    # candidate list, all-illegal candidates, an out-of-range mask, and an all-False mask.
    # None of those is a game state; all are plumbing or mask bugs.
    _CAUSE_NO_LEGAL_ACTION,
    # LAST, and emitted by no branch of `_classify_unmapped` -- reachable only through
    # `_registered_cause_or_unclassified`. Registered anyway, because the first version left
    # it OUT and that made the function whose job is keeping this vocabulary closed the one
    # thing able to emit a key outside it: an era aggregator iterating this tuple would drop
    # the bucket, silently losing the very class the degradation exists to keep measurable.
    # The Rust precedent this mirrors does the same and reasons about it explicitly --
    # `UNRENDERABLE_FAMILY_ORDER` has 14 entries where 13 arms can emit, and its comment
    # spells out that the 14th is reachable only through the degradation.
    _CAUSE_UNCLASSIFIED,
)


#: Why a SEARCHED decision could not be scored for a model override. Closed and
#: greppable, for the same reason `_CHOICES_UNMAPPED_CAUSES` is: an override rate
#: whose denominator excluded some decisions is only readable if the excluded set
#: can be named, and these five have different owners entirely.
_OVERRIDE_UNMEASURED_NO_PRIORS = "no_root_priors"
_OVERRIDE_UNMEASURED_ARMS_ABSENT = "prior_arms_absent"
_OVERRIDE_UNMEASURED_ARMS_MISALIGNED = "prior_arms_misaligned"
_OVERRIDE_UNMEASURED_PARTIAL_WORLDS = "priors_missing_in_some_worlds"
_OVERRIDE_UNMEASURED_UNMAPPED = "model_choice_unmapped"
_OVERRIDE_UNMEASURED_CAUSES = (
    # The crate priced no root priors for this decision: `model_priors` off, or a
    # root the prior path refused (an option list the action map could not
    # resolve, a prior row that underflowed, a root with a single forced
    # `MoveChoice::None`). The model has no argmax here to disagree with, and
    # calling that agreement would understate the override rate.
    _OVERRIDE_UNMEASURED_NO_PRIORS,
    # Priors are present but unpaired: `root_priors` is there and the arms carry
    # no `prior` column. That is a STALE IMAGE running new Python -- the crate
    # emits the column whenever the flag reaches it -- and it is the one cause
    # that means "the measurement is not installed", not "this decision resisted
    # measurement".
    _OVERRIDE_UNMEASURED_ARMS_ABSENT,
    # Names and values disagree in LENGTH. Defensive: the crate writes both off
    # one stat vector, so this cannot happen without a crate bug -- but pairing
    # them anyway would silently attribute one arm's prior to another arm, which
    # is a wrong answer rather than a missing one.
    _OVERRIDE_UNMEASURED_ARMS_MISALIGNED,
    # SOME searched worlds priced root priors and some did not. The model's
    # decision-level argmax is the prior mass aggregated the same way visits are,
    # so a subset aggregate is a different quantity from the one the rate claims
    # to measure. Refused rather than approximated.
    _OVERRIDE_UNMEASURED_PARTIAL_WORLDS,
    # The model's argmax display does not name any legal request action. The
    # search's own choice mapped (or the decision would have fallen back), so
    # this is a real engine/request vocabulary gap confined to the arm the model
    # liked most -- and it is NOT counted in `unmapped_choices`, by design: this
    # probe must not move a counter a stop condition reads.
    _OVERRIDE_UNMEASURED_UNMAPPED,
)

# Public durable-evidence vocabulary.  The guided-vs-raw sidecar consumes this
# exact set when it binds an unmeasured root to its source-derived cause.
OVERRIDE_UNMEASURED_CAUSE_VALUES = frozenset(_OVERRIDE_UNMEASURED_CAUSES)


#: Forkable disagreement addresses retained per policy. The fork probe
#: (section 4b) samples ~50; 64 covers it with headroom while keeping the block
#: small enough to ride in every shard report. Overflow is COUNTED
#: (`override_disagreement_addresses_dropped`), never silently dropped -- a
#: truncated sample that looks complete is how a coverage claim goes wrong.
_OVERRIDE_DISAGREEMENT_ADDRESSES = 64

#: Per-decision root rows retained per policy. A 100-game shard makes a few
#: thousand decisions, so this holds a whole ordinary cell; past it the block
#: truncates and `root_decision_rows_dropped` says by how much. Sized against the
#: shard, not the campaign: at ~200 bytes a row this is a ~800 KB ceiling, next to
#: the ~124 KB the fallback address store is bounded at.
_ROOT_DECISION_ROWS = 4096


def _registered_override_cause(cause: str) -> str:
    """Degrade an unregistered override-unmeasured cause, same rule as below.

    Separate vocabulary, separate degradation: folding these into
    `_CHOICES_UNMAPPED_CAUSES` would put a telemetry token into the closed set a
    campaign stop condition is defined on.
    """
    return cause if cause in _OVERRIDE_UNMEASURED_CAUSES else _CAUSE_UNCLASSIFIED


def _registered_cause_or_unclassified(cause: str) -> str:
    """Degrade an unregistered cause instead of trusting the caller.

    The Rust renderer's `registered_family_or_unclassified` does exactly this on the
    PRODUCTION path, and its comment explains why: a token nobody registered cannot be
    aggregated across an era, and an `assert` here would be worse than a bad key, because
    pyo3 maps a panic to `PanicException` and kills the campaign worker.

    The first version of this counter had no runtime reader of `_CHOICES_UNMAPPED_CAUSES` at
    all -- it was enforced only by tests that never executed `_map_choices`, so review
    mutated a bare string literal at the call site and 293 tests passed. Named constants
    make that a `NameError`; this makes a dynamically-built token measurable rather than
    silent.
    """

    return cause if cause in _CHOICES_UNMAPPED_CAUSES else _CAUSE_UNCLASSIFIED


def _classify_unmapped(
    *,
    aggregated: Mapping[str, float],
    mapped_any: bool,
    any_legal_move: bool,
    any_legal_switch: bool,
) -> str:
    """Name WHY `_map_choices` is about to return None.

    Keyword-only, so a future argument cannot be silently absorbed into the wrong slot --
    every parameter here is a bool or a mapping and three of them are bools, which is
    precisely the shape where positional calls go wrong unnoticed.
    """

    if not aggregated:
        return _CAUSE_AGGREGATED_EMPTY
    if mapped_any:
        # Something mapped, so the failure is the weight comparison, not the mapping.
        return _CAUSE_NO_POSITIVE_WEIGHT
    if any_legal_move:
        return _CAUSE_LEGALITY_MISMATCH
    if not any_legal_switch:
        # NO legal action of any kind. The request offered nothing -- not a switch-only
        # decision, and emphatically not a policy bug. An earlier version of this function
        # folded this into `switch_only` while its own comment admitted it was "a different
        # bug entirely", which is precisely the collapse this counter exists to prevent: an
        # operator reading `switch_only` goes and reads the policy, when the truth may be a
        # mask off-by-one or an empty candidate list. The separating bool was already
        # computed, passed in, and then deleted.
        return _CAUSE_NO_LEGAL_ACTION
    return _CAUSE_SWITCH_ONLY


def world_cache_key(record: Mapping[str, Any], side_key: str) -> tuple[str, str, str]:
    """Identity of a SEARCH PROBLEM, for collapsing duplicate belief draws.

    Two sampled worlds with the same serialized state, the same context and the
    same seat are not two hypotheses; they are one hypothesis drawn twice.

    The per-world SEED is deliberately excluded. Differing seeds are exactly
    what makes two identical completions look like distinct searches, which is
    the redundancy being removed -- include the seed and the collapse never
    fires.
    """
    return (str(record["state_str"]), str(record["ctx_json"]), str(side_key))


@dataclass(frozen=True)
class _ParallelWorldPrefetch:
    """A completed or safely skipped parallel native-world task.

    Deadline mode cannot infer a native request's budget at aggregation time:
    by then sibling worlds may have consumed the whole decision wall.  The
    worker therefore carries the exact budget used at its own invocation back
    to the serial, source-order report-absorption path.  ``skipped`` means the
    task observed no remaining whole-decision time before it invoked native;
    it is a policy-budget event, not a native refusal.
    """

    completed: bool
    payload: Any = None
    time_budget_ms: int | None = None
    native_invocation_started: bool = False
    skipped: bool = False


@dataclass
class EngineMctsStats:
    """Cumulative per-policy telemetry; every fallback is counted, never hidden."""

    decisions: int = 0
    searched_decisions: int = 0
    fallback_decisions: int = 0
    # Decisions an ORACLE-BELIEF arm injected the TRUE world for (value-gap plan
    # §4a). Incremented by whatever harness installs `fixed_override` per
    # decision, NOT by the search: a config flag can only witness that the arm was
    # REQUESTED, and this campaign already learned the difference the expensive way
    # on opponent priors (accepted, then refused inside the crate, reported as a
    # clean null). Zero on every other arm; equal to `decisions` on a healthy
    # oracle run, which is the check.
    oracle_belief_decisions: int = 0
    # Decisions where the removal signal fired (a mon's item is publicly
    # stripped or consumed): worlds constructed with that item cleared instead
    # of failing closed. Localizes which battles exercise the removal path.
    # TELEMETRY ONLY (PR #741 review note): a decision where several mons carry
    # the signal — or where both this and item_override_decisions fire — bumps
    # each counter once per decision, so the counters can co-occur/over-count
    # relative to distinct battles; nothing gates on them.
    removed_item_decisions: int = 0
    # Decisions where the Trick-swap current-item override fired (a mon
    # publicly holds a protocol-confirmed item that is not the sampled
    # assignment): worlds constructed with the revealed CURRENT item
    # substituted instead of failing closed. Telemetry only, as above.
    item_override_decisions: int = 0
    worlds_attempted: int = 0
    # Worlds that survived CONSTRUCTION and were handed to the search. The
    # difference between this and `worlds_attempted` is belief-sampling and
    # world-building failure; the difference between this and `worlds_searched`
    # is the search ABORTING on an attribution-unsafe branch. Without this
    # counter those two very different defects are only separable by parsing the
    # `world_failure_reasons` taxonomy, which is why the second one has been
    # invisible. See `world_search_abort_rate` in `to_dict`.
    worlds_constructed: int = 0
    #: World-SEARCH attempts, charged once per world per rung. Distinct from
    #: `worlds_constructed`, which is a CONSTRUCTION count and is rightly charged
    #: once per decision: a ladder re-searches the same constructed worlds at each
    #: rung, so `worlds_searched` can exceed `worlds_constructed` and the abort rate
    #: computed against construction went NEGATIVE (measured -1.75). Found in review.
    world_search_attempts: int = 0
    worlds_searched: int = 0
    # Whole-decision deadline telemetry. A "skipped" world is a constructed
    # hypothesis the deadline prevented us from handing to native search; it is
    # deliberately not a crate abort and must not inflate world_search_abort_rate.
    model_time_budget_decisions: int = 0
    model_time_budget_exhausted_decisions: int = 0
    model_time_budget_skipped_worlds: int = 0
    model_time_budget_overshoot_seconds: float = 0.0
    # Duplicate draws folded into another world's search (drawn N, searched 1
    # at N x budget), so `worlds_searched - worlds_collapsed ==
    # unique_worlds_searched`. Both sides count SUCCEEDING searches only: a
    # search that aborts contributes no records to `worlds_searched`, so
    # counting its collapse here would make the identity negative.
    worlds_collapsed: int = 0
    # Distinct belief completions that were searched AND returned a report.
    # Aborted searches are not counted here -- they are counted, per world draw,
    # in `world_failure_reasons`.
    unique_worlds_searched: int = 0
    # Fixed-work model decisions that dispatched independent belief-world
    # searches concurrently. Invocations are separate because duplicate belief
    # draws may collapse to one native tree.
    model_world_parallel_dispatches: int = 0
    model_world_parallel_invocations: int = 0
    total_iterations: int = 0
    search_wall_seconds: float = 0.0
    decision_wall_seconds: float = 0.0
    world_failure_reasons: Counter = field(default_factory=Counter)
    fallback_reasons: Counter = field(default_factory=Counter)
    # ADDRESSES, not just counts. A fallback is fully identified by
    # (battle_id, round, seat) -- the battle id carries the seed, so any entry
    # here replays as a single turn. Until this existed the addresses lived only
    # in pod logs, and deleting a Job deleted them: the era-57 probe left aggregate
    # counts and zero way to reproduce any of the 7,498 fallbacks it recorded, so no
    # refusal class could be debugged from a campaign run.
    #
    # Keyed BY CLASS and capped per class rather than globally. A global cap fills
    # with the dominant class -- era 57 was 49.5% one reason -- and the classes you
    # most need an address for are the rare ones. Keyed by fallback REASON too, for
    # the same argument on the other axis (see _fallback). Bounded by
    # _FALLBACK_SAMPLES_PER_CLASS x distinct keys.
    fallback_samples: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # ADDRESSES discarded because the class ceiling was hit -- one per dropped
    # occurrence, NOT one per lost class. Named for the unit it measures: it was
    # `..._keys_dropped`, and it read 1,001 where 2 classes had been lost, which is the
    # cite-a-number-for-a-different-quantity mistake this campaign keeps making.
    # Non-zero means the sample is INCOMPLETE across classes.
    fallback_sample_addresses_dropped: int = 0
    unmapped_choices: Counter = field(default_factory=Counter)
    # WHY `_map_choices` returned None, which `unmapped_choices` cannot say.
    #
    # `choices_unmapped` was 29 fallback decisions on era 60 and is a stop-condition term
    # in its own right -- GOAL.md requires it at zero independently of the fallback rate --
    # but the reason is a single opaque literal. So era 60 could say the class was 29 and not
    # one word about which cause produced it.
    #
    # FOUR call sites, not three, and the fourth is NOT a decision: the early-stop path calls
    # `_map_choices` as a PROBE to validate a locked choice, and on None it clears the lock
    # and proceeds -- the decision may then succeed. So this counter is NOT a partition of
    # `fallback_reasons["choices_unmapped"]`; a probe miss increments it with no fallback, and
    # a decision whose probe AND real call both miss contributes two. Latent today, since
    # early stop defaults off and no shipped config enables it, but the arithmetic matters to
    # anyone who tries to reconcile the two counters.
    #
    # This is the same shape of gap that `ambiguous_unrenderable` had before its family
    # split: one key at meaningful volume, no way to scope the fix. That split is what let
    # era 60 rank the abort channel at all, and it is the reason this counter exists.
    #
    # Deliberately NOT a sub-cased reason. `fallback_reasons` is a closed 7-literal set and
    # the per-decision address store bounds itself on that ("The reason set is closed and
    # small (7 literals), so this adds at most 7 keys"). Sub-casing the reason would
    # multiply the address keys and silently weaken that bound. A separate counter carries
    # the diagnosis with no effect on the reason vocabulary.
    #
    # The token set is closed and greppable; see `_CHOICES_UNMAPPED_CAUSES`.
    choices_unmapped_causes: Counter = field(default_factory=Counter)
    # Model-mode telemetry (zero on the hp_fraction path).
    model_evals: int = 0
    # Actual native invocations, never multiplied by duplicate belief weight.
    policy_opponent_invocations: int = 0
    policy_opponent_evals: int = 0
    policy_opponent_provider_calls: int = 0
    policy_opponent_samples: int = 0
    policy_opponent_wall_seconds: float = 0.0
    # Native per-phase search wall (crate-measured, never derived by
    # subtraction): leaf encoding, model forwards, and tree work. These are the
    # inputs to the depth/throughput study's phase attribution
    # (docs/mcts_depth_strength_eval_plan.md section 4).
    encode_wall_seconds: float = 0.0
    model_wall_seconds: float = 0.0
    tree_wall_seconds: float = 0.0
    # Sub-slice of encode_wall_seconds: per-leaf FoldStateInner deep clones.
    fold_clone_wall_seconds: float = 0.0
    # Encode decomposition: instruction->protocol-text rendering, the fold's
    # re-parse of that text, the observation tensor build, and action mapping.
    render_wall_seconds: float = 0.0
    fold_advance_wall_seconds: float = 0.0
    tensor_wall_seconds: float = 0.0
    action_map_wall_seconds: float = 0.0
    # tensor_s split: engine-state row inputs, the fold's derived products
    # (rebuilt per leaf), and the array write.
    row_input_wall_seconds: float = 0.0
    products_wall_seconds: float = 0.0
    row_write_wall_seconds: float = 0.0
    lossy_renders: int = 0
    # Sub-cases that were COUNTED rather than refused, keyed like world_failure_reasons.
    # A class that stops refusing must not stop being visible: `sleeptalk_...:ambiguous`
    # used to appear in `world_failure_reasons` precisely BECAUSE it aborted the world, so
    # making it usable would have deleted the only number that tracked it. Two eras were
    # spent unable to say what had changed in a class; that is the cost this avoids.
    lossy_subcase_renders: Counter = field(default_factory=Counter)
    attribution_unsafe_renders: int = 0
    # Preserve the historical aggregate and split it by scope. A root fallback
    # affects the live selected action; an interior fallback is a simulated
    # node that may intentionally lack an authoritative request label space.
    prior_fallbacks: int = 0
    root_prior_fallbacks: int = 0
    branch_prior_fallbacks: int = 0
    # Interior fallback reasons are branch events. They explain whether a
    # uniform simulated child came from an unavailable action surface, a model
    # row/mass problem, or a tree-shape disagreement; they are never a live
    # action-fallback denominator.
    branch_prior_fallback_reasons: Counter = field(default_factory=Counter)
    # Root-order resolution observed by native opponent-prior invocations.
    # This is per invocation (like the fallback counters above): a replayed
    # world is a second source-bound native call and therefore a second audit
    # observation, not a silently collapsed duplicate.
    opponent_request_order_statuses: Counter = field(default_factory=Counter)
    # The strict cross-tab for the refusal diagnostic.  The status totals above
    # say which root-order outcomes occurred; this counter says which outcome
    # owned each live root-prior fallback.  Without it, a mixed run could show
    # both a refusal and a later mapping failure but could not attribute the
    # fallback to either one.
    opponent_request_order_root_fallback_statuses: Counter = field(
        default_factory=Counter
    )
    # A distinct, source-witnessed zero-fallback event: an unresolved public
    # opponent order at a root with no opponent choice to seed. It is not a
    # fallback, so never add it to the fallback ledger.
    opponent_request_order_root_omission_statuses: Counter = field(
        default_factory=Counter
    )
    # Within-batch selection collisions, PER SEAT (model mode only; the crate
    # reports these from `multiply_batched_encoded_core` and nowhere else,
    # because a collision is a property of a batch and the sequential core
    # finalizes every selection before taking the next).
    #
    # Summed across searched worlds, numerator AND denominator, so a consumer
    # divides pooled totals instead of averaging per-world ratios -- worlds do
    # not all contribute the same number of selections (early stop, aborts,
    # collapsed worlds searched at multiplicity x budget), and a mean of ratios
    # would weight a 64-sim world like a 2048-sim one.
    #
    # The seat mapping is already applied crate-side: `..._self_...` is the
    # searching seat whichever side it sat on. That matters because the
    # mechanism under audit is SIDE-absolute -- the round's unreconciled
    # provisionals land on `s2_stats` regardless of who is searching -- so a p1
    # decision and a p2 decision put the asymmetry in opposite raw counters and
    # only the seat-mapped view pools correctly.
    collision_rounds: int = 0
    collision_pending_rounds: int = 0
    collision_selections: int = 0
    collision_joint_repeats: int = 0
    collision_self_repeats: int = 0
    collision_opponent_repeats: int = 0
    collision_traversals: int = 0
    collision_leaf_repeats: int = 0
    # THE ROLLOUT ARM'S WITNESS, ON THE PATH THAT ACTUALLY SHIPS.
    #
    # `_search_rollout_crate` -- the SEQUENTIAL, uniform-priors seam -- read the
    # crate's whole rollout ledger and put it in its decision metadata. The model
    # path, which is the one the arbiter runs (priors ON, `search_batched_multi_encoded`),
    # read NONE of it: the crate emitted all sixteen rollout keys and the Python
    # boundary dropped every one, so an arm decision banked as `leaf_eval: "model"`
    # with no rollout column at all and was indistinguishable from the raw arm's.
    # The consequence is not cosmetic. `rollout_fallback_fraction` is the field
    # that says how much of the "oracle" was actually the handcrafted HP-fraction
    # evaluator, and it was unavailable exactly where the arm runs -- so an arm
    # whose leaves were mostly fallback would have been banked as an oracle with
    # nothing in the artifact to contradict it.
    #
    # WORK counters, not per-decision claims: charged once per INVOCATION exactly
    # like `model_evals` and the phase walls above, so a conservatively replayed
    # world that priced its leaves twice reports both. That classification is why
    # none of these belongs in `LADDER_PER_DECISION_CLAIMS`, and why none is named
    # `*_decisions` (a name that guard refuses to leave unclassified).
    #
    # `rollout_leaf_modes` counts WORLDS per pricer name. It is a Counter rather
    # than a scalar because "which pricer priced the leaves" is the question the
    # witness exists to answer, and a run that somehow mixed pricers must be able
    # to say so instead of reporting the last one it saw.
    rollout_leaf_modes: Counter = field(default_factory=Counter)
    rollout_leaf_worlds: int = 0
    rollout_leaves_priced: int = 0
    rollouts_run: int = 0
    rollout_plies: int = 0
    rollout_terminal_hits: int = 0
    rollout_cap_hits: int = 0
    rollout_dead_ends: int = 0
    rollout_encode_skipped: int = 0
    early_stop_triggered_worlds: int = 0
    early_stop_accepted_decisions: int = 0
    early_stop_full_budget_replays: int = 0
    early_stop_sims_saved: int = 0
    # Dynamic budget ladder. `rungs_run` counts SEARCH PASSES, so it exceeds
    # `decisions` whenever the ladder escalates -- that is the cost, made visible
    # rather than hidden.
    ladder_rungs_run: int = 0
    ladder_escalations: int = 0
    #: Decisions that stopped because a WORLD was due to be dropped and the
    #: per-world leaders still DISAGREED. Named for the condition, not for a
    #: verdict: the previous name (`settled_early`) said the opposite of what the
    #: counter measures -- the ladder stops there precisely because the belief is
    #: NOT settled, so keeping the breadth is worth more than concentrating it.
    ladder_worlds_disagree_stops: int = 0
    ladder_decisions: int = 0
    #: Whether this run's cells were DYNAMIC. Emitted because `ladder_decisions > 0`
    #: is not the same question and using it as one broke a consumer: `_search_ladder`
    #: is the dispatch for EVERY model decision, so a FIXED cell also has
    #: `ladder_decisions == decisions` -- while carrying no row stamps, since round 3
    #: correctly made stamping conditional. The deploy analyzer's "is this fixed?"
    #: test was `ladder_decisions == 0`, so on this build it refused every fixed cell,
    #: including all five of the value-gap campaign it is named for. Found in review.
    ladder_dynamic: bool = False
    #: Decisions that stopped because depth WANTED to advance but the current depth
    #: was not saturated. The gate firing is the feature working, not a failure --
    #: but a cell where this dominates never deepened, and its range is decorative.
    ladder_unsaturated_stops: int = 0
    #: Rungs that ended in a fallback. The ladder stops there and keeps the last
    #: SUCCESSFUL rung's decision, so this is also the count of decisions whose
    #: escalation was abandoned.
    ladder_fallback_rungs: int = 0
    #: Addresses dropped because the rung that produced them was superseded. An
    #: override address is a forkable replay handle, so one from a discarded rung
    #: makes the shard claim an override the returned decision did not make.
    #: Non-zero is EXPECTED on a dynamic cell; it is emitted so the drop is never
    #: silent, since `override_disagreements` is also capped and a reader must be
    #: able to tell the two losses apart.
    override_addresses_superseded: int = 0
    #: Ladder decisions where NO rung produced a searched answer, i.e. rung 0 fell
    #: back. These are in `ladder_decisions` but contribute nothing to the override
    #: ledger, which is why the ladder identity needs them as a third term.
    ladder_unsearched_decisions: int = 0
    #: Depth BUMPS taken (a turn saturated, so the next turn tries one ply deeper).
    ladder_depth_rungs: int = 0
    #: Worlds actually dropped (per-world leaders agreed), which is what raises
    #: sims-per-world and clears the depth latch.
    ladder_world_drops: int = 0
    #: SHADOW searches run: a discarded second search at depth+1 whose only product is
    #: the answer to "would this allocation fill one more ply?". Bounded to one per world
    #: count per battle, so this is the honest overhead figure -- each one is an extra
    #: full budget on that turn, and nothing else in the run costs extra.
    ladder_shadow_probes: int = 0
    #: Shadow probes that FELL BACK, i.e. answered nothing. No ceiling is latched on
    #: these, because a latch must record a measurement rather than a failure.
    ladder_shadow_probe_failures: int = 0
    #: Ceilings LATCHED: the shadow said depth+1 would not fill, so this world count
    #: stops probing until worlds drops. This is the count of "the gate discriminated".
    ladder_depth_latches: int = 0
    fold_advanced_lines: int = 0
    fold_cross_checks: int = 0
    fold_cross_check_failures: int = 0
    # Tier-2 overlay telemetry (zero without an annotation source).
    fold_annotations_applied: int = 0
    fold_annotation_boundaries: int = 0
    # Conclusions the fold had already applied and has since PRUNED (they left the
    # identifiable window), re-seated so the cumulative source can keep offering
    # them. Counted, not silent: this is the path that used to break the fold, and
    # a class that stops refusing must not stop being visible.
    fold_annotations_resettled: int = 0
    fold_annotation_resettle_boundaries: int = 0
    # Depth-reached instrumentation (hp_fraction_crate mode). The crate counts
    # the deepest decision node any traversal actually opened; the depth CAP is
    # only a real knob where these numbers sit at it. Recorded per SEARCHED
    # WORLD, so depth_reached_samples counts worlds, not decisions.
    depth_reached_samples: int = 0
    depth_reached_sum: int = 0
    depth_reached_max: int = 0
    depth_reached_histogram: Counter = field(default_factory=Counter)
    #: depth -> traversals that OPENED a decision node there, summed over searched
    #: worlds. The occupancy PROFILE, as distinct from `depth_reached_histogram`, which
    #: is a histogram of per-world MAXIMA and therefore cannot tell a tree filled to
    #: depth 3 from one that sent a single traversal to depth 7. Every saturation
    #: decision in this module was made on the latter; this is the instrument that can
    #: answer it properly, and it makes the saturating depth a READ off one search.
    depth_occupancy: Counter = field(default_factory=Counter)
    # Override telemetry (config.override_telemetry; zero when it is off, and
    # zero on every non-model leaf_eval, which is why the config refuses that
    # combination instead of reporting it as "search never overrides").
    #
    # THE DENOMINATOR IS EXPORTED, not left to be derived. The question these
    # answer is "how often does search play something other than the model's own
    # argmax", and its denominator is NOT `searched_decisions`: a decision whose
    # model argmax could not be determined must not be counted as agreement.
    #   override_measured_decisions + search_override_unmeasured == searched_decisions
    # holds whenever the flag is on, and a consumer that subtracts instead of
    # reading `override_measured_decisions` gets the same number -- the identity
    # is pinned by test rather than assumed.
    #
    # ON A LADDER CELL the identity is
    #   override_measured_decisions + search_override_unmeasured
    #     + ladder_unsearched_decisions == ladder_decisions
    # -- THREE terms, not two. Both counters are charged inside `_search_model`,
    # which a ladder calls once per rung, so an escalating decision would otherwise
    # vote several times and the rate would come out weighted by how far each
    # decision climbed -- and incomparable to a fixed cell's, which is the
    # comparison the override study is entirely about. `_search_ladder` therefore
    # REWINDS the ledger to the winning rung's contribution, so each decision
    # contributes exactly one vote.
    #
    # The third term is the correction review forced: `ladder_decisions` counts a
    # decision that fell back at rung 0, and the override ledger cannot, so the
    # two-term form is simply false and a consumer deriving
    # `unmeasured := ladder_decisions - measured` overcounts by exactly the rung-0
    # fallbacks. Both forms are pinned by test.
    # THE RULE FOR ALL FOUR OVERRIDE SURFACES, stated once because review found the
    # first two rewound and the other two not, with nothing saying which:
    #
    #   * a COUNT or an ADDRESS is a claim about the decision the engine RETURNED,
    #     so it is rewound to the winning rung -- `override_measured_decisions`,
    #     `model_override_decisions`, `search_override_unmeasured` and
    #     `override_disagreements`. An address from a discarded rung is worse than a
    #     miscount: it is forkable, so a probe replays it and finds a decision the
    #     engine did not override.
    #   * a CAUSE TAXONOMY is a claim about what the run encountered, so it is not
    #     rewound -- `search_override_unmeasured_causes`. A cause a discarded rung
    #     hit is still a cause that happened, and it is nobody's denominator.
    #
    # Anything added here must say which of the two it is.
    override_measured_decisions: int = 0
    model_override_decisions: int = 0
    # The honesty half, and the one that matters most: searched decisions where
    # the model's argmax is UNKNOWN (priors off, a root the crate refused to
    # price, a display the request does not name, a stale image). Silently
    # booking these as "no override" is how an override rate reads low for a
    # reason that has nothing to do with search.
    search_override_unmeasured: int = 0
    # WHY it could not be measured. Same argument as `choices_unmapped_causes`:
    # one opaque count cannot be acted on, and the causes above have entirely
    # different owners. Closed token set -- see `_OVERRIDE_UNMEASURED_CAUSES`.
    search_override_unmeasured_causes: Counter = field(default_factory=Counter)
    # ADDRESSES for the disagreements, not just their count. The fork probe
    # (docs/mcts_value_gap_investigation_20260811.md section 4b) has to REPLAY
    # ~50 specific disagreement decisions and play both continuations, which
    # needs (battle_id, round, seat) plus the two action indices; a rate cannot
    # be forked. Same lesson as `fallback_samples`: aggregate counts with no
    # addresses left era 57 unable to reproduce any of the 7,498 events it
    # counted.
    #
    # FIRST-N, deliberately, and biased toward the shard's early battles: the
    # unbiased alternative is reservoir sampling, and the only rng in reach is
    # the decision rng whose draws seed the belief worlds -- consuming from it
    # would CHANGE THE SEARCH. A biased sample of forkable addresses beats an
    # unbiased perturbation of the thing being measured. Overflow is counted,
    # never silent.
    override_disagreements: list[dict[str, Any]] = field(default_factory=list)
    override_disagreement_addresses_dropped: int = 0
    # One-world root-selector shadow.  This is a separate denominator from the
    # raw-prior override instrument above: an unreadable/mismatched root arm is
    # not evidence that visit-max and Q-max agree.
    root_selector_shadow_measured_decisions: int = 0
    root_selector_shadow_disagreements: int = 0
    root_selector_shadow_unmeasured: int = 0
    root_selector_shadow_unmeasured_causes: Counter = field(default_factory=Counter)
    # H2's measurement, absorbed from arms the crate already emitted: how far
    # apart are the ROOT VALUES of the two arms search is choosing between? If
    # those gaps sit inside leaf-eval noise, search has nothing to act on and a
    # deeper tree only sharpens an estimate of "these are the same".
    #
    # ONE denominator for both gaps, because both are computed on exactly the
    # decisions that had two arms with visits -- a decision with a single arm has
    # no gap of either kind, and giving them separate sample counts would invite
    # dividing one by the other's.
    root_arm_gap_samples: int = 0
    root_q_gap_sum: float = 0.0
    root_q_gap_histogram: Counter = field(default_factory=Counter)
    # The visit-share gap over the same two arms. The crate already computes a
    # leader/runner-up visit pair (`early_stop_leader_visits`) unconditionally and
    # emits it -- and it is NOT what is absorbed here, deliberately: that pair is
    # computed for `early_stop_side_one`, a positional whose default is True, so
    # on a p2 decision made through the pre-cascade call it describes the
    # OPPONENT's arms. Deriving the gap from the acting seat's own entries has no
    # seat parameter to get wrong.
    root_visit_gap_sum: float = 0.0
    root_visit_gap_histogram: Counter = field(default_factory=Counter)
    # H4's predictor side, also pure absorption: the in-tree opponent's top arm
    # was in every report and never read. These are the DENOMINATORS for the
    # offline join against the #1188 opponent journal (which holds FoulPlay's
    # actually-submitted moves per round); the arms themselves ride in
    # `root_decision_rows`, since accuracy cannot be computed here -- the policy
    # never sees what FoulPlay played.
    opponent_top_arm_decisions: int = 0
    # Decisions whose opponent seat was priced from the model rather than left
    # uniform. Zero whenever `use_opponent_priors` is off, which is the flag-off
    # twin -- so H4's model-prior leg is measurable only in the flag-on arm, while
    # its tree-visit leg is measurable in both.
    opponent_prior_arm_decisions: int = 0
    # PER-DECISION rows, the only channel by which per-decision search state
    # reaches a shard: the bridge aggregates decision metadata into counts and
    # keeps no per-round copy of it. Capped, because a shard summary's size must
    # not be set by however many decisions a run happens to make; overflow is
    # counted, never silent.
    #
    # ON A LADDER CELL THERE IS ONE ROW PER RUNG, NOT PER DECISION. `_search_ladder`
    # stamps each with `ladder_rung` and `ladder_superseded`; a per-decision
    # statistic (the top-1/top-2 Q gap distribution, the H4 opponent-arm join) MUST
    # filter `not row["ladder_superseded"]` or it is rung-weighted -- the same
    # defect as the override rate, on a different surface. A cost analysis wants the
    # unfiltered list. Fixed cells carry neither field.
    root_decision_rows: list[dict[str, Any]] = field(default_factory=list)
    root_decision_rows_dropped: int = 0
    capture_telemetry: dict | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "decisions": self.decisions,
            "searched_decisions": self.searched_decisions,
            "fallback_decisions": self.fallback_decisions,
            "oracle_belief_decisions": self.oracle_belief_decisions,
            # GROSS, and correctly so under the per-turn design: with ONE PLAYED
            # search per decision a decision cannot fall back on a later rung after an
            # earlier one succeeded, so there is nothing to net out.
            # `ladder_recovered_fallbacks` existed only for the rung model and went
            # with it. A SHADOW probe that falls back does not touch this either -- it
            # is charged to `ladder_shadow_probe_failures`, because no played move
            # depended on it.
            "fallback_rate": self.fallback_decisions / self.decisions if self.decisions else 0.0,
            "override_addresses_superseded": self.override_addresses_superseded,
            "ladder_unsearched_decisions": self.ladder_unsearched_decisions,
            "removed_item_decisions": self.removed_item_decisions,
            "item_override_decisions": self.item_override_decisions,
            "worlds_attempted": self.worlds_attempted,
            "worlds_constructed": self.worlds_constructed,
            "worlds_searched": self.worlds_searched,
            "model_time_budget_decisions": self.model_time_budget_decisions,
            "model_time_budget_exhausted_decisions": (
                self.model_time_budget_exhausted_decisions
            ),
            "model_time_budget_skipped_worlds": self.model_time_budget_skipped_worlds,
            "model_time_budget_overshoot_seconds": self.model_time_budget_overshoot_seconds,
            # THE PER-WORLD ABORT RATE. `fallback_rate` is a LOWER BOUND on it.
            #
            # A decision falls back only when EVERY world fails (`_search_model`
            # returns `crate_search_failed` on `worlds_searched_here == 0`), so a
            # decision that searched 1 of 4 constructed worlds is not a fallback
            # and is invisible in every other metric -- while its belief
            # aggregate rests on a quarter of the sampled hypotheses. That is a
            # search-quality loss, not just a reporting gap.
            #
            # How much bigger the per-world rate is than `fallback_rate` depends
            # on how CORRELATED aborts are across the worlds of one decision, and
            # the honest answer is that we do not know yet -- measuring it is why
            # this counter exists. The bound:
            #
            #   * Linear (`fallback ~= abort`) when the refusal trigger is shared
            #     PUBLIC state. Attract and confusion are public volatiles, and
            #     our own sleeping mon's Sleep Talk moveset is fully known, so
            #     every world of that decision refuses together. Worlds also
            #     share blocked_slots/encored_moves/removed_item_species and the
            #     same self-side legal moves.
            #   * `fallback ~= abort^W` only if aborts were iid across worlds --
            #     which needs the trigger to be a belief-sampled OPPONENT
            #     property, since that is the only thing that differs per world.
            #
            # Even in the belief-sampled arm the exponent is AT MOST W and
            # collapses toward 1 as the posterior concentrates: worlds are
            # exchangeable draws from ONE decision-level posterior, gen3 randbat
            # pools are small, and a species whose pool reliably contains two
            # identical-tail moves refuses in every world. Duplicate draws (cf.
            # `scott/collapse-identical-worlds`) cut the effective W further.
            #
            # Do NOT reason from the per-world seed: `tree.rs` uses rng only in
            # `sample_branch_index`, for traversal. `expand_edge` prices EVERY
            # enumerated branch of a joint action, and `select()` is pure PUCT
            # with no rng -- so a refusal fires when the search expands an unsafe
            # joint action, not when it draws an unlucky outcome. Distinct seeds
            # do not buy independence.
            #
            # Caveat on the numerator: `world_search_attempts` is charged before
            # `_search_model`'s own pre-flight, so a `root_inputs_failed` or
            # `early_stop_replay_failed` fallback charges W phantom aborts here.
            # Both are visible in `fallback_reasons`; check there before reading
            # a near-1.0 abort rate as a renderer-refusal problem.
            #
            # RUNGS PER DECISION is the ladder's cost multiplier, and the number to
            # read before any other ladder rate: `searched_decisions` counts RUNGS,
            # not decisions, so every rate built on it is per-rung on a ladder cell.
            # Reading one of those as per-decision once turned a measured 2x cost
            # REGRESSION into a reported 23% saving.
            "ladder_rungs_per_decision": (
                self.ladder_rungs_run / self.ladder_decisions
                if self.ladder_decisions
                else None
            ),
            "world_search_attempts": self.world_search_attempts,
            # Against SEARCH ATTEMPTS, not constructions: on a ladder cell the same
            # constructed world is searched once per rung, so the construction
            # denominator undercounts and drove this negative. Found in review.
            "world_search_abort_rate": (
                1.0 - (self.worlds_searched / self.world_search_attempts)
                if self.world_search_attempts
                else None
            ),
            # NOT a per-world loss rate -- named for what it is. The denominator
            # counts construction ATTEMPTS including retries (`worlds` x
            # `sample_retry_factor`, 16 by default), so a decision that retried
            # its way to a full world set and one that gave up half of them can
            # read the same. Use `worlds_constructed` against `decisions x
            # config.worlds` if you want the per-world version.
            "belief_sample_rejection_rate": (
                1.0 - (self.worlds_constructed / self.worlds_attempted)
                if self.worlds_attempted
                else None
            ),
            "worlds_collapsed": self.worlds_collapsed,
            "unique_worlds_searched": self.unique_worlds_searched,
            "total_iterations": self.total_iterations,
            "search_wall_seconds": self.search_wall_seconds,
            "decision_wall_seconds": self.decision_wall_seconds,
            "world_failure_reasons": dict(self.world_failure_reasons),
            "fallback_reasons": dict(self.fallback_reasons),
            "fallback_samples": {k: list(v) for k, v in self.fallback_samples.items()},
            "fallback_sample_addresses_dropped": (
                self.fallback_sample_addresses_dropped
            ),
            "unmapped_choices": dict(self.unmapped_choices),
            "choices_unmapped_causes": dict(self.choices_unmapped_causes),
            "model_evals": self.model_evals,
            **({"policy_opponent": {
                "native_invocations": self.policy_opponent_invocations,
                "evaluations": self.policy_opponent_evals,
                "provider_calls": self.policy_opponent_provider_calls,
                "samples": self.policy_opponent_samples,
                "seconds": self.policy_opponent_wall_seconds,
            }} if self.policy_opponent_invocations else {}),
            "encode_wall_seconds": self.encode_wall_seconds,
            "model_wall_seconds": self.model_wall_seconds,
            "tree_wall_seconds": self.tree_wall_seconds,
            "fold_clone_wall_seconds": self.fold_clone_wall_seconds,
            "render_wall_seconds": self.render_wall_seconds,
            "fold_advance_wall_seconds": self.fold_advance_wall_seconds,
            "tensor_wall_seconds": self.tensor_wall_seconds,
            "action_map_wall_seconds": self.action_map_wall_seconds,
            "row_input_wall_seconds": self.row_input_wall_seconds,
            "products_wall_seconds": self.products_wall_seconds,
            "row_write_wall_seconds": self.row_write_wall_seconds,
            "lossy_renders": self.lossy_renders,
            "lossy_subcase_renders": dict(self.lossy_subcase_renders),
            "attribution_unsafe_renders": self.attribution_unsafe_renders,
            "prior_fallbacks": self.prior_fallbacks,
            "root_prior_fallbacks": self.root_prior_fallbacks,
            "branch_prior_fallbacks": self.branch_prior_fallbacks,
            "branch_prior_fallback_reasons": dict(self.branch_prior_fallback_reasons),
            "collision_rounds": self.collision_rounds,
            "collision_pending_rounds": self.collision_pending_rounds,
            "collision_selections": self.collision_selections,
            "collision_joint_repeats": self.collision_joint_repeats,
            "collision_self_repeats": self.collision_self_repeats,
            "collision_opponent_repeats": self.collision_opponent_repeats,
            "collision_traversals": self.collision_traversals,
            "collision_leaf_repeats": self.collision_leaf_repeats,
            "early_stop_triggered_worlds": self.early_stop_triggered_worlds,
            "early_stop_accepted_decisions": self.early_stop_accepted_decisions,
            "early_stop_full_budget_replays": self.early_stop_full_budget_replays,
            "early_stop_sims_saved": self.early_stop_sims_saved,
            "ladder_rungs_run": self.ladder_rungs_run,
            "ladder_escalations": self.ladder_escalations,
            "ladder_worlds_disagree_stops": self.ladder_worlds_disagree_stops,
            "ladder_decisions": self.ladder_decisions,
            # The predicate a consumer must branch on. NOT `ladder_decisions > 0`.
            "ladder_dynamic": self.ladder_dynamic,
            "ladder_unsaturated_stops": self.ladder_unsaturated_stops,
            "ladder_fallback_rungs": self.ladder_fallback_rungs,
            "ladder_depth_rungs": self.ladder_depth_rungs,
            "ladder_world_drops": self.ladder_world_drops,
            "ladder_shadow_probes": self.ladder_shadow_probes,
            "ladder_shadow_probe_failures": self.ladder_shadow_probe_failures,
            "ladder_depth_latches": self.ladder_depth_latches,
            "fold_advanced_lines": self.fold_advanced_lines,
            "fold_cross_checks": self.fold_cross_checks,
            "fold_cross_check_failures": self.fold_cross_check_failures,
            "fold_annotations_applied": self.fold_annotations_applied,
            "fold_annotation_boundaries": self.fold_annotation_boundaries,
            "fold_annotations_resettled": self.fold_annotations_resettled,
            "fold_annotation_resettle_boundaries": self.fold_annotation_resettle_boundaries,
            "depth_reached_samples": self.depth_reached_samples,
            "depth_reached_max": self.depth_reached_max,
            "depth_occupancy": {
                str(depth): count for depth, count in sorted(self.depth_occupancy.items())
            },
            "depth_reached_histogram": {
                str(depth): count
                for depth, count in sorted(self.depth_reached_histogram.items())
            },
            "override_measured_decisions": self.override_measured_decisions,
            "model_override_decisions": self.model_override_decisions,
            "search_override_unmeasured": self.search_override_unmeasured,
            "search_override_unmeasured_causes": dict(
                self.search_override_unmeasured_causes
            ),
            "override_disagreements": [dict(row) for row in self.override_disagreements],
            "override_disagreement_addresses_dropped": (
                self.override_disagreement_addresses_dropped
            ),
            "root_selector_shadow_measured_decisions": (
                self.root_selector_shadow_measured_decisions
            ),
            "root_selector_shadow_disagreements": (
                self.root_selector_shadow_disagreements
            ),
            "root_selector_shadow_unmeasured": self.root_selector_shadow_unmeasured,
            "root_selector_shadow_unmeasured_causes": dict(
                self.root_selector_shadow_unmeasured_causes
            ),
            "root_arm_gap_samples": self.root_arm_gap_samples,
            "root_q_gap_sum": self.root_q_gap_sum,
            "root_q_gap_histogram": dict(sorted(self.root_q_gap_histogram.items())),
            "root_visit_gap_sum": self.root_visit_gap_sum,
            "root_visit_gap_histogram": dict(
                sorted(self.root_visit_gap_histogram.items())
            ),
            "opponent_top_arm_decisions": self.opponent_top_arm_decisions,
            "opponent_prior_arm_decisions": self.opponent_prior_arm_decisions,
            "root_decision_rows": [dict(row) for row in self.root_decision_rows],
            "root_decision_rows_dropped": self.root_decision_rows_dropped,
        }
        if self.depth_reached_samples:
            payload["depth_reached_mean"] = (
                self.depth_reached_sum / self.depth_reached_samples
            )
        if self.model_world_parallel_dispatches:
            # The disabled default must retain the historical payload shape: a
            # missing field means no opt-in dispatch occurred, while a zero would
            # re-schema every existing fixed-work report.
            payload["model_world_parallel_dispatches"] = (
                self.model_world_parallel_dispatches
            )
            payload["model_world_parallel_invocations"] = (
                self.model_world_parallel_invocations
            )
        if self.opponent_request_order_statuses:
            # The field is opt-in with opponent priors.  Do not re-schema the
            # normal model telemetry merely because this diagnostic exists.
            payload["opponent_request_order_statuses"] = dict(
                self.opponent_request_order_statuses
            )
        if self.opponent_request_order_root_fallback_statuses:
            payload["opponent_request_order_root_fallback_statuses"] = dict(
                self.opponent_request_order_root_fallback_statuses
            )
        if self.opponent_request_order_root_omission_statuses:
            payload["opponent_request_order_root_omission_statuses"] = dict(
                self.opponent_request_order_root_omission_statuses
            )
        if self.rollout_leaf_modes:
            # ADDITIVE AND CONDITIONAL, exactly like the crate's own seam columns:
            # a run that never engaged the rollout pricer emits this shard payload
            # byte-identically to the one it emitted before the seam existed. The
            # predicate is `rollout_leaf_modes` and not `rollouts_run` on purpose --
            # a run whose every rollout somehow failed to launch still ENGAGED the
            # arm, and that is the case a reader most needs to see.
            # THE SCHEMA STAMP, first, because it is what makes every key below
            # readable. Two sibling branches invented DIVERGENT schemas for this one
            # surface (#1272 wrote the already-banked shards with
            # `rollout_leaf_world_records`, `+= 1`, unconditional, `None` fractions;
            # this branch writes `rollout_leaf_worlds`, `+= weight`, conditional),
            # and whichever landed second would have silently re-schemaed the
            # arbiter's own banked artifacts. An unstamped shard is unresolvable
            # after the fact -- the reader cannot tell "written before the rename"
            # from "written by a writer that dropped the field" -- so the version
            # travels WITH the data and `require_rollout_leaf_shard_schema` refuses
            # anything it cannot place.
            payload["rollout_leaf_schema"] = ROLLOUT_LEAF_SHARD_SCHEMA
            payload["rollout_leaf_modes"] = dict(sorted(self.rollout_leaf_modes.items()))
            payload["rollout_leaf_worlds"] = self.rollout_leaf_worlds
            payload["rollout_leaves_priced"] = self.rollout_leaves_priced
            payload["rollouts_run"] = self.rollouts_run
            payload["rollout_plies"] = self.rollout_plies
            payload["rollout_terminal_hits"] = self.rollout_terminal_hits
            payload["rollout_cap_hits"] = self.rollout_cap_hits
            payload["rollout_dead_ends"] = self.rollout_dead_ends
            payload["rollout_encode_skipped"] = self.rollout_encode_skipped
            if self.rollouts_run:
                # THE HONESTY COLUMNS, on the arm's own path. `terminal` and
                # `fallback` partition every rollout the run launched, so a reader
                # can say what share of the "oracle" was the handcrafted evaluator
                # instead of taking the word "oracle" on trust.
                payload["rollout_terminal_fraction"] = (
                    self.rollout_terminal_hits / self.rollouts_run
                )
                payload["rollout_fallback_fraction"] = (
                    self.rollout_cap_hits + self.rollout_dead_ends
                ) / self.rollouts_run
                payload["rollout_mean_plies"] = self.rollout_plies / self.rollouts_run
        if self.collision_selections:
            # Per-selection repeat rates. The self/opponent pair is the whole
            # point: the deferred-leaf theory says the placeholder is
            # side-asymmetric, so it predicts these two SEPARATE, and only their
            # difference is evidence -- the joint rate pools them and cannot see
            # it. Read them against `collision_pending_rounds /
            # collision_rounds`, which says what share of rounds had a
            # placeholder in them at all.
            payload["collision_joint_rate"] = (
                self.collision_joint_repeats / self.collision_selections
            )
            payload["collision_self_rate"] = (
                self.collision_self_repeats / self.collision_selections
            )
            payload["collision_opponent_rate"] = (
                self.collision_opponent_repeats / self.collision_selections
            )
        if self.collision_traversals:
            payload["collision_leaf_rate"] = (
                self.collision_leaf_repeats / self.collision_traversals
            )
        if self.root_arm_gap_samples:
            payload["root_q_gap_mean"] = (
                self.root_q_gap_sum / self.root_arm_gap_samples
            )
            payload["root_visit_gap_mean"] = (
                self.root_visit_gap_sum / self.root_arm_gap_samples
            )
        if self.override_measured_decisions:
            # Only on its OWN denominator, and only when that denominator exists.
            # `model_override_decisions / searched_decisions` is the wrong number
            # -- it dilutes by however many decisions were unmeasurable -- and a
            # 0.0 emitted with the flag off is a claim ("search never overrides")
            # rather than an absence.
            payload["model_override_rate"] = (
                self.model_override_decisions / self.override_measured_decisions
            )
        if self.root_selector_shadow_measured_decisions:
            payload["root_selector_shadow_disagreement_rate"] = (
                self.root_selector_shadow_disagreements
                / self.root_selector_shadow_measured_decisions
            )
        if self.searched_decisions:
            # PER RUNG on a ladder cell: `searched_decisions` is charged once per
            # `_search_model` call and the ladder calls it once per rung. The
            # per-DECISION pair below is the one to compare across cells.
            payload["iterations_per_searched_decision"] = (
                self.total_iterations / self.searched_decisions
            )
            payload["search_wall_per_searched_decision"] = (
                self.search_wall_seconds / self.searched_decisions
            )
        # COVERAGE, not "at least one rung searched". `ladder_decisions` is charged
        # BEFORE the first rung runs, so a cell whose decisions nearly all fell back
        # at rung 0 still had a non-zero denominator and emitted a wall -- the
        # FALLBACK wall -- which the power report's cap read as a PASS. Gating on
        # `searched_decisions > 0` fixed the 100% case and left the 99.99% one:
        # review measured one searched rung against 10,000 decisions reporting 0.3 ms
        # and passing a 20 s cap. The requirement is that MOST decisions the engine
        # was asked to make actually reached a search.
        _searchable = self.ladder_decisions - self.ladder_unsearched_decisions
        if (
            self.ladder_decisions
            and self.searched_decisions
            and _searchable >= 0.9 * self.ladder_decisions
        ):
            #
            # The COST DENOMINATOR for any cross-cell comparison. A ladder decision
            # may run several rungs, so these are the only ladder rates that mean
            # "per decision the engine was asked to make".
            payload["iterations_per_ladder_decision"] = (
                self.total_iterations / self.ladder_decisions
            )
            payload["search_wall_per_ladder_decision"] = (
                self.search_wall_seconds / self.ladder_decisions
            )
        if self.decisions:
            payload["wall_per_decision"] = self.decision_wall_seconds / self.decisions
        if self.capture_telemetry is not None:
            payload["failure_capture"] = dict(self.capture_telemetry)
        return payload


def free_decision_features(context, sims_per_world, prior_share) -> dict[str, Any]:
    """The features a production depth rule may key on: FREE at decision time.

    "Free" is the whole discipline. Every value here is knowable BEFORE the search runs
    -- from the request's legal-action mask, from the root prior forward pass we already
    do, or from the replay's turn counter -- so a rule fitted on them can actually be
    evaluated in production. Anything that requires searching first (occupancy, the
    top-1 visit share, the Q gap, whether search overrode the model) is a LABEL and is
    recorded elsewhere on the row; mixing the two produces a rule that cannot be run.

    Returned flat and prefixed `f_` so a consumer can select the input columns without
    knowing the schema.
    """
    # The candidates live on `observation.metadata["action_candidates"]`, NOT on an
    # `observation.candidates` attribute -- `PokeZeroObservationV0` has no such field, so
    # reading it returned None and made every decision look FORCED with zero legal
    # actions. That shipped: the first collection shard carried f_legal_actions == 0 on
    # all 29 rows while `top_arms` listed real moves. The unit test did not catch it
    # because its fixture fabricated the attribute the code expected instead of the shape
    # `showdown.py` publishes.
    #
    # `action_candidates` always has 9 entries -- 4 move slots then 5 switch slots --
    # including illegal ones, so BOTH the `legal` flag and the mask bit are required.
    # Admission mirrors `_choice_vocabulary`, deliberately: a feature that counted a
    # different action set than the search chooses from would key the table on a
    # branching factor the search never faced.
    obs = getattr(context, "observation", None)
    mask = getattr(obs, "legal_action_mask", None)
    candidates = (getattr(obs, "metadata", None) or {}).get("action_candidates")
    readable = (isinstance(candidates, Sequence)
                and not isinstance(candidates, (str, bytes))
                and bool(candidates))
    moves = switches = 0
    if readable:
        for candidate in candidates:
            if not isinstance(candidate, Mapping) or not candidate.get("legal"):
                continue
            index = candidate.get("action_index")
            if mask is not None:
                if not isinstance(index, int) or not (0 <= index < len(mask)):
                    continue
                if not mask[index]:
                    continue
            kind = candidate.get("kind")
            if kind == "move":
                moves += 1
            elif kind == "switch":
                switches += 1
    replay = getattr(
        getattr(context, "public_materialization_state", None), "replay", None
    )
    ordered = sorted((float(v) for v in (prior_share or {}).values()), reverse=True)
    total = sum(ordered)
    entropy = None
    if total > 0:
        entropy = -sum(
            (v / total) * math.log(v / total) for v in ordered if v > 0
        )
    return {
        # Branching, split because a switch changes the active mon and a move does not,
        # so they do not cost the same in tree width.
        # None, never 0, when the candidate list could not be read. A count of 0 is a
        # CLAIM -- and via `f_forced` below it is the strongest one available, "there was
        # nothing to decide" -- so manufacturing it from a failed read is how the
        # metadata-path defect stayed invisible for a whole collection run. An absence
        # propagates as an absence, and the offline fitter reports it as missing data.
        "f_legal_moves": moves if readable else None,
        "f_legal_switches": switches if readable else None,
        "f_legal_actions": (moves + switches) if readable else None,
        # FORCED: nothing to decide, so no depth is worth buying. Measured at 1.6% of
        # decisions overall and 3.2% past turn 30 -- a late-game phenomenon.
        "f_forced": ((moves + switches) <= 1) if readable else None,
        # The model's own confidence, from the forward pass already done. This is the
        # cheapest predictor of "was this decision ever going to be close".
        "f_root_prior_top1": ordered[0] / total if total > 0 else None,
        "f_root_prior_entropy": entropy,
        "f_turn": int(getattr(replay, "turn_number", 0) or 0),
        # The allocation itself: the table is indexed on this.
        "f_sims_per_world": sims_per_world,
    }


def native_search_args(
    config,
    record: Mapping[str, Any],
    *,
    tables_json,
    root_inputs,
    rust_fold,
    early_stop_min_sims: int,
    sims: int | None = None,
    depth: int | None = None,
    time_budget_ms: int | None = None,
) -> list:
    """The positional argument list for `search_batched_multi_encoded`.

    A module-level function, not an inline block, for ONE reason: the call
    contract is gated by tests/test_opponent_priors_flag.py, and until this was
    extracted those tests rebuilt this list themselves and asserted against
    their own copy. Measured in review: deleting `config.model_priors` from the
    real assembly here -- which disables model priors AND shifts
    `use_opponent_priors` two slots left into `early_stop_min_sims`, silently
    truncating the search budget, exactly the catastrophe those tests claim to
    guard -- left them at "6 passed, 1 skipped". They now call this.

    The ordering rules are load-bearing:

    * the first twelve positionals are the pre-flag contract, made byte for
      byte whenever the flag is off, so a stale image cannot be broken merely
      by updating Python;
    * `use_opponent_priors` FOLLOWS the early-stop pair in the native
      signature, so turning it on must also materialize that pair -- otherwise
      `True` lands in `early_stop_min_sims`.
    * `fpu_reduction` follows `use_opponent_priors` for the same reason one slot
      further out: setting it must materialize BOTH the early-stop pair and the
      opponent flag, or the float lands in `use_opponent_priors` and turns the
      opponent head on by accident while the FPU stays off. The cascade below is
      written as three widening conditions, not three independent ones, so that
      cannot happen.
    * `override_telemetry` follows `fpu_reduction`, one slot further out again.
      Asking for the arm names must materialize all three earlier slots, or a
      `True` lands in `fpu_reduction` -- which the crate's validator ACCEPTS
      (`1.0` is in range) and which would change selection, turning a pure
      telemetry flag into a search change. The widest condition, therefore, and
      first.

    `depth` overrides `config.search_depth` for ONE call: the dynamic budget
    ladder searches a decision at `depth_min` first and escalates toward the cap,
    so one decision issues several calls differing only in this positional.
    `None` means "use the configured cap", which keeps the list byte-identical
    for every fixed-budget caller.

    `sims` overrides `config.search_sims` for ONE call: #1009 concentrates
    duplicate belief worlds into a single deeper search, so a collapsed record
    is searched at multiplicity x the per-world budget. `None` means "use the
    configured budget", which is every uncollapsed caller.
    """
    search_args = [
        record["state_str"],
        config.search_sims if sims is None else sims,
        config.search_batch,
        tables_json,
        root_inputs,
        record["ctx_json"],
        rust_fold,
        config.search_depth if depth is None else depth,
        config.c_puct,
        record["seed"],
        config.deep_ko_split,
        config.model_priors,
    ]
    fpu_reduction = getattr(config, "fpu_reduction", None)
    override_telemetry = bool(getattr(config, "override_telemetry", False))
    # The rollout seam is the OUTERMOST slot, so it joins every widening
    # condition below -- not just its own. Omitting it from even one of them puts
    # `"rollout"` into that slot instead: into `early_stop_min_sims` (truncating
    # the search budget), into `use_opponent_priors` (a non-empty string is
    # truthy, turning the opponent head on by accident), or into `fpu_reduction`.
    # This is the same cascade `use_opponent_priors` and `fpu_reduction` are
    # written as, and the reason it is a widening chain rather than four
    # independent `if`s.
    rollout_leaf_eval = bool(getattr(config, "rollout_leaf_eval", False))
    rollout_leaf_shadow = bool(getattr(config, "rollout_leaf_shadow", False))
    rollout_seam_enabled = rollout_leaf_eval or rollout_leaf_shadow
    if time_budget_ms is not None and time_budget_ms <= 0:
        raise ValueError("time_budget_ms must be positive when passed to native search.")
    if (
        early_stop_min_sims
        or config.use_opponent_priors
        or fpu_reduction is not None
        or override_telemetry
        or rollout_seam_enabled
        or time_budget_ms is not None
    ):
        search_args.extend([early_stop_min_sims, record["side_key"] == "side_one"])
    if (
        config.use_opponent_priors
        or fpu_reduction is not None
        or override_telemetry
        or rollout_seam_enabled
        or time_budget_ms is not None
    ):
        search_args.append(bool(config.use_opponent_priors))
    if (
        fpu_reduction is not None
        or override_telemetry
        or rollout_seam_enabled
        or time_budget_ms is not None
    ):
        # `None` is the crate's own default for this slot, so materializing it to
        # reach the slot behind it changes nothing -- unlike the two booleans
        # above, whose default is False and whose materialized value is the
        # config's.
        search_args.append(None if fpu_reduction is None else float(fpu_reduction))
    if override_telemetry or rollout_seam_enabled or time_budget_ms is not None:
        # `arm_priors` is pure telemetry, so materializing it to reach the slot
        # behind it must pass the config's OWN value, never an unconditional
        # True: writing True here would silently switch the arm-name column on
        # for every rollout cell and change the report a shard is compared
        # against.
        search_args.append(override_telemetry)
    # THE ROLLOUT SEAM, one slot further out again and under the same rule: it
    # is appended LAST, so with `rollout_leaf_eval` off every earlier slot keeps
    # the value it has without it and the pre-seam call is byte for byte what it
    # always was. Asking for the seam must materialize all four earlier
    # conditional slots, or `"rollout"` lands in `fpu_reduction` -- a string the
    # crate's validator rejects, so that one fails loudly rather than silently,
    # but the cascade is written as a widening condition anyway because the NEXT
    # knob appended here may not be so lucky.
    #
    # Search-ceiling program Phase 1 instrument 2. The campaign's surviving
    # search config is priors ON, which is this call; the sequential
    # `leaf_eval="rollout_crate"` path is uniform-priors and cannot answer the
    # question the arbiter is for.
    # The deadline is one positional beyond the rollout seam. Supplying it
    # therefore materializes every rollout slot with its own inert defaults;
    # otherwise an integer budget would land in ``rollout_leaf_mode``. This
    # changes no rollout behavior when the seam is off (the mode remains None),
    # but keeps the native positional ABI explicit and testable.
    if rollout_seam_enabled or time_budget_ms is not None:
        search_args.extend(
            [
                (
                    "rollout"
                    if rollout_leaf_eval
                    else "model_value_shadow_rollout"
                    if rollout_leaf_shadow
                    else None
                ),
                int(config.rollout_count),
                int(config.rollout_max_plies),
                str(config.rollout_policy),
                int(config.rollout_seed),
                int(config.rollout_threads),
                bool(getattr(config, "rollout_branch_on_damage", False)),
            ]
        )
    if time_budget_ms is not None:
        search_args.append(int(time_budget_ms))
    return search_args


def native_selection_kwargs(config: EngineMctsConfig) -> dict[str, str]:
    """Omit the new keyword entirely on the legacy/stale-wheel path."""
    mode = getattr(config, "selection", "puct")
    if mode not in ("puct", "regret"):
        raise ValueError("selection must be 'puct' or 'regret'.")
    return {"selection": "regret"} if mode == "regret" else {}


def native_training_kwargs(config: EngineMctsConfig) -> dict[str, bool]:
    """Keep the legacy native call unchanged unless exact targets are requested."""
    return {"training_root_stats": True} if getattr(config, "record_training_targets", False) else {}


def require_training_target_capability(module) -> None:
    version = getattr(module, "TRAINING_ROOT_STATS_VERSION", None)
    if type(version) is not int or version != 1:
        raise ValueError("search labels require a model native build with exact root statistics")


def validate_native_selection(config: EngineMctsConfig, report: Mapping[str, Any]) -> None:
    if config.selection == "puct":
        return
    draws, iterations = report.get("selection_draws"), report.get("iterations")
    if (report.get("selection") != "regret" or type(draws) is not int
            or type(iterations) is not int or iterations < 0 or draws < 2 * iterations):
        raise EngineSearchWitnessError("native regret selection witness missing or invalid")


MODEL_ROLLOUT_SHADOW_MODE = "model_value_shadow_rollout"
MODEL_ROLLOUT_SHADOW_SPLITS = ("fit", "heldout")
MODEL_ROLLOUT_SHADOW_MOMENT_FIELDS = (
    "leaves",
    "model_sum",
    "rollout_sum",
    "model_sq_sum",
    "rollout_sq_sum",
    "cross_sum",
    "absolute_error_sum",
    "squared_error_sum",
    "concordant_pairs",
    "discordant_pairs",
    "tied_pairs",
)


def aggregate_model_rollout_shadow(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate and aggregate the native shadow without retaining leaf state.

    The model still supplied every value to backup.  These are therefore
    observational moments over the exact reached leaves, not a second search
    and not a selectable correction.  Refuse an old/miswired wheel rather than
    emitting a decision that merely *claims* to contain the probe.
    """
    if not reports:
        raise EngineSearchWitnessError(
            "rollout_leaf_shadow=True completed no native invocation carrying a shadow report."
        )
    result: dict[str, Any] = {
        "value_frame": "side_one_absolute",
        "partition": "seed_ordinal_parity_v1",
        "native_invocations": len(reports),
    }
    for split in MODEL_ROLLOUT_SHADOW_SPLITS:
        result[split] = {field: 0 for field in MODEL_ROLLOUT_SHADOW_MOMENT_FIELDS}
    result["rollouts_run"] = 0
    result["rollout_terminal_hits"] = 0
    result["rollout_cap_hits"] = 0
    result["rollout_dead_ends"] = 0
    result["rollout_leaf_rows"] = 0
    result["terminal_leaf_rows"] = 0
    result["excluded_nonterminal_leaf_rows"] = 0
    for report in reports:
        if report.get("rollout_leaf_mode") != MODEL_ROLLOUT_SHADOW_MODE:
            raise EngineSearchWitnessError(
                "rollout_leaf_shadow=True did not preserve the production model value: "
                f"native mode was {report.get('rollout_leaf_mode')!r}."
            )
        shadow = report.get("model_rollout_shadow")
        if not isinstance(shadow, Mapping):
            raise EngineSearchWitnessError(
                "rollout_leaf_shadow=True native report omitted model_rollout_shadow."
            )
        if (
            shadow.get("value_frame") != "side_one_absolute"
            or shadow.get("partition") != "seed_ordinal_parity_v1"
        ):
            raise EngineSearchWitnessError(
                "model_rollout_shadow carried an unknown value frame or partition."
            )
        for leaf_field in ("terminal_leaf_rows", "excluded_nonterminal_leaf_rows"):
            value = shadow.get(leaf_field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise EngineSearchWitnessError(
                    f"model_rollout_shadow {leaf_field} is not a nonnegative integer: {value!r}."
                )
            result[leaf_field] += value
        for split in MODEL_ROLLOUT_SHADOW_SPLITS:
            moments = shadow.get(split)
            if not isinstance(moments, Mapping):
                raise EngineSearchWitnessError(
                    f"model_rollout_shadow omitted {split!r} moments."
                )
            for moment_name in MODEL_ROLLOUT_SHADOW_MOMENT_FIELDS:
                value = moments.get(moment_name)
                count = moment_name in {
                    "leaves",
                    "concordant_pairs",
                    "discordant_pairs",
                    "tied_pairs",
                }
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or (count and (not isinstance(value, int) or value < 0))
                ):
                    raise EngineSearchWitnessError(
                        f"model_rollout_shadow {split}.{moment_name} is not numeric: {value!r}."
                    )
                result[split][moment_name] += value
        for rollout_field in (
            "rollouts_run",
            "rollout_terminal_hits",
            "rollout_cap_hits",
            "rollout_dead_ends",
        ):
            value = report.get(rollout_field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise EngineSearchWitnessError(
                    f"model_rollout_shadow native report omitted nonnegative {rollout_field}."
                )
            result[rollout_field] += value
        leaf_rows = report.get("leaves_priced")
        if isinstance(leaf_rows, bool) or not isinstance(leaf_rows, int) or leaf_rows < 0:
            raise EngineSearchWitnessError(
                "model_rollout_shadow native report omitted nonnegative leaves_priced."
            )
        result["rollout_leaf_rows"] += leaf_rows
    total_rollouts = result["rollouts_run"]
    if (
        result["rollout_terminal_hits"]
        + result["rollout_cap_hits"]
        + result["rollout_dead_ends"]
        != total_rollouts
    ):
        raise EngineSearchWitnessError(
            "model_rollout_shadow rollout outcome partition does not equal rollouts_run."
        )
    terminal_label_rows = sum(result[split]["leaves"] for split in MODEL_ROLLOUT_SHADOW_SPLITS)
    if terminal_label_rows != result["terminal_leaf_rows"]:
        raise EngineSearchWitnessError(
            "model_rollout_shadow terminal label rows do not equal its split moments."
        )
    if (
        result["terminal_leaf_rows"] + result["excluded_nonterminal_leaf_rows"]
        != result["rollout_leaf_rows"]
    ):
        raise EngineSearchWitnessError(
            "model_rollout_shadow terminal/excluded row partition does not equal leaves_priced."
        )
    # An immediately terminal tree needs no learned-leaf price and therefore
    # launches no shadow rollouts.  That is a valid, important observation: it
    # says the exact terminal resolver settled the branch before the learned
    # value could influence backup.  Do not turn it into a fabricated zero
    # rollout *rate*, and do not crash the live game merely because this
    # observational probe has no population at this decision.  Conversely,
    # fail closed if a purported zero-trial report smuggles any row or moment
    # through: there is no denominator on which such a value could be honest.
    if total_rollouts == 0:
        if result["rollout_leaf_rows"] != 0:
            raise EngineSearchWitnessError(
                "model_rollout_shadow priced leaf rows without any rollout trials."
            )
        for split in MODEL_ROLLOUT_SHADOW_SPLITS:
            if any(result[split][field] != 0 for field in MODEL_ROLLOUT_SHADOW_MOMENT_FIELDS):
                raise EngineSearchWitnessError(
                    "model_rollout_shadow reported moments without any rollout trials."
                )
        result["rollout_trials_available"] = False
        result["terminal_label_available"] = False
        result["rollout_fallback_fraction"] = None
        result["excluded_nonterminal_leaf_fraction"] = None
        return result

    if result["rollout_leaf_rows"] == 0:
        raise EngineSearchWitnessError(
            "model_rollout_shadow ran rollout trials without any priced leaf rows."
        )

    # A zero-label *decision* remains valid observational evidence: the model
    # tree still ran unchanged, while every attempted uniform continuation hit
    # the safety cap or a dead end.  It must be durably visible rather than
    # aborting the production game or quietly receiving a fallback label. The
    # terminal study readout, not this per-decision transport seam, decides
    # whether the aggregate terminal coverage is sufficient to answer the
    # calibration question.
    result["rollout_trials_available"] = True
    result["terminal_label_available"] = terminal_label_rows > 0
    result["rollout_fallback_fraction"] = (
        result["rollout_cap_hits"] + result["rollout_dead_ends"]
    ) / total_rollouts
    result["excluded_nonterminal_leaf_fraction"] = (
        result["excluded_nonterminal_leaf_rows"] / result["rollout_leaf_rows"]
    )
    return result


#: The pricer name the Python layer is allowed to ask for. `EngineMctsConfig`
#: accepts only `rollout_leaf_eval=True`, which `native_search_args` renders as the
#: literal `"rollout"`; `model_value`, `rollout_encode_all` and `rollout_skip_all`
#: are GATE FIXTURES reachable only from the crate's own test surface. So a shipped
#: decision whose report names any other pricer is a decision that did not run the
#: arm, whatever its config said.
ROLLOUT_LEAF_SHIPPED_MODE = "rollout"

#: EVERY field a decision must carry to be allowed to claim the rollout arm.
#:
#: The list is a literal rather than "whatever the builder happened to put there",
#: for the same reason `LADDER_PER_DECISION_CLAIMS` is: a self-referential guard
#: that iterates the thing it checks cannot read False when a field is dropped.
#: Deleting the plumbing for any one of these must fail HERE.
ROLLOUT_LEAF_WITNESS_FIELDS = (
    # WHICH PRICER. The one field whose absence made the whole class invisible:
    # without it an arm decision and a raw-arm decision are the same row.
    "rollout_leaf_modes",
    # HOW MUCH was priced, so a cost figure is (rate) x (count) with both factors
    # in the artifact rather than reconstructed.
    "leaves_priced",
    "rollouts_run",
    # THE PARTITION. Every rollout ended in exactly one of these three, and the
    # last two are the handcrafted fallback.
    "rollout_terminal_hits",
    "rollout_cap_hits",
    "rollout_dead_ends",
    # HOW MANY LEAF FORWARDS THE SKIP REMOVED. Emitted since the seam existed and
    # for one revision verifiable nowhere: dropping it from the report's required
    # keys SURVIVED, hard-zeroing its shard column SURVIVED, and the per-decision
    # value died only under a crate-gated subtest -- i.e. it was unguarded wherever
    # the crate is absent, which is most environments. An emitted-but-unverifiable
    # field is one that cannot be WRONG, so it is either required here or removed;
    # this is the "required" half, and the range check below is the other.
    "rollout_encode_skipped",
    # THE HONESTY COLUMN. The share of the "oracle" that was the HP-fraction
    # evaluator. At the gate's own 40-ply fixture config this reads 0.96503, so a
    # decision banked without it is a decision banked on a claim the data
    # contradicts. NOT the arm's own figure: the arm's banked whole-game run at the
    # launched 200-ply cap measures 0.018139547833834504, a 98.2% oracle.
    "rollout_fallback_fraction",
)

#: EVERY key the crate's report must carry when the seam is engaged, mapped to the
#: SHARD-level counter it accumulates into (``None`` for the pricer NAME, which is
#: not a counter and is absorbed into `rollout_leaf_modes`).
#:
#: ONE SOURCE for the required-key refusal and for the accumulation loop, which
#: were two hand-written lists over the same field set. That is why dropping
#: `rollout_encode_skipped` from the refusal list survived: the list was not pinned
#: by anything, and the copy that fed the accumulation was a different literal, so
#: neither copy's shrinkage was visible from the other. Shrinking this mapping now
#: fails at the literal pin AND stops a value from ever reaching the shard.
ROLLOUT_LEAF_REPORT_FIELDS: "Mapping[str, Optional[str]]" = MappingProxyType(
    {
        "rollout_leaf_mode": None,
        "leaves_priced": "rollout_leaves_priced",
        "rollouts_run": "rollouts_run",
        "rollout_plies": "rollout_plies",
        "rollout_terminal_hits": "rollout_terminal_hits",
        "rollout_cap_hits": "rollout_cap_hits",
        "rollout_dead_ends": "rollout_dead_ends",
        "rollout_encode_skipped": "rollout_encode_skipped",
    }
)


def require_rollout_leaf_witness(
    metadata: Mapping[str, Any], *, rollout_leaf_eval: bool
) -> None:
    """Refuse a decision whose metadata does not match the arm that produced it.

    ABSENCE OF CODE IS NOT MUTATION-TESTABLE, which is why this exists as a
    positive requirement rather than as a test of the plumbing. A mutation battery
    finds broken code; it can never find code that was never written, so the seam
    that emitted no witness at all survived a mutation-heavy round untouched. The
    generalisation is to ask of every claim "is there code that would have to exist
    for this to be true, and does it exist on the path that runs?" -- and then to
    make the answer enforced at runtime, where a deletion cannot hide.

    Both directions refuse, and neither is hypothetical:

    * arm ON, witness missing/degenerate -> the shipped shape, which would have
      banked a mostly-fallback evaluator as an oracle with no fallback column;
    * arm OFF, witness present -> the false witness, i.e. a raw-arm row carrying an
      arm's provenance.

    The positive direction is not satisfied by the mere PRESENCE of keys. A stub
    that wrote zeros, or a fallback fraction inconsistent with the partition it is
    supposedly computed from, is a witness that witnesses nothing -- so the
    partition must account for every rollout and the fraction must be that
    partition's own quotient.
    """

    engine = metadata.get("engine_mcts")
    witness = engine.get("rollout_leaf") if isinstance(engine, Mapping) else None
    if not rollout_leaf_eval:
        if witness is not None:
            raise EngineSearchWitnessError(
                "a decision that did not run the rollout arm carries a rollout "
                f"witness ({sorted(witness) if isinstance(witness, Mapping) else witness!r}). "
                "This is the FALSE WITNESS shape: the raw arm is the denominator of "
                "every paired delta, and a raw row wearing the arm's provenance "
                "corrupts the comparison rather than one arm of it."
            )
        return
    if not isinstance(witness, Mapping):
        raise EngineSearchWitnessError(
            "a decision claiming the rollout arm carries NO rollout witness "
            f"(metadata['engine_mcts']['rollout_leaf'] is {witness!r}). The arm's "
            "leaf values came from the rollout pricer, so the decision must say so "
            "and must carry the fallback fraction; without it an arm decision is "
            "indistinguishable from the raw arm's and a handcrafted evaluator banks "
            "as an oracle. Fields required: "
            f"{', '.join(ROLLOUT_LEAF_WITNESS_FIELDS)}."
        )
    missing = [name for name in ROLLOUT_LEAF_WITNESS_FIELDS if name not in witness]
    if missing:
        raise EngineSearchWitnessError(
            f"the rollout witness is incomplete: missing {', '.join(missing)}. "
            "Every field in ROLLOUT_LEAF_WITNESS_FIELDS is required; a partial "
            "witness is the shape a reader trusts and cannot check."
        )
    modes = witness["rollout_leaf_modes"]
    if not modes:
        raise EngineSearchWitnessError(
            "the rollout witness names no pricer at all, so it cannot say the "
            "rollout pricer ran. `rollout_leaf_modes` is empty."
        )
    wrong = sorted(set(modes) - {ROLLOUT_LEAF_SHIPPED_MODE})
    if wrong:
        raise EngineSearchWitnessError(
            f"a decision claiming the rollout arm priced leaves with {wrong!r}. "
            f"Only {ROLLOUT_LEAF_SHIPPED_MODE!r} is reachable from EngineMctsConfig; "
            "the other modes are crate gate fixtures. A config that asked for the "
            "arm and a report that priced with production's leaf value is the arm "
            "silently not running -- the exact defect this witness exists to catch."
        )
    # THE SAME IDENTITY AS THE SHARD'S, on the per-decision surface. `rollout_modes`
    # and `rollout_ledger["worlds"]` are incremented `+= weight` from one datum on one
    # line pair, so their sum is an identity. Checked here because the modes mapping is
    # otherwise read only for its KEYS -- which is what let the weighted accumulation
    # go unfalsifiable on both surfaces at once.
    if "rollout_leaf_worlds" in witness:
        worlds = int(witness["rollout_leaf_worlds"])
        tallied = sum(int(count) for count in modes.values())
        if tallied != worlds:
            raise EngineSearchWitnessError(
                f"the witness's pricer tally does not sum to its world count: "
                f"sum(rollout_leaf_modes)={tallied} != rollout_leaf_worlds={worlds}. "
                "Both are accumulated `+= weight` from the same report in the same "
                "pass, so a disagreement means one of the two is unweighted and a "
                "collapsed draw is being counted once where it represents two worlds."
            )
    rollouts_run = int(witness["rollouts_run"])
    leaves_priced = int(witness["leaves_priced"])
    if rollouts_run <= 0 or leaves_priced <= 0:
        raise EngineSearchWitnessError(
            "the rollout witness is degenerate: "
            f"rollouts_run={rollouts_run} leaves_priced={leaves_priced}. A witness "
            "of zero work does not witness the arm; it witnesses that nothing was "
            "priced, which is a refusal, not a decision."
        )
    # THE SKIP COUNTER, RANGE-CHECKED against the population it is a subset of.
    # Every skip is a leaf whose forward was not needed, so the count cannot exceed
    # the leaves that were priced and cannot be negative. This is the weakest true
    # statement about the field -- `> 0` would be false at a depth where every leaf
    # hosts a child decision -- and it is the difference between a field that is
    # merely emitted and a field that can be wrong.
    encode_skipped = int(witness["rollout_encode_skipped"])
    if not 0 <= encode_skipped <= leaves_priced:
        raise EngineSearchWitnessError(
            f"the rollout witness reports rollout_encode_skipped={encode_skipped} "
            f"against leaves_priced={leaves_priced}. A skip is a leaf whose model "
            "forward was not needed, so the skips are a SUBSET of the priced "
            "leaves; a count outside [0, leaves_priced] is a counter wired to the "
            "wrong population, and the encode-skip accounting identity "
            "(forwards + skips == leaves + root forwards) is read off it."
        )
    terminal = int(witness["rollout_terminal_hits"])
    cap = int(witness["rollout_cap_hits"])
    dead = int(witness["rollout_dead_ends"])
    if terminal + cap + dead != rollouts_run:
        raise EngineSearchWitnessError(
            "the rollout witness does not account for every rollout: "
            f"terminal={terminal} + cap={cap} + dead_ends={dead} "
            f"!= rollouts_run={rollouts_run}. The three outcomes PARTITION the "
            "rollouts, so an unbalanced ledger means the fallback share is being "
            "read off a denominator that is not the population."
        )
    fallback = float(witness["rollout_fallback_fraction"])
    expected = (cap + dead) / rollouts_run
    if abs(fallback - expected) > 1e-9:
        raise EngineSearchWitnessError(
            f"the reported rollout_fallback_fraction {fallback!r} is not the "
            f"quotient of its own partition ({cap} + {dead}) / {rollouts_run} = "
            f"{expected!r}. A fallback column that does not follow from the counts "
            "beside it is worse than no column: it is checkable and wrong."
        )


class EngineShardSchemaError(RuntimeError):
    """A banked shard's rollout-leaf block is not the schema the reader expects.

    A SEPARATE class from `EngineSearchWitnessError` because the failure is on the
    other side of the disk: the witness error refuses to WRITE a row that describes
    itself wrongly, this one refuses to READ a row whose schema the reader cannot
    place. Both are refusals rather than warnings, for the same reason -- a silent
    re-schema of banked data is worse than a crash, because the crash is the only
    version of the event a reader ever finds out about.
    """


#: The CURRENT rollout-leaf shard schema version, stamped into every shard that
#: engages the arm (`EngineMctsStats.to_dict`).
#:
#: v1 (UNSTAMPED) is the schema of the already-banked arbiter shards, written by the
#: sibling bridge branch: `rollout_leaf_world_records` accumulated `+= 1` per crate
#: report, every key emitted unconditionally, fractions rendered `None` when the
#: seam never ran, and `rollout_fallback_fraction` computed from `rollout_cap_hits`
#: alone.
#:
#: v2 (THIS ONE) is canonical: `rollout_leaf_worlds` accumulated `+= weight` so a
#: conservatively replayed collapsed draw counts the worlds it represents, the whole
#: block emitted CONDITIONALLY so a flag-off shard is byte-identical to a pre-seam
#: one, and `rollout_fallback_fraction` computed over the full partition
#: (`cap + dead_ends`) so it is the quotient of the counts printed beside it.
#:
#: THE UNITS ARE MIXED INSIDE THIS BLOCK, and that is stated rather than left for a
#: reader to trip over: `rollout_leaf_worlds` is per WORLD (weighted by the collapse
#: multiplicity), while the cost ledger -- `rollouts_run`, `rollout_plies`,
#: `rollout_leaves_priced`, `rollout_encode_skipped` -- is per INVOCATION and
#: UNWEIGHTED, because it measures compute that happened once no matter how many
#: draws the search served. So `rollouts_run / rollout_leaf_worlds` is not
#: rollouts-per-world on a run with any collapses; use `unique_worlds_searched` for
#: that denominator.
#:
#: WHY v2 AND NOT v1: `+= weight` is the more informative accumulation (it cannot
#: silently under-count a collapsed draw, and its denominator agrees with
#: `worlds_constructed`, which is already counted per draw), the conditional
#: emission is the only form in which "flag-off is byte-identical" is a fact rather
#: than a claim, and `cap + dead` is the only numerator that is the quotient of its
#: own partition -- v1's cap-only numerator is equal to it only while
#: `rollout_dead_ends == 0`, which v1 enforces by refusing the world rather than by
#: arithmetic. The cost of choosing v2 is that the banked shards need migrating, and
#: that cost is paid explicitly by `migrate_rollout_leaf_shard_v1` rather than by
#: letting a v2 reader quietly read 0 where v1 wrote a count.
ROLLOUT_LEAF_SHARD_SCHEMA = 2

#: The EXACT key set a v2 rollout-leaf shard block carries when the seam engaged and
#: at least one rollout ran. Pinned as a literal for the same reason
#: `ROLLOUT_LEAF_WITNESS_FIELDS` is: a reader that derives its expectation from the
#: shard it is reading cannot detect a re-schema of that shard.
ROLLOUT_LEAF_SHARD_FIELDS = (
    "rollout_leaf_schema",
    "rollout_leaf_modes",
    "rollout_leaf_worlds",
    "rollout_leaves_priced",
    "rollouts_run",
    "rollout_plies",
    "rollout_terminal_hits",
    "rollout_cap_hits",
    "rollout_dead_ends",
    "rollout_encode_skipped",
    "rollout_terminal_fraction",
    "rollout_fallback_fraction",
    "rollout_mean_plies",
)

#: v1's world counter, kept as a literal so the refusal can NAME the schema it
#: found instead of reporting a generic mismatch. A reader that only knew "this key
#: is missing" would send someone looking for a deleted field; this says "you are
#: holding a v1 shard" and points at the migration.
ROLLOUT_LEAF_V1_WORLD_FIELD = "rollout_leaf_world_records"

#: The three columns that are QUOTIENTS of the partition and therefore have no
#: value at all when no rollout ran. v2 OMITS them in that case; v1 rendered them
#: `None`. Named once because two checks read the same set from opposite sides --
#: "these may be absent" and "these must be absent".
ROLLOUT_LEAF_QUOTIENT_FIELDS = (
    "rollout_terminal_fraction",
    "rollout_fallback_fraction",
    "rollout_mean_plies",
)

#: The key names by which a rollout-leaf telemetry block is IDENTIFIED, wherever a
#: writer happened to file it.
#:
#: WHY A MARKER SET AND NOT A PARENT-KEY NAME. `require_banked_shard_witness` finds
#: blocks by looking under the key `engine_mcts`, and that is correct for the
#: witness it checks. It is NOT sufficient for the schema, because the rollout
#: columns reach disk under FOUR different parent spellings, written by four
#: writers:
#:
#:   * `engine_mcts.policy_stats`  -- `foulplay_bridge._write_json`;
#:   * `per_seat[seat].policy_stats` -- `scripts/foulplay_paired_eval.py`'s merged
#:     shard, which copies the whole mapping through verbatim;
#:   * a ROOT-LEVEL `policy_stats` -- `scripts/mcts_acceptance_h2h.py`;
#:   * `engine_stats` -- `scripts/hc_depth_grid.py`.
#:
#: Only the first is under an `engine_mcts` key with a `decisions` field, so a
#: parent-keyed walk passes the other three vacuously. Keying off the block's OWN
#: columns finds all four and does not have to be updated when a fifth writer picks
#: a fifth spelling.
#:
#: DELIBERATELY NOT `startswith("rollout")`: the bridge's `engine_mcts` block and
#: the per-decision witness both carry rollout-prefixed CONFIG echoes and knobs
#: (`rollout_leaf`, `rollout_count`, `rollout_max_plies`), and treating those as an
#: unstamped shard block would refuse every legitimate payload.
ROLLOUT_LEAF_SHARD_MARKERS: frozenset[str] = frozenset(ROLLOUT_LEAF_SHARD_FIELDS) | {
    ROLLOUT_LEAF_V1_WORLD_FIELD
}


def iter_rollout_leaf_shard_blocks(document: Any) -> "list[Mapping[str, Any]]":
    """Every rollout-leaf telemetry block anywhere in a LOADED document.

    Recursive for the same reason `_engine_mcts_blocks` is -- the comparison and
    paired shards nest one block per arm, and the arbiter reads exactly those --
    but keyed on the block's own columns rather than on its parent's name, because
    four writers file the same mapping under four different names.
    """

    found: list[Mapping[str, Any]] = []
    if isinstance(document, Mapping):
        if ROLLOUT_LEAF_SHARD_MARKERS & {str(key) for key in document}:
            found.append(document)
        for value in document.values():
            found.extend(iter_rollout_leaf_shard_blocks(value))
    elif isinstance(document, (list, tuple)) and not isinstance(document, (str, bytes)):
        for value in document:
            found.extend(iter_rollout_leaf_shard_blocks(value))
    return found


def require_rollout_leaf_document_schema(document: Any) -> None:
    """THE READER-SIDE REFUSAL, on the other side of the disk.

    WHY THIS FUNCTION EXISTS, stated as the correction it is. An earlier revision
    of `require_banked_shard_witness` claimed that "a shard written past a deleted
    writer-side guard is REFUSED ON READ instead of pooled. Both frames -- opposite
    sides of the artifact -- would have to be deleted together". That was FALSE.
    `require_rollout_leaf_shard_schema` had NO read-path call site: its only two
    non-test callers were `require_banked_shard_witness` (write side) and
    `migrate_rollout_leaf_shard_v1` (write side), and the first NESTED the second,
    so deleting the ONE line `require_banked_shard_witness(payload)` removed BOTH
    refusals at once. The "both frames must go" defence described a topology the
    code did not have.

    So the reader side is now real, and it is reached by a different call chain
    from a different process: `scripts/foulplay_paired_eval.py` calls it on the
    bridge summary it loads off disk, and `scripts/foulplay_power_report.py` calls
    it on every merged shard it pools. Neither import path passes through
    `foulplay_bridge`, which is what makes the two deletions independent -- and the
    battery proves it by deleting each alone and both together.
    """

    for block in iter_rollout_leaf_shard_blocks(document):
        require_rollout_leaf_shard_schema(block)


def guarded_document_text(
    document: Any, *, indent: int = 2, sort_keys: bool = False
) -> str:
    """Render a document to JSON, refusing it FIRST. THE ONE PLACE A DOCUMENT
    BECOMES BYTES outside `foulplay_bridge._shard_json_text`.

    WHY A FUNNEL AND NOT A GUARD CALL PER WRITER, stated as the correction it is.
    Review measured that FOUR of the seven `require_rollout_leaf_document_schema`
    call sites were FREE DELETIONS: deleting the calls at
    `scripts/foulplay_paired_eval.py`, `scripts/mcts_acceptance_h2h.py`,
    `scripts/hc_depth_grid.py` and this module's own CLI -- individually and all
    four together -- produced ZERO semantic failures across the whole suite. The
    only red was a sha256 content pin, which is a pin on the bytes and not on the
    behaviour. All four sites are the same shape: a `main()` body no test drives,
    where the guard is one deletable statement standing beside the write it is
    supposed to dominate.

    Routing the write THROUGH the refusal makes the guard non-deletable by
    construction rather than by discipline: there is no longer a spelling of "write
    the shard" at those sites that does not refuse it first, so the only remaining
    mutation is deleting the refusal in HERE -- one site, directly unit-testable,
    and killed by `test_the_document_funnel_REFUSES_BEFORE_IT_WRITES`. This is the
    same argument `_shard_json_text` already makes for the bridge's two writers,
    applied to the four the enumeration missed.
    """

    require_rollout_leaf_document_schema(document)
    return json.dumps(document, indent=indent, sort_keys=sort_keys)


def write_guarded_document(
    path: Any,
    document: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
    trailing_newline: bool = False,
) -> None:
    """Write a document to `path`, refusing it first.

    The refusal happens BEFORE the file is opened, so a refused document leaves no
    partial artifact behind -- a half-written shard is worse than no shard, because
    it is the one a pooling reader might still parse.
    """

    from pathlib import Path  # noqa: PLC0415 — stdlib, imported at the use site

    text = guarded_document_text(document, indent=indent, sort_keys=sort_keys)
    if trailing_newline:
        text += "\n"
    Path(path).write_text(text, encoding="utf-8")


def require_rollout_leaf_shard_schema(shard: Mapping[str, Any]) -> None:
    """Refuse a shard whose rollout-leaf block is not this reader's schema.

    THE FAILURE THIS EXISTS FOR is not a crash, it is the absence of one. Two
    sibling branches wrote the same shard surface under two schemas; whichever
    landed second would have left every reader silently reading a key the writer no
    longer emits -- `rollout_leaf_worlds` absent reads as "the arm engaged zero
    worlds", which is the most flattering possible misreading of a banked arm run
    and is indistinguishable from a real zero.

    Three shapes refuse, and each one is a schema statement rather than a value
    statement:

    * a block carrying rollout keys with NO version stamp -- either a v1 shard or a
      writer mid-rename, and the reader cannot tell which;
    * a block carrying v1's `rollout_leaf_world_records`, named as v1 with the
      migration pointed at;
    * a block carrying BOTH spellings -- a half-migrated writer, the state in which
      two numbers that are supposed to be one disagree silently.

    A shard with no rollout keys at all is ACCEPTED and is not a defect: flag-off
    emits the pre-seam payload byte-identically, which is the whole point of the
    conditional emission. That is why the predicate is "any rollout key" rather
    than "the arm was configured": this function reads artifacts, and an artifact
    does not carry the launch command.
    """

    if not isinstance(shard, Mapping):
        raise EngineShardSchemaError(
            f"a rollout-leaf shard block must be a mapping, got {type(shard).__name__}."
        )
    present = sorted(key for key in shard if str(key).startswith("rollout"))
    if not present:
        return
    if ROLLOUT_LEAF_V1_WORLD_FIELD in shard and "rollout_leaf_worlds" in shard:
        raise EngineShardSchemaError(
            f"this shard carries BOTH {ROLLOUT_LEAF_V1_WORLD_FIELD!r} and "
            "'rollout_leaf_worlds'. That is a half-migrated writer: the two are the "
            "same quantity under two accumulation rules (`+= 1` per crate report "
            "versus `+= weight` per world), so a shard carrying both is a shard on "
            "which they can disagree with nothing to say which is the arm's world "
            "count. Emit exactly one."
        )
    if ROLLOUT_LEAF_V1_WORLD_FIELD in shard:
        raise EngineShardSchemaError(
            f"this shard is rollout-leaf schema v1: it carries "
            f"{ROLLOUT_LEAF_V1_WORLD_FIELD!r} rather than 'rollout_leaf_worlds', so "
            "its world count was accumulated `+= 1` per crate report and its "
            "fallback fraction over `rollout_cap_hits` alone. A v"
            f"{ROLLOUT_LEAF_SHARD_SCHEMA} reader would read the missing key as ZERO "
            "engaged worlds, which is a banked arm run reading as no arm at all. "
            "Migrate it with `migrate_rollout_leaf_shard_v1` -- which refuses unless "
            "the rename is provably value-preserving on this shard -- rather than "
            "pooling it as it stands."
        )
    version = shard.get("rollout_leaf_schema")
    if version is None:
        raise EngineShardSchemaError(
            f"this shard carries rollout-leaf keys ({', '.join(present)}) and NO "
            "'rollout_leaf_schema' stamp. An unstamped block is unresolvable after "
            "the fact: 'written before the stamp existed' and 'written by a writer "
            "that dropped a field' are the same artifact. Refusing rather than "
            "guessing which."
        )
    if int(version) != ROLLOUT_LEAF_SHARD_SCHEMA:
        raise EngineShardSchemaError(
            f"this shard is rollout-leaf schema v{int(version)}; this reader "
            f"expects v{ROLLOUT_LEAF_SHARD_SCHEMA}. Refusing rather than reading a "
            "key set it cannot place."
        )
    missing = [name for name in ROLLOUT_LEAF_SHARD_FIELDS if name not in shard]
    # `rollouts_run == 0` is the one legitimately partial block: the arm engaged and
    # no rollout launched, so the three quotients have no denominator. The COUNTS are
    # still required -- their absence is a dropped field, not an undefined ratio.
    #
    # AND THE EXEMPTION IS SYMMETRIC, which the first revision got wrong in the
    # flattering direction. Making the quotients merely OPTIONAL at zero accepted a
    # block that carried them anyway with the value `None` -- which is exactly the v1
    # shape (`rollout_terminal_fraction: None` when the seam never ran, emitted
    # unconditionally), and exactly what the sibling bridge branch writes on a
    # FLAG-OFF shard: thirteen rollout keys, zeroed counts, `None` fractions, stamped
    # v2. Under v2 that block does not exist at all -- `to_dict` emits nothing when
    # `rollout_leaf_modes` is empty and omits the quotients when `rollouts_run` is 0,
    # and the migration pops them -- so a v2-stamped block carrying a quotient at
    # zero rollouts is a v1 writer wearing a v2 stamp. Refused BY NAME rather than
    # accepted as "partial".
    if int(shard.get("rollouts_run") or 0) == 0:
        missing = [name for name in missing if name not in ROLLOUT_LEAF_QUOTIENT_FIELDS]
        undefined = [name for name in ROLLOUT_LEAF_QUOTIENT_FIELDS if name in shard]
        if undefined:
            raise EngineShardSchemaError(
                f"this shard reports rollouts_run={shard.get('rollouts_run')!r} and "
                f"still carries {', '.join(undefined)} "
                f"({', '.join(f'{name}={shard[name]!r}' for name in undefined)}). A "
                "quotient of an empty partition has no value: v1 rendered it `None` "
                f"and emitted the block unconditionally, so a v{ROLLOUT_LEAF_SHARD_SCHEMA}"
                "-stamped block carrying one is a v1 writer wearing this schema's "
                "stamp. v2 OMITS these three at zero rollouts -- see "
                "`EngineMctsStats.to_dict` and `migrate_rollout_leaf_shard_v1`, which "
                "pops them -- and `None` is the value a pooling reader averages as "
                "though it were a measurement."
            )
    if missing:
        raise EngineShardSchemaError(
            f"a v{ROLLOUT_LEAF_SHARD_SCHEMA} rollout-leaf shard block is missing "
            f"{', '.join(missing)}. Every name in ROLLOUT_LEAF_SHARD_FIELDS is a "
            "field a reader of this schema will look for, and an absent one reads as "
            "a zero rather than as an absence."
        )
    unknown = sorted(set(present) - set(ROLLOUT_LEAF_SHARD_FIELDS))
    if unknown:
        raise EngineShardSchemaError(
            f"a v{ROLLOUT_LEAF_SHARD_SCHEMA} rollout-leaf shard block carries "
            f"unrecognised rollout keys {unknown}. A new column is a schema change "
            "and needs a version bump, because a reader pooling stamped-v"
            f"{ROLLOUT_LEAF_SHARD_SCHEMA} shards will treat this one as though it "
            "had the same columns as the rest."
        )
    rollouts_run = int(shard["rollouts_run"])
    terminal = int(shard["rollout_terminal_hits"])
    cap = int(shard["rollout_cap_hits"])
    dead = int(shard["rollout_dead_ends"])
    # THE PARTITION IS CHECKED AT ZERO TOO. The first revision returned early on
    # `rollouts_run == 0`, which short-circuited every remaining check -- so a block
    # reporting `rollouts_run=0` alongside `rollout_cap_hits=5` was accepted, and
    # `rollouts_run=0` is precisely what a flag-off unconditional writer emits. The
    # identity is not undefined at zero, it is TRIVIAL at zero (0 + 0 + 0 == 0), and a
    # non-trivial reading is a counter wired to the wrong population. Only the
    # QUOTIENTS need a non-zero denominator, and only they are gated below.
    if terminal + cap + dead != rollouts_run:
        raise EngineShardSchemaError(
            f"the shard's rollout partition does not account for every rollout: "
            f"terminal={terminal} + cap={cap} + dead_ends={dead} != "
            f"rollouts_run={rollouts_run}."
        )
    # THE WORLD COUNTER AGAINST THE PRICER TALLY. `rollout_leaf_modes` and
    # `rollout_leaf_worlds` are two surfaces of ONE datum written in one pass
    # (`+= weight` into both), so their sum is an identity rather than a coincidence
    # -- and it is the identity that makes the WEIGHTED accumulation falsifiable.
    # Without it, `rollout_leaf_modes[mode] += weight -> += 1` is invisible from any
    # artifact: the modes mapping is only ever read for its KEYS, so the seventh
    # instance of the Counter drift this module's own docstring catalogues had no
    # value-level check anywhere. `sum(modes) == worlds` is that check.
    modes = shard["rollout_leaf_modes"]
    if not isinstance(modes, Mapping):
        raise EngineShardSchemaError(
            f"the shard's rollout_leaf_modes is {modes!r}, not a mapping of pricer "
            "name to world count."
        )
    worlds = int(shard["rollout_leaf_worlds"])
    tallied = sum(int(count) for count in modes.values())
    if tallied != worlds:
        raise EngineShardSchemaError(
            f"the shard's pricer tally does not sum to its world count: "
            f"sum(rollout_leaf_modes)={tallied} != rollout_leaf_worlds={worlds}. Both "
            "are accumulated `+= weight` from the same datum in the same pass, so "
            "they are one number written twice -- a disagreement means one of the two "
            "accumulations is unweighted, which UNDER-COUNTS a collapsed draw (two "
            "identical belief draws share one search, so `+= 1` records one world "
            "where two were represented) and is the drift this module has now seen "
            "seven times on seven surfaces."
        )
    if rollouts_run == 0:
        return
    expected = (cap + dead) / rollouts_run
    if abs(float(shard["rollout_fallback_fraction"]) - expected) > 1e-9:
        raise EngineShardSchemaError(
            f"the shard's rollout_fallback_fraction "
            f"{shard['rollout_fallback_fraction']!r} is not the quotient of its own "
            f"partition ({cap} + {dead}) / {rollouts_run} = {expected!r}. Under v1 "
            "the numerator was `cap` alone; a v1 fraction on a v"
            f"{ROLLOUT_LEAF_SHARD_SCHEMA}-stamped shard reads False here, which is "
            "the point -- the two agree only while dead_ends is zero."
        )


def migrate_rollout_leaf_shard_v1(shard: Mapping[str, Any]) -> dict[str, Any]:
    """Rename a v1 rollout-leaf shard block to v2, or refuse.

    THE MIGRATION IS CONDITIONAL, and the condition is what makes it a migration
    rather than a relabel. v1 counted `+= 1` per crate report; v2 counts
    `+= weight`, the collapse multiplicity of the draw that report served. The two
    numbers are equal if and only if NO draw was collapsed -- and the shard says so
    itself: `worlds_collapsed` is `sum(multiplicity - 1)`, so `worlds_collapsed == 0`
    is exactly "every weight was 1". Where it is non-zero the v1 number is a count
    of reports being relabelled as a count of worlds, and this refuses rather than
    banking the difference.

    The second condition is the fallback numerator. v1's is `cap` alone and v2's is
    `cap + dead_ends`, so the migrated fraction is the v1 fraction if and only if
    `rollout_dead_ends == 0`. v1 refuses a non-zero dead-end count upstream, so this
    holds on every shard v1 could have written -- asserted rather than assumed,
    because "the writer refuses it" is a claim about a version of the writer.

    Measured on the four banked arbiter shards
    (`ceiling-c3-rollout-arbiter-game-20260817`): `worlds_collapsed == 0` and
    `rollout_dead_ends == 0` on all four, so the rename is provably value-preserving
    there and the migration is a rename plus the three quotients v1 rendered `None`.
    """

    if ROLLOUT_LEAF_V1_WORLD_FIELD not in shard:
        raise EngineShardSchemaError(
            f"not a v1 rollout-leaf shard block: no {ROLLOUT_LEAF_V1_WORLD_FIELD!r}."
        )
    # ABSENT IS NOT ZERO, and this module says so three hundred lines up before doing
    # the opposite here. `int(shard.get("worlds_collapsed") or 0)` read a shard that
    # never recorded the field as a shard that recorded no collapses -- and
    # `worlds_collapsed == 0` is the ENTIRE condition under which this migration
    # claims to be value-preserving, so reading its absence as a pass is reading the
    # premise of the proof off a field that was not measured. Both conditions are now
    # required to be PRESENT; a writer that does not report them cannot be migrated,
    # because "no collapses happened" and "this writer does not count collapses" are
    # different statements and only the first licenses the rename.
    for name in ("worlds_collapsed", "rollout_dead_ends"):
        if name not in shard:
            raise EngineShardSchemaError(
                f"refusing to migrate a shard that carries no {name!r}. The rename is "
                "value-preserving only while worlds_collapsed == 0 and "
                "rollout_dead_ends == 0, so a shard that does not report one of them "
                "does not carry the evidence the migration's own proof rests on. "
                "ABSENT IS NOT ZERO: reading a missing count as a passing count is "
                "how a report tally gets published under a world count's name."
            )
    collapsed = int(shard["worlds_collapsed"] or 0)
    if collapsed != 0:
        raise EngineShardSchemaError(
            f"refusing to migrate a shard with worlds_collapsed={collapsed}. v1's "
            f"{ROLLOUT_LEAF_V1_WORLD_FIELD!r} counted crate REPORTS (`+= 1`) and v2's "
            "'rollout_leaf_worlds' counts WORLDS (`+= weight`); they are the same "
            "number only when no draw was collapsed. Renaming here would publish a "
            "report count under a world count's name."
        )
    dead = int(shard["rollout_dead_ends"] or 0)
    if dead != 0:
        raise EngineShardSchemaError(
            f"refusing to migrate a shard with rollout_dead_ends={dead}. v1's "
            "rollout_fallback_fraction has numerator `cap` and v2's has "
            "`cap + dead_ends`, so the migrated fraction would differ from the "
            "banked one without the shard saying so."
        )
    migrated = {
        key: value for key, value in shard.items() if key != ROLLOUT_LEAF_V1_WORLD_FIELD
    }
    worlds = int(shard[ROLLOUT_LEAF_V1_WORLD_FIELD])
    if worlds == 0:
        # v1 emitted the whole block unconditionally, so a flag-OFF v1 shard carries
        # zeros and `None` fractions for a seam that never ran. v2 emits nothing at
        # all in that case, so the migration DROPS the block rather than stamping a
        # zeroed one as though the arm had engaged.
        return {
            key: value
            for key, value in migrated.items()
            if not str(key).startswith("rollout")
        }
    migrated["rollout_leaf_schema"] = ROLLOUT_LEAF_SHARD_SCHEMA
    migrated["rollout_leaf_worlds"] = worlds
    rollouts_run = int(shard.get("rollouts_run") or 0)
    if rollouts_run:
        cap = int(shard["rollout_cap_hits"])
        recomputed = {
            "rollout_terminal_fraction": int(shard["rollout_terminal_hits"])
            / rollouts_run,
            "rollout_fallback_fraction": (cap + dead) / rollouts_run,
            "rollout_mean_plies": int(shard["rollout_plies"]) / rollouts_run,
        }
        # AND IT DOES NOT OVERWRITE A BANKED VALUE IN SILENCE. The first revision
        # assigned all three unconditionally while the docstring called the migration
        # "provably value-preserving", and the two statements were not compatible: a v1
        # shard carrying `rollout_terminal_fraction: 0.99` and `rollout_mean_plies:
        # 999.0` came out the other side as 0.8 and 20.0 with nothing recording that
        # anything had changed. Only `rollout_fallback_fraction` is a DEFINED
        # re-derivation here (v1's numerator was `cap`, v2's is `cap + dead`, and `dead
        # == 0` is enforced above, so the two rules give the same number); the other
        # two have the same definition under both schemas, so a disagreement is not a
        # schema difference -- it is a shard whose printed quotient does not follow
        # from its own counts, and re-deriving it would launder that.
        #
        # So: absent -> filled in (v1 rendered these `None` when nothing ran, and the
        # `None` is dropped by the same rule). Present and equal -> left alone. Present
        # and DIFFERENT -> refused, with both values named. That is what makes
        # "value-preserving" a checked property rather than a description of intent.
        for name, value in recomputed.items():
            banked = migrated.get(name)
            if banked is None:
                migrated[name] = value
                continue
            if abs(float(banked) - value) > 1e-9:
                raise EngineShardSchemaError(
                    f"refusing to migrate a shard whose banked {name} "
                    f"({banked!r}) does not equal the value its own counts imply "
                    f"({value!r}). "
                    + (
                        "v1's fallback numerator was `cap` and v2's is `cap + "
                        "dead_ends`, but `rollout_dead_ends == 0` is enforced above, so "
                        "the two rules agree here and a difference cannot be the "
                        "schema change."
                        if name == "rollout_fallback_fraction"
                        else "This column has the SAME definition under v1 and v2, so "
                        "the migration has no licence to change it."
                    )
                    + " Overwriting it would publish a different number under a "
                    "'provably value-preserving' rename."
                )
            migrated[name] = value
    else:
        for name in ROLLOUT_LEAF_QUOTIENT_FIELDS:
            migrated.pop(name, None)
    require_rollout_leaf_shard_schema(migrated)
    return migrated


#: EVERY counter that is a CLAIM ABOUT ONE DECISION rather than a measure of work
#: done. `_search_ladder` rewinds all of them to the winning rung, because
#: `_search_model` charges them once per RUNG and an escalating decision would
#: otherwise vote once per rung it happened to climb.
#:
#: This list exists because review found the same defect FOUR times on four
#: surfaces -- the override counters, the per-decision rows, the override addresses,
#: and then these -- each round fixing one more. Enumerating the class is the only
#: fix that generalises: a new per-decision counter is added HERE or the sibling
#: test refuses it.
#:
#: What is deliberately NOT here, and why:
#:   * `model_evals`, `total_iterations`, every `*_wall_seconds`, `worlds_searched`,
#:     `world_search_attempts`, the `collision_*` family -- measures of WORK. A rung
#:     really did that work; summing it across rungs is what a cost analysis wants
#:     and `ladder_rungs_per_decision` is how a reader divides it.
#:   * `depth_reached_*` -- work too, and per WORLD rather than per decision, so
#:     rewinding them would break the histogram's relationship to
#:     `total_iterations`. BUT A STATED LIMITATION COMES WITH THEM: on a dynamic cell
#:     `depth_reached_mean` is a mixture over rungs run at DIFFERENT depth caps, so
#:     it is not "how deep did search get" for a decision -- the early, shallow,
#:     most-numerous rungs dominate it. Read it against
#:     `ladder_rungs_per_decision`, and use `ladder_depth_rungs` against
#:     `ladder_unsaturated_stops` to ask whether depth actually advanced. Raised in
#:     review; recorded rather than silently inherited.
#:   * `search_override_unmeasured_causes`, `world_failure_reasons`,
#:     `fallback_reasons` -- CAUSE TAXONOMIES. A cause a discarded rung hit is still
#:     a cause the run encountered, and none is anyone's denominator.
#:   * `fallback_decisions` -- gross, and nothing to net: one PLAYED search per
#:     decision. The SHADOW is the only second search a decision can contain, and it
#:     the SHADOW's contribution out (see `_search_ladder`), which is the only
#:     second search a decision can now contain.
LADDER_PER_DECISION_CLAIMS = (
    "override_measured_decisions",
    "model_override_decisions",
    "search_override_unmeasured",
    # H2's headline. `root_q_gap_mean` is quoted as "the gap between the two arms
    # search is choosing between", i.e. per decision -- so a decision that climbed
    # three rungs contributed three gaps to it, from three different budgets.
    "root_arm_gap_samples",
    "root_q_gap_sum",
    "root_visit_gap_sum",
    # H4's predictor side, and both are named `_decisions`.
    "opponent_top_arm_decisions",
    "opponent_prior_arm_decisions",
    # "decisions where a stop was accepted" -- one per decision, not one per rung.
    "early_stop_accepted_decisions",
    # The observational selector measurement is also made once per completed
    # root search.  Keep a speculative ladder rung from becoming a second vote.
    "root_selector_shadow_measured_decisions",
)

#: The same class, for claims held in a Counter rather than a number. They need a
#: SEPARATE mechanism and that is the whole reason this tuple exists: the generic
#: rewind snapshots with `getattr`, which for a mutable returns a REFERENCE, so
#: `now - before` compares the object with itself and the rewind is a silent no-op.
#: Review demonstrated it -- appending a histogram to the scalar tuple above raised
#: no error, changed nothing, and passed every test.
#:
#: These are the SIXTH surface of the same defect. `root_q_gap_histogram` is
#: incremented on the same line block as `root_q_gap_sum`, from the same datum, once
#: per rung -- so rewinding the sum and not the histogram left
#: `sum(histogram.values()) == root_arm_gap_samples` false, and the published H2 mean
#: per-decision while the quartiles read off the histogram stayed per-rung. Two
#: surfaces disagreeing is the failure this module names in its own comments.
LADDER_PER_DECISION_CLAIM_HISTOGRAMS = (
    "root_q_gap_histogram",
    "root_visit_gap_histogram",
)

#: Hard floor for a dynamic ladder's depth. Depth 1 is a one-ply search, which is
#: no better than the raw policy -- so the cheapest rung, the one most decisions
#: never leave, must still be a real search. Owner-set.
LADDER_MIN_DEPTH_FLOOR = 2

#: The id Showdown gives the recharge pseudo-move it substitutes for a locked mon's moveset.
_RECHARGE_REQUEST_MOVE_ID = "recharge"

#: The id Showdown gives the Struggle pseudo-move it substitutes when a mon's request would
#: otherwise offer NO move at all (``sim/pokemon.ts`` ``getMoveRequestData``, the
#: ``else if (!moves.length)`` arm). The engine has no Struggle arm to enumerate, so the same
#: state reaches ``_map_choices`` as the ``MoveChoice::None`` display -- see the translation there.
_STRUGGLE_REQUEST_MOVE_ID = "struggle"


def self_recharge_from_action_candidates(observation_metadata: Any) -> bool:
    """Whether the request's LEGAL CHOICE SET is exactly the recharge pseudo-move.

    Showdown's ``Pokemon.getMoveRequestData`` sets ``this.trapped = true`` whenever
    ``getLockedMove()`` returns anything, and ``getMoves(lockedMove)`` short-circuits to the
    single synthetic entry ``[{move: 'Recharge', id: 'recharge'}]`` when and only when that
    locked move is ``recharge`` (``sim/pokemon.ts:968``, ``:1084-1088``). ``mustrecharge`` is
    gen3's only ``onLockMove: 'recharge'``, so a request offering nothing but ``recharge`` is
    not evidence about the lock, it IS the lock, disclosed to the seat that has to act on it.

    READ FROM ``action_candidates``, NOT THE RAW REQUEST. Three reasons, in order of weight:

    1. ``action_candidates`` is published by ``_observation_metadata`` UNCONDITIONALLY, on every
       schema, unlike the v4-gated ``self_must_recharge`` this backstops. The raw request would
       also work, but only for callers holding a ``public_materialization_state``.
    2. It is what a RECORDED ROW carries. ``scripts/fidelity_gate_events.py``'s
       ``production_recharging_slots`` exists to be "``recharging_slots`` as production builds
       it", and it is handed observation metadata, not a ``PolicyContext``. A request-based rule
       would be UNMIRRORABLE there -- the payload's ``selfActiveMoves`` drops the synthetic entry
       (it carries no ``pp``/``maxpp``, so ``_request_active_moves`` filters it out), so the
       corpus row has no request-side trace of the lock at all. The gate would then seed worlds
       without MUSTRECHARGE while production seeds them with it, and stop measuring this change.
    3. It covers contexts that carry metadata but no materialization state -- ``fallback_replay``
       records and cached rollouts.

    This is the same fold ``fallback_replay._request_legal_choices`` applies to produce the
    ``request offered: recharge`` line in the refusal records that diagnosed this bug; the
    candidate's ``legal`` flag is ``bool(state.legal_action_mask[action_index])`` at the source
    (``showdown.py:7530``), so no separate mask read is needed.

    Deliberately narrow: the legal set must be EXACTLY one entry, a move, spelled ``recharge``.
    An Encore lock, a Choice lock and a mid-charge Solar Beam all present one legal move too,
    but under their real move id, and a partly-disabled moveset presents several. Seeding
    MUSTRECHARGE for any of those would model a mon that cannot act when it can -- silently
    wrong, which is worse than the refusal this removes.
    """

    if not isinstance(observation_metadata, Mapping):
        return False
    candidates = observation_metadata.get("action_candidates")
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        return False
    legal = [
        candidate
        for candidate in candidates
        if isinstance(candidate, Mapping) and candidate.get("legal")
    ]
    if len(legal) != 1:
        return False
    only = legal[0]
    if only.get("kind") != "move":
        return False
    return normalize_id(str(only.get("move_id") or "")) == _RECHARGE_REQUEST_MOVE_ID


# Public because source-isolated MCTS transport validates and preserves this
# exact evidence in a durable game receipt.  Adding a status is a protocol
# change, not a local telemetry edit.
OPPONENT_REQUEST_ORDER_STATUS_VALUES = frozenset(
    {
        "resolved",
        "empty_party",
        "duplicate_party",
        "public_order_walk_error",
        "rejected_public_order_walk",
        "lost_active_permutation",
        "non_permutation_result",
    }
)

# The native crate reports one count for every interior node that reverts to
# uniform priors. Keep this vocabulary closed so a source/image mismatch cannot
# silently turn an unrecognised branch failure into an unlabelled aggregate.
BRANCH_PRIOR_FALLBACK_REASON_VALUES = frozenset(
    {
        "empty_action_map",
        "unmapped_action",
        "action_index_out_of_range",
        "invalid_mapped_mass",
        "missing_model_head_row",
        "decision_arm_count_mismatch",
    }
)


@dataclass(frozen=True)
class OpponentRequestOrderResolution:
    """A resolved public request order or a closed, source-derived refusal.

    The status is deliberately a small protocol between the Python boundary and
    the crate.  A future opponent-prior comparison must be able to distinguish
    an unavailable public permutation from a model/prior failure; ``None``
    alone made the two indistinguishable in R4.
    """

    order: tuple[str, ...] | None
    status: str
    failure_witness: Mapping[str, object] | None = None


def opponent_request_order_resolution(
    context, party_species, *, sampled_own_party: bool = False,
    capture_failure_witness: bool = False,
) -> OpponentRequestOrderResolution:
    """Resolve the opponent request order and retain the fail-closed reason.

    Showdown keeps a player's active at request slot 0 and swaps the incoming
    mon into slot 0 on every switch-in (`sim/battle-actions.ts` `switchIn`, an
    unconditional slot swap that also fires for forced replacements and for
    `dragIn`). The resulting order is the label space of the model's opponent
    action head, so the crate needs it to gather opponent priors onto the right
    arms -- and the crate cannot derive it, having no pre-root protocol lines.

    This REUSES `determinization._public_opponent_team_index_walk`, which
    already maintains exactly this permutation as `current_order` while
    decoding recorded opponent switch actions. Reuse is the point: five
    hand-rolled reconstructions were each wrong, and the fifth -- diffing the
    opponent's public active across OUR decision rounds -- was wrong on 170 of
    811 decisions across 12 live games because the opponent also acts at rounds
    we are not requested at (a forced replacement after a faint), which that
    diff cannot see. The walk consumes the opponent's trajectory steps directly
    and reconciles them against the next observed active, so it sees those
    rounds; it is also the code that already handles Roar/Whirlwind drags and
    same-chunk faint replacements.

    The opt-in own-policy callback instead knows its hypothesized sampled
    party, not the historical opponent's hidden slot order. With
    `sampled_own_party=True`, seed the walk from that hypothesis and resolve
    public switch/drag species against it. Never reuse request-local switch
    indexes from a different replay world. The default public-only walk and
    incumbent-prior path remain unchanged.

    Fails closed rather than guessing: the walk returns None when the public
    data is inconsistent, and sets `active_position` to None when it loses
    track of the permutation. Either means no order. A wrong order silently
    permutes opponent switch priors, and nothing downstream can detect it.

    Returning None is now a REFUSAL the crate honours, not a hand-off to a
    fallback. It used to be the latter: `leaf.rs::root_opponent_order`
    substituted a one-swap approximation whenever this returned None, so the
    refusal became a confident wrong answer one layer down -- fail-closed here,
    fail-OPEN there. The crate refuses too as of #1194: the opponent action map
    is all-`None`, the node keeps uniform priors, and the refusal is counted in
    `prior_fallbacks`. Do not reintroduce a caller-side fallback on the
    strength of this docstring; there is no longer anything to degrade to, and
    that is deliberate.
    """
    from .determinization import _public_opponent_team_index_walk

    party = [normalize_id(str(name)) for name in party_species]
    if not party:
        return OpponentRequestOrderResolution(None, "empty_party")
    canonical_party = [canonical_gen3_randbat_species_id(name) for name in party]
    if len(set(party)) != len(party) or len(set(canonical_party)) != len(canonical_party):
        # Slot swaps are resolved by species name downstream, so a duplicated
        # species — including two cosmetic forms of the same Gen 3 randbat
        # species — makes the public mapping ambiguous.
        return OpponentRequestOrderResolution(None, "duplicate_party")
    opponent_slot = "p2" if getattr(context, "player_id", "p1") == "p1" else "p1"
    failure_witness: dict[str, object] = {}
    try:
        walk = _public_opponent_team_index_walk(
            context,
            opponent_slot=opponent_slot,
            team_size=len(party),
            party_index_by_species={species: index for index, species in enumerate(canonical_party)},
            **({"sampled_party_species": party} if sampled_own_party else {}),
            **({"failure_witness": failure_witness} if capture_failure_witness else {}),
        )
    except Exception:  # noqa: BLE001 - never break search over telemetry
        return OpponentRequestOrderResolution(None, "public_order_walk_error")
    if walk is None:
        if capture_failure_witness:
            failure_witness.setdefault("site", "unclassified_public_order_walk")
            failure_witness["sampled_party"] = [name[:64] for name in party[:6]]
        return OpponentRequestOrderResolution(
            None, "rejected_public_order_walk",
            failure_witness if capture_failure_witness else None,
        )
    _constraints, current_order, active_position = walk
    if active_position is None:
        # The walk stopped trusting its own permutation.
        return OpponentRequestOrderResolution(None, "lost_active_permutation")
    if sorted(current_order) != list(range(len(party))):
        return OpponentRequestOrderResolution(None, "non_permutation_result")
    return OpponentRequestOrderResolution(
        tuple(party[index] for index in current_order), "resolved"
    )


def opponent_request_order(context, party_species) -> list[str] | None:
    """The opponent's Showdown request order at this decision, or None.

    Compatibility wrapper for callers that only need the order.  New native
    prior work must use :func:`opponent_request_order_resolution` so a refusal
    remains diagnosable rather than becoming an unlabelled uniform fallback.
    """

    resolution = opponent_request_order_resolution(context, party_species)
    return list(resolution.order) if resolution.order is not None else None


def _leading_choice(weights: Mapping[str, float]) -> Optional[str]:
    """First strict maximum in insertion order, or None on an empty mapping.

    The SAME rule `_map_choices` applies to the visit aggregate. Every weighting
    compared anywhere in this file goes through it, so a tie resolves on the same
    side for all of them: a tie-break that differed between the model's priors
    and the search's visits would manufacture an override out of a tie, which is
    exactly how an override rate acquires a floor it did not earn.
    """
    best: Optional[str] = None
    best_weight = 0.0
    for choice, weight in weights.items():
        if weight > best_weight:
            best_weight = weight
            best = choice
    return best


def _leading_pair(weights: Mapping[str, float]) -> list[str]:
    """The top two choices by weight, insertion order breaking ties, 0-2 long."""
    ordered = sorted(
        enumerate(weights.items()), key=lambda pair: (-pair[1][1], pair[0])
    )
    return [choice for _position, (choice, weight) in ordered[:2] if weight > 0.0]


def _gap_bucket(gap: float) -> str:
    """A 0.01-wide bucket label for a gap in [0, 1].

    Bucketed rather than raw, for the reason `depth_reached_histogram` is: a
    per-decision value keyed raw would mint a key per decision and the block
    would grow with the run. Two decimals is finer than any leaf-eval noise floor
    H2 could plausibly compare against.
    """
    return f"{max(0.0, min(1.0, gap)):.2f}"


@dataclass(frozen=True)
class _RootArmAggregate:
    """The root's arms, pooled across a decision's searched worlds.

    Pooled the SAME way the visit aggregate that picks the action is: each world
    normalized, then summed over RECORDS, so a duplicated belief completion
    weighs its multiplicity on every quantity here. Anything else would compare
    differently-pooled numbers -- a per-world vote, or one world's arms, answers
    a question about a world rather than about the decision that was played.
    """

    #: Acting seat, summed per-world visit shares (totals to the record count).
    visit_share: Counter
    #: Acting seat, visit-share-weighted mean Q per arm, in the ACTING seat's
    #: frame. See `_aggregate_root_arms` on the frame flip.
    arm_q: dict[str, float]
    #: Acting seat, summed per-world prior shares. Empty when unmeasurable.
    prior_share: Counter
    #: Acting seat, summed per-world *reported* prior shares. Unlike
    #: ``prior_share``, this retains the native fallback vector too: the
    #: kill-switch deliberately leaves every arm at ``1 / n`` while
    #: ``root_priors`` is null, and a replay needs to witness both facts
    #: together. It is observational only and never supplies a model argmax.
    reported_prior_share: Counter
    #: Number of searched worlds that supplied each reported acting-arm prior.
    #: A partial vector must never be normalized into an apparently complete
    #: replay witness.
    reported_prior_worlds: Counter
    #: Opponent seat, the same two shares. The opponent's arms are in the report
    #: and were never absorbed; they are H4's whole predictor side.
    opponent_visit_share: Counter
    opponent_prior_share: Counter
    #: Why the acting seat's prior aggregate cannot be used, or None.
    prior_cause: Optional[str]


def _aggregate_root_arms(world_runs: Sequence[Mapping[str, Any]]) -> _RootArmAggregate:
    """Pool both seats' root arms over a decision's world reports.

    PURE. It moves no counter, which is what lets the override probe run on every
    searched decision without disturbing `unmapped_choices` /
    `choices_unmapped_causes` -- campaign stop-condition terms that the early-stop
    path's probe call already inflates.

    MEASURABILITY IS NOT INFERRED FROM THE PRIOR VALUES on the acting seat. When
    the crate's root prior path falls back, `MoveStats::prior` keeps the uniform
    `1/n` it was constructed with, which in a report is indistinguishable from a
    model prior that happens to be flat -- so reading the arms alone would return
    a confident argmax (the first arm, on the tie-break) for a decision where the
    model expressed nothing, and the honesty counter would read zero while the
    whole measurement was fiction. `root_priors` is `null` exactly when the path
    did not resolve, so it is the authority; the arms only supply the pairing the
    visit-sorted entries destroy, and the two are CROSS-CHECKED as multisets so a
    pairing bug cannot pass as a value.

    The OPPONENT seat has no such authority -- the crate exports no
    `root_opponent_priors` -- so uniformity is the only available signal there and
    it is used as one: all-equal arms are refused rather than argmaxed.
    """
    visit_share: Counter = Counter()
    prior_share: Counter = Counter()
    reported_prior_share: Counter = Counter()
    reported_prior_worlds: Counter = Counter()
    opponent_visit_share: Counter = Counter()
    opponent_prior_share: Counter = Counter()
    q_weight: Counter = Counter()
    q_weighted: Counter = Counter()
    worlds_without_priors = 0
    arms_absent = 0
    arms_misaligned = 0
    for record in world_runs:
        report = record["report"]
        side_key = record["side_key"]
        acting_side_one = side_key == "side_one"
        entries = report.get(side_key) or []
        total = max(sum(entry["visits"] for entry in entries), 1)
        for entry in entries:
            choice = entry["move"]
            share = entry["visits"] / total
            visit_share[choice] += share
            # THE FRAME FLIP. `stats_to_json` prints `MoveStats::mean()` raw for
            # both seats, and `finalize` accumulates the side-ONE-absolute
            # expectation into both stat vectors (side two's virtual loss is
            # replaced with `expectation - 1.0`, netting the same sum) -- the
            # reflection lives in `puct`, at selection time, not in storage. So a
            # p2 decision's arms come out in the opponent's frame, and a Q gap
            # pooled across seats without this flip would average a win
            # probability against a loss probability.
            q_acting = entry["q"] if acting_side_one else 1.0 - entry["q"]
            q_weight[choice] += share
            q_weighted[choice] += share * q_acting
        arm_priors = [entry.get("prior") for entry in entries]
        if entries and not any(prior is None for prior in arm_priors):
            # Native arms are visit-sorted. Prior normalization must not depend
            # on that order or the interpreter's builtin float-sum algorithm.
            reported_total = math.fsum(arm_priors) or 1.0
            for entry, prior in zip(entries, arm_priors):
                choice = entry["move"]
                reported_prior_share[choice] += prior / reported_total
                reported_prior_worlds[choice] += 1
        opponent_entries = report.get(
            "side_two" if acting_side_one else "side_one"
        ) or []
        opponent_total = max(sum(entry["visits"] for entry in opponent_entries), 1)
        for entry in opponent_entries:
            opponent_visit_share[entry["move"]] += entry["visits"] / opponent_total
        root_priors = report.get("root_priors")
        if root_priors is None:
            worlds_without_priors += 1
            continue
        if any(prior is None for prior in arm_priors):
            arms_absent += 1
            continue
        if sorted(f"{prior:.6f}" for prior in arm_priors) != sorted(
            f"{prior:.6f}" for prior in root_priors
        ):
            # Values that do not answer to the authority. Defensive -- the crate
            # writes both off one vector -- but pairing them anyway would file one
            # arm's prior under another arm's name, which is a WRONG argmax rather
            # than a missing one.
            arms_misaligned += 1
            continue
        prior_total = math.fsum(arm_priors) or 1.0
        for entry, prior in zip(entries, arm_priors):
            prior_share[entry["move"]] += prior / prior_total
        if len(opponent_entries) >= 2:
            opponent_arm_priors = [entry.get("prior") for entry in opponent_entries]
            if not any(prior is None for prior in opponent_arm_priors) and (
                len(set(f"{prior:.6f}" for prior in opponent_arm_priors)) > 1
            ):
                opponent_prior_total = math.fsum(opponent_arm_priors) or 1.0
                for entry, prior in zip(opponent_entries, opponent_arm_priors):
                    opponent_prior_share[entry["move"]] += prior / opponent_prior_total
    # PRECEDENCE, from "the instrument is not installed" outwards to "this
    # decision resisted measurement". A stale image reports `prior_arms_absent`
    # on every decision, and that diagnosis must not hide behind a partial-worlds
    # count that is only its symptom.
    prior_cause: Optional[str] = None
    if arms_absent:
        prior_cause = _OVERRIDE_UNMEASURED_ARMS_ABSENT
    elif arms_misaligned:
        prior_cause = _OVERRIDE_UNMEASURED_ARMS_MISALIGNED
    elif worlds_without_priors and worlds_without_priors == len(world_runs):
        prior_cause = _OVERRIDE_UNMEASURED_NO_PRIORS
    elif worlds_without_priors:
        prior_cause = _OVERRIDE_UNMEASURED_PARTIAL_WORLDS
    elif not prior_share:
        # No worlds at all, or arms with no prior mass. Named rather than left to
        # produce an empty argmax.
        prior_cause = _OVERRIDE_UNMEASURED_NO_PRIORS
    return _RootArmAggregate(
        visit_share=visit_share,
        arm_q={
            choice: q_weighted[choice] / weight
            for choice, weight in q_weight.items()
            if weight > 0.0
        },
        prior_share=Counter() if prior_cause is not None else prior_share,
        reported_prior_share=reported_prior_share,
        reported_prior_worlds=reported_prior_worlds,
        opponent_visit_share=opponent_visit_share,
        opponent_prior_share=opponent_prior_share,
        prior_cause=prior_cause,
    )


def _validated_branch_prior_unmapped_action_witness(value: Any) -> dict[str, dict[str, int]]:
    """Validate the public-free shape witness for an `unmapped_action` fallback.

    The witness identifies only which engine option kind lacked a policy-slot
    correspondence. It intentionally carries no private state, policy score,
    move name, or branch identity.
    """

    if not isinstance(value, Mapping) or set(value) != {"acting", "opponent"}:
        raise EngineSearchWitnessError(
            "branch_prior_fallback_ledger_invalid: unmapped-action witness must name "
            "acting and opponent seats"
        )
    normalized: dict[str, dict[str, int]] = {}
    for seat in ("acting", "opponent"):
        row = value[seat]
        base_fields = {
            "nodes",
            "move_arms",
            "switch_arms",
            "none_arms",
        }
        move_surface_fields = {
            "move_arms_engine_missing",
            "move_arms_present_but_illegal",
            "move_arms_order_unavailable",
            "move_arms_unexplained",
        }
        if not isinstance(row, Mapping) or set(row) not in (
            base_fields,
            base_fields | move_surface_fields,
        ):
            raise EngineSearchWitnessError(
                "branch_prior_fallback_ledger_invalid: unmapped-action witness row "
                "has an unexpected shape"
            )
        normalized_row = {name: row[name] for name in sorted(row)}
        if any(type(count) is not int or count < 0 for count in normalized_row.values()):
            raise EngineSearchWitnessError(
                "branch_prior_fallback_ledger_invalid: unmapped-action witness counts "
                "must be non-negative integers"
            )
        missing_arms = (
            normalized_row["move_arms"]
            + normalized_row["switch_arms"]
            + normalized_row["none_arms"]
        )
        if (normalized_row["nodes"] == 0) != (missing_arms == 0) or missing_arms < normalized_row[
            "nodes"
        ]:
            raise EngineSearchWitnessError(
                "branch_prior_fallback_ledger_invalid: unmapped-action witness does "
                "not conserve nodes and missing arms"
            )
        if move_surface_fields <= normalized_row.keys() and normalized_row["move_arms"] != sum(
            normalized_row[name] for name in move_surface_fields
        ):
            raise EngineSearchWitnessError(
                "branch_prior_fallback_ledger_invalid: move-surface witness does not "
                "conserve unmapped move arms"
            )
        normalized[seat] = normalized_row
    return normalized


def _branch_prior_unmapped_action_witness_nodes(
    witness: Mapping[str, Mapping[str, int]],
) -> int:
    return sum(witness[seat]["nodes"] for seat in ("acting", "opponent"))


def _sum_branch_prior_unmapped_action_witnesses(
    witnesses: Sequence[Mapping[str, Mapping[str, int]]],
) -> dict[str, dict[str, int]]:
    move_surface_fields = {
        "move_arms_engine_missing",
        "move_arms_present_but_illegal",
        "move_arms_order_unavailable",
        "move_arms_unexplained",
    }
    detailed = [
        move_surface_fields <= witness[seat].keys()
        for witness in witnesses
        for seat in ("acting", "opponent")
    ]
    if any(detailed) and not all(detailed):
        raise EngineSearchWitnessError(
            "branch_prior_fallback_ledger_invalid: unmapped-action witness detail "
            "schema differs across native invocations"
        )
    fields = (
        "nodes",
        "move_arms",
        *(tuple(sorted(move_surface_fields)) if all(detailed) else ()),
        "switch_arms",
        "none_arms",
    )
    total = {
        seat: {name: 0 for name in fields}
        for seat in ("acting", "opponent")
    }
    for witness in witnesses:
        for seat, row in witness.items():
            for name, count in row.items():
                total[seat][name] += count
    return total


def _decision_branch_prior_fallback_ledger(
    native_events: Sequence[Mapping[str, Any]],
    *,
    belief_worlds: int,
) -> dict[str, Any]:
    """Project native interior-prior failures onto one completed decision.

    A collapsed duplicate group is one native tree with a multiplicity-scaled
    budget, while a full-budget replay is another completed native tree even
    though it supersedes the final belief record.  The caller records each
    completed invocation as it is absorbed, so this projection preserves both:
    one event per tree actually run, never one per report alias and never
    dropping a stopped prefix that was later replayed.

    The payload is intentionally limited to protocol counters and multiplicity;
    it is safe to carry beside a selected public decision later without exposing
    a private state or a model input.
    """

    reason_counts = {reason: 0 for reason in sorted(BRANCH_PRIOR_FALLBACK_REASON_VALUES)}
    unclassified = 0
    events: list[dict[str, Any]] = []
    for event in native_events:
        invocation = event.get("native_invocation")
        if type(invocation) is not int or invocation < 1:
            raise EngineSearchWitnessError(
                "branch_prior_fallback_invocation_missing: completed native invocation "
                "has no decision-ledger identity"
            )
        branch_fallbacks = event.get("branch_prior_fallbacks")
        if type(branch_fallbacks) is not int or branch_fallbacks < 0:
            raise EngineSearchWitnessError(
                "branch_prior_fallback_ledger_invalid: native branch fallback count "
                "is not a non-negative integer"
            )
        reasons = event.get("reason_counts")
        if reasons is None:
            # The split root/branch report predates the classified reason
            # protocol. Preserve its observed total without manufacturing a
            # cause, and make the missing classification explicit to readers.
            unclassified += branch_fallbacks
            event_reasons = None
        else:
            if not isinstance(reasons, Mapping) or set(reasons) != BRANCH_PRIOR_FALLBACK_REASON_VALUES:
                raise EngineSearchWitnessError(
                    "branch_prior_fallback_ledger_invalid: native reason vocabulary is incomplete"
                )
            event_reasons = {reason: int(reasons[reason]) for reason in sorted(reasons)}
            if (
                any(count < 0 for count in event_reasons.values())
                or sum(event_reasons.values()) != branch_fallbacks
            ):
                raise EngineSearchWitnessError(
                    "branch_prior_fallback_ledger_invalid: event reasons do not sum to "
                    "the native branch fallback count"
                )
            for reason, count in event_reasons.items():
                reason_counts[reason] += count
        witness = event.get("unmapped_action_witness")
        if witness is not None:
            witness = _validated_branch_prior_unmapped_action_witness(witness)
            if event_reasons is None:
                raise EngineSearchWitnessError(
                    "branch_prior_fallback_ledger_invalid: an unmapped-action witness "
                    "requires classified native fallback reasons"
                )
            if _branch_prior_unmapped_action_witness_nodes(witness) != event_reasons[
                "unmapped_action"
            ]:
                raise EngineSearchWitnessError(
                    "branch_prior_fallback_ledger_invalid: unmapped-action witness nodes "
                    "do not equal the classified native fallback count"
                )
        events.append(
            {
                "native_invocation": invocation,
                "belief_records": event.get("belief_records"),
                "collapse_multiplicity": event.get("collapse_multiplicity"),
                "branch_prior_fallbacks": branch_fallbacks,
                "reason_counts": event_reasons,
                **({"unmapped_action_witness": witness} if witness is not None else {}),
            }
        )
    if len({event["native_invocation"] for event in events}) != len(events):
        raise EngineSearchWitnessError(
            "branch_prior_fallback_ledger_invalid: native invocation identity repeated"
        )
    witnesses = [event.get("unmapped_action_witness") for event in events]
    aggregate_witness = (
        None
        if any(witness is None for witness in witnesses)
        else _sum_branch_prior_unmapped_action_witnesses(witnesses)
    )
    return {
        "schema_version": "pokezero.engine-mcts.branch-prior-fallbacks.v1",
        "native_invocations": len(events),
        "belief_worlds": belief_worlds,
        "branch_prior_fallbacks": sum(reason_counts.values()) + unclassified,
        "reason_counts": reason_counts,
        "unclassified_branch_prior_fallbacks": unclassified,
        "reason_ledger_complete": unclassified == 0,
        **({"unmapped_action_witness": aggregate_witness} if aggregate_witness is not None else {}),
        "events": events,
    }


def _root_selector_shadow(
    context: PolicyContext,
    arms: _RootArmAggregate,
    aggregated: Mapping[str, float],
    search_action_index: int,
    *,
    worlds: int,
    vocabulary: "_ChoiceVocabulary | None",
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Read a one-world Q-max recommendation from the tree already completed.

    This deliberately does *not* call ``_map_choices``.  That method is allowed
    to charge production fallback telemetry; a shadow that changes a counter it
    is supposed to observe is not observational.  The caller has already mapped
    the played visit-max action, and this helper maps candidate displays through
    the same pure vocabulary translation only.

    The configuration fence is the authority for one world, fixed work, and
    early-stop disabled.  Still derive every value from the received report: a
    test or stale integration that hands this helper an absent, unvisited, or
    unmappable root arm must yield an explicit unmeasured cause rather than a
    Q-max answer computed over a convenient subset.
    """
    if vocabulary is None:
        return None, "no_action_candidates"
    visit_choice = _leading_choice(aggregated)
    if visit_choice is None:
        return None, "no_visited_root_arm"
    visit_action = vocabulary.action_index(visit_choice)
    if visit_action is None:
        return None, "visit_choice_unmapped"
    if visit_action != search_action_index:
        # With all visited arms mapping below, production's visit-max choice
        # must identify the same request action.  A mismatch would mean this
        # report has crossed an engine/request vocabulary seam; comparing its Q
        # values to the played action would be a false selector disagreement.
        return None, "visit_choice_mapping_mismatch"

    candidates: list[tuple[float, float, int, int, str]] = []
    for encounter_order, (choice, visit_share) in enumerate(arms.visit_share.items()):
        if visit_share <= 0.0:
            continue
        q = arms.arm_q.get(choice)
        if q is None or not math.isfinite(q):
            return None, "visited_arm_q_missing"
        action_index = vocabulary.action_index(choice)
        if action_index is None:
            return None, "visited_arm_unmapped"
        # The three terms are the predeclared selector order: acting-seat Q,
        # then completed visits, then the request's stable existing order.  The
        # final encounter order only resolves aliases that map to one request
        # action; it cannot change a user-visible action choice.
        candidates.append((q, visit_share, action_index, encounter_order, choice))
    if not candidates:
        return None, "no_visited_root_arm"

    q, q_visit_share, q_action, _encounter_order, q_choice = min(
        candidates,
        key=lambda item: (-item[0], -item[1], item[2], item[3]),
    )
    denominator = max(worlds, 1)
    visit_share = float(aggregated[visit_choice]) / denominator
    return {
        "basis": "one_world_full_budget",
        "visit_choice": visit_choice,
        "visit_action": visit_action,
        "visit_share": visit_share,
        "q_choice": q_choice,
        "q_action": q_action,
        "q": q,
        "q_visit_share": q_visit_share / denominator,
        "q_is_lower_visit": q_visit_share < arms.visit_share[visit_choice],
        "disagrees": q_action != search_action_index,
    }, None


@dataclass(frozen=True)
class _ChoiceVocabulary:
    """One decision's request action space, keyed by the engine's display names.

    Built once per decision by `EngineMctsPolicy._choice_vocabulary`; `action_index`
    is PURE, so a caller that is only measuring (the override telemetry) can
    translate a display without moving a counter that a stop condition reads.
    """

    move_index_by_id: dict[str, int]
    hidden_power_index: Optional[int]
    switch_index_by_species: dict[str, int]
    switch_index_by_canonical: dict[str, int]
    forced_struggle_index: Optional[int]
    # Recorded for `_classify_unmapped`, which has to tell "the engine proposed a
    # move and NO move was legal" from "a DIFFERENT move was legal".
    any_legal_move: bool
    any_legal_switch: bool

    def action_index(self, choice: str) -> Optional[int]:
        """The request action index an engine display names, or None."""
        index: Optional[int] = None
        if choice.startswith("switch "):
            species = normalize_id(choice[len("switch "):])
            index = self.switch_index_by_species.get(species)
            if index is None:
                index = self.switch_index_by_canonical.get(
                    canonical_gen3_randbat_species_id(species)
                )
        else:
            move_id = normalize_id(choice)
            index = self.move_index_by_id.get(move_id)
            if index is None and move_id.startswith("hiddenpower"):
                # Engine ids are typed+BP; the request reports plain "hiddenpower".
                index = self.hidden_power_index
            if index is None and move_id in _ENGINE_FORCED_NO_MOVE_IDS:
                # The crate displays MoveChoice::None as "No Move" for a slot the engine has
                # locked -- a recharge turn is the case that reaches here. Showdown's request
                # for that turn offers exactly one candidate, and it is named `recharge`, so
                # the two vocabularies describe the same forced action under different names
                # and the lookup above misses.
                #
                # `depth_tactics_probe.py` already carried this translation ("No Move" ->
                # "none"); `_map_choices` never got it, so before this the decision fell to
                # `_fallback(..., "choices_unmapped")` -- a counter this file states at
                # :673-675 must be zero independently of the fallback rate, and with the cause
                # mislabelled `all_unmapped_legality_mismatch`. It only became reachable once
                # `_recharging_slots` went symmetric and these worlds started building at all.
                index = self.move_index_by_id.get(_RECHARGE_REQUEST_MOVE_ID)
                if index is None:
                    # SECOND vocabulary gap behind the SAME engine token: Struggle. The engine
                    # has no Struggle arm to enumerate -- `MoveChoice` is Move/Switch/None and
                    # gen3 `get_all_options` never synthesizes one -- so when
                    # `add_available_moves` adds nothing (every slot at 0 PP or disabled) and
                    # `add_switches` adds nothing (no live bench, or trapped), the terminal
                    # `if options.len() == 0 { push(MoveChoice::None) }` guard fires and the
                    # crate renders "No Move". Showdown, at the same state, substitutes the
                    # Struggle pseudo-move (`sim/pokemon.ts` `getMoveRequestData`: `else if
                    # (!moves.length) moves = [{ move: 'Struggle', id: 'struggle' }]`). One
                    # forced action, two names -- the recharge case one paragraph up, again.
                    #
                    # `forced_struggle_index`, NOT a bare `move_index_by_id.get("struggle")`:
                    # the admission test above is what distinguishes the SUBSTITUTED
                    # pseudo-move from a real Struggle move slot, and what keeps the
                    # engine-vs-request switch disagreement countable. Read it there.
                    #
                    # Recharge FIRST and Struggle only as the fallthrough, but the order is
                    # documentation, not disambiguation: the two can never both be offered.
                    # `getMoveRequestData` reaches the Struggle substitution ONLY when
                    # `getMoves` returned an EMPTY list, and a `recharge` lock makes `getMoves`
                    # return the one-element `[{Recharge}]` -- non-empty, so the substitution
                    # is unreachable on a recharge turn. Offering NEITHER is the ordinary turn,
                    # and there both lookups miss and the choice stays unmapped, which is
                    # correct: "No Move" against a request with real moves is a genuine
                    # engine/request disagreement, not a naming one.
                    index = self.forced_struggle_index
        return index


class EngineMctsPolicy:
    """ContextAwarePolicy running poke-engine MCTS over belief-sampled worlds."""

    # Declares the requirement the FoulPlay bridge gates on. Engine search
    # cannot run without a materialized public state; without this the bridge
    # passes None and every decision degrades to uniform-legal fallback.
    requires_public_materialization_state = True

    #: CLASS-LEVEL DEFAULT, load-bearing. `tests/test_engine_search.py::_policy()`
    #: builds this class through `object.__new__` to enter `_search_model`
    #: directly, so `__init__` never runs and an instance attribute alone leaves
    #: the construction loop raising `AttributeError` on a purely observational
    #: hook. Measured: the full tree caught exactly that in
    #: `WorldAbortRateTests.test_the_increment_is_reached_on_the_model_path_the_
    #: campaign_runs`. An instrument that crashes the search it was only supposed
    #: to watch is worse than no instrument.
    _world_observer: Any | None = None
    _world_attempt_observer: Any | None = None

    def _remember_capture_world(self, world, state):
        if current():
            self._capture_world_origins[id(world)] = capture_snapshot({
                **current().fields, "world_spec":world.spec, "engine_state":state.to_string()})

    def _bind_capture_world(self, world, state):
        if current():
            origin = getattr(self, "_capture_world_origins", {}).get(id(world))
            if origin is None:
                raise ValueError("scientific world lacks its construction-time capture origin")
            current().update(**origin)

    def __init__(
        self,
        *,
        dex: ShowdownDex,
        set_source: Any,
        config: EngineMctsConfig | None = None,
        module: Any | None = None,
        policy_id: str = "engine-mcts",
        fixed_override: Any | None = None,
        annotation_source: Any | None = None,
        world_observer: Any | None = None,
        scientific_capture: bool = False,
    ) -> None:
        # The search crate runs only on the set source it was built for (search_world): refuse a declared one by name,
        # before anything is loaded.
        require_undeclared_source('engine_search.EngineMctsPolicy', set_source=set_source)
        if scientific_capture:
            self._quarantine = configured_quarantine(required=True)
            self._capture_admission = require_capture_admission(
                os.environ.get("POKEZERO_CAPTURE_ADMISSION"), build=self._quarantine.build,
                scientific_path="engine-mcts", capture_directory=self._quarantine.directory)
        if module is None:
            import poke_engine as module  # noqa: PLC0415 — optional native dependency

        self.policy_id = policy_id
        # Test/scenario hook: bypass belief sampling and use this override as
        # every world (custom-game sweeps where the catalog cannot sample).
        self._fixed_override = fixed_override
        # Ladder scratch state, owned by `_search_ladder` and read by
        # `_search_model`. Instance attributes rather than parameters so
        # `_search_model`'s signature -- which several tests and the fallback
        # taxonomy key on -- does not move.
        # Ladder scratch state, owned by `_search_ladder` and read by
        # `_search_model`. ALL of it declared here rather than relying on getattr
        # defaults -- review found the comment claiming that while three of the
        # five were missing.
        self._ladder_depth_override: int | None = None
        self._ladder_sims_override: int | None = None
        self._ladder_saturated = False
        self._ladder_worlds_agree = True
        #: Per-rung staging for override ADDRESSES. `None` means "no ladder running",
        #: which is the state every non-model path and every direct `_search_model`
        #: caller sees, so those commit straight through the cap as they always did.
        self._ladder_pending_addresses: Optional[list[dict[str, Any]]] = None
        #: PER-BATTLE adaptive state. The budget ladder walks across TURNS, not within
        #: one decision: every decision spends exactly `search_sims` sim-equivalents at
        #: the current allocation, and the allocation for the NEXT turn is chosen from
        #: what this turn actually did. Keyed on `battle_id` and reset when it changes,
        #: so the reset is correct whether the bridge builds one policy per battle or
        #: reuses one across a whole shard.
        self._ladder_battle: Optional[str] = None
        self._ladder_worlds: Optional[int] = None
        self._ladder_depth: Optional[int] = None
        #: worlds count -> the deepest depth observed to SATURATE at that count. Latched
        #: on a failed probe and cleared when worlds drops, because dropping a world is
        #: the only thing that changes sims-per-world and therefore the only thing that
        #: can change the answer. Without the latch the state machine either parks one
        #: depth PAST the ceiling (up-only) or oscillates D <-> D+1 forever (both-ways),
        #: and in the oscillating case half of all turns run the thin tree the whole
        #: saturation rule exists to avoid.
        self._ladder_depth_ceiling: dict[int, int] = {}
        #: True when the CURRENT turn is a speculative probe of depth+1, so a failure
        #: can be attributed and charged rather than silently reverted.
        self._ladder_probing: bool = False
        # Measurement hook (fallback burndown plan 4 §3, direction 2): called
        # once per SUCCESSFULLY CONSTRUCTED world with the exact
        # `(context, EngineWorld, poke_engine.State)` triple search is about to
        # receive, so an oracle can project that world back into public protocol
        # facts and compare it with the observed log.
        #
        # A HOOK RATHER THAN A RE-SAMPLE, deliberately. A probe that re-sampled
        # its own worlds would be measuring a different draw than the one
        # searched, which is report 4 §4.2's failure shape ("the harness reported
        # success while measuring one thing twice") wearing a new badge. `None`
        # by default: production constructs this policy without it and the call
        # site is a single `is not None` test.
        self._world_observer = world_observer
        # Tier-2 overlay source (EnvTier2AnnotationSource protocol): when the
        # env runs with active Tier-2 trackers, the live fold must carry the
        # trackers' conclusions or every fold-derived annotated surface at
        # search leaves diverges from what the env encodes. None ⇒ the fold
        # stays unannotated (correct for tracker-inactive envs only).
        self._annotation_source = annotation_source
        self._dex = dex
        self._set_source = set_source
        # The simulator revision the current decision's world declares (search_world.context_revision).
        self._world_revision = None
        self._config = config or EngineMctsConfig()
        if self._config.record_training_targets:
            require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=getattr(self, '_world_revision', None), set_source=getattr(self, '_set_source', None))
            import pokezero_search
            require_training_target_capability(pokezero_search)
        self._module = module
        self.stats = EngineMctsStats()
        self._world_failures_before: dict[str, int] = {}
        # Live incremental root fold, per (battle, seat): the ledger's "live
        # root fold export". transitions_fold.FoldState from initial() at
        # battle start, advanced over exactly the new public lines at every
        # decision (_advance_live_fold) — never a whole-log refold.
        self._live_folds: dict[tuple[str, str], Any] = {}
        self._fold_consumed: dict[tuple[str, str], int] = {}
        self._fold_broken: set[tuple[str, str]] = set()
        # Every Tier-2 conclusion already applied to this (battle, seat) fold, kept
        # after FoldState._prune_annotations drops it. The annotation SOURCE is
        # cumulative from battle start while the fold's annotation map is a WINDOW;
        # without this record the adapter cannot tell an already-applied conclusion
        # the fold has since pruned from one that is arriving late.
        self._fold_annotations_seen: dict[tuple[str, str], dict[int, tuple]] = {}
        self._tables_json: str | None = None
        self._model_config: Any | None = None
        self._native_model: Any | None = None
        # Additional immutable handles used only by the opt-in fixed-work
        # dispatcher. Separate handles avoid assuming one libtorch module is
        # safe to enter concurrently merely because it is inference-only.
        self._native_model_world_workers: tuple[Any, ...] | None = None
        self._policy_opponent_model: Any | None = None
        self._policy_opponent_result: Any | None = None
        self._policy_opponent_inference_lock = Lock()
        if self._config.leaf_eval == "model":
            from pathlib import Path  # noqa: PLC0415 — model-mode-only dependency

            from .neural_policy import (  # noqa: PLC0415
                load_transformer_checkpoint_payload,
                parse_transformer_model_config,
            )

            model_path = Path(str(self._config.model_path))
            if not model_path.exists():
                raise ValueError(f"model artifact not found: {model_path}")
            checkpoint_path = Path(str(self._config.checkpoint_path))
            if not checkpoint_path.exists():
                raise ValueError(f"source checkpoint not found: {checkpoint_path}")
            tables_path = Path(str(self._config.tables_path))
            if not tables_path.exists():
                raise ValueError(f"encoder tables not found: {tables_path}")
            # ONE load serves both the model config and the calibration fence. This is the
            # model-leaf branch (`leaf_eval == "model"`) of `EngineMctsPolicy.__init__`, which
            # is exactly the path the fence governs; putting it here rather than in
            # `EngineMctsConfig.__post_init__` means no checkpoint is read while merely
            # constructing a config, and it fires before any search runs. The previous revision
            # of this fence defined the helper and never called it: dead code that reported a
            # guarded seam. `weights_only=True` is sufficient because the transform is
            # persisted as a plain dict of primitives.
            payload = load_transformer_checkpoint_payload(checkpoint_path)
            _fence_calibration_seam(payload, f"checkpoint {checkpoint_path}")
            self._model_config = parse_transformer_model_config(payload)
            self._tables_json = _latch_encoder_tables_to_model_config(
                tables_path.read_text(encoding="utf-8"), self._model_config
            )
            if self._config.policy_opponent:
                from .neural_policy import FreshValueHeadWarning, load_transformer_checkpoint
                with warnings.catch_warnings():
                    warnings.simplefilter("error", FreshValueHeadWarning)
                    model, result = load_transformer_checkpoint(
                        checkpoint_path, map_location=self._config.model_device
                    )
                if result.model_config != self._model_config:
                    raise ValueError("policy opponent checkpoint changed during initialization")
                expected = result.belief_set_source_hash
                actual = getattr(getattr(set_source, "metadata", None), "source_hash", None)
                if expected is None or actual != expected:
                    raise ValueError("policy opponent requires the checkpoint-bound belief source")
                model.eval()
                self._policy_opponent_model, self._policy_opponent_result = model, result

    def reset(self) -> None:
        """Clear state that belongs to one played battle, preserving telemetry and artifacts.

        ``RolloutDriver`` may reuse one policy instance for several games.  The
        incremental public fold and adaptive ladder both key their state by battle
        identity, but a new driver game can legitimately reuse that identity.  A
        reset must therefore clear the prior game's state rather than relying on a
        changed ``battle_id`` to evict it.  In particular, retaining
        ``_fold_consumed`` would make a fresh public event stream look like a
        rewind.

        Search statistics, model weights, encoder tables, and configuration are
        intentionally retained: they are process-lifetime state and the evaluator
        records per-game telemetry as deltas from those cumulative counters.
        """

        # Scratch state owned by one ladder decision/battle.
        self._ladder_depth_override = None
        self._ladder_sims_override = None
        self._ladder_saturated = False
        self._ladder_worlds_agree = True
        self._ladder_pending_addresses = None
        self._ladder_battle = None
        self._ladder_worlds = None
        self._ladder_depth = None
        self._ladder_depth_ceiling.clear()
        self._ladder_probing = False

        # State derived from this game's public stream.  Do not clear ``stats``:
        # callers intentionally use it as cumulative process telemetry.
        self._world_failures_before.clear()
        self._live_folds.clear()
        self._fold_consumed.clear()
        self._fold_broken.clear()
        self._fold_annotations_seen.clear()

    # Policy protocol (context-free path): uniform legal. Only reached if the
    # rollout driver cannot supply a context, which the bench never does.
    def select_action(self, observation, *, rng: random.Random) -> PolicyDecision:
        if self._config.policy_opponent:
            raise EngineSearchFallbackError("policy opponent requires a complete public context")
        legal = legal_action_indices(observation.legal_action_mask)
        return PolicyDecision(action_index=rng.choice(legal), policy_id=self.policy_id)

    @captured_decision
    def select_action_with_context(
        self, context: PolicyContext, *, rng: random.Random
    ) -> PolicyDecision:
        # The search crate runs only on the world it was built for (search_world): refuse a declared one by name.
        self._world_revision = context_revision(context)
        require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=self._world_revision,
                           set_source=getattr(self, '_set_source', None))
        started = time.perf_counter()
        completed = False
        try:
            decision = self._search(context, rng=rng)
            completed = True
        finally:
            # A refused experimental decision still spent wall time.
            if completed or self._config.policy_opponent:
                self.stats.decisions += 1
                self.stats.decision_wall_seconds += time.perf_counter() - started
        if self._config.policy_opponent:
            decision = replace(decision,
                metadata={**dict(decision.metadata or {}),
                          "policy_opponent_decision_elapsed_ms": (time.perf_counter() - started) * 1000.0},
            )
        return decision

    def warm_model_runtime(self) -> None:
        """Load the model runtime before an offline timing cell starts.

        This is deliberately a narrow public hook for the MCTS timing lattice.
        A timed decision should measure one completed policy decision, not the
        one-time TorchScript module load for the first decision in a cell.  An
        opt-in fixed-work world dispatcher owns one independent native model per
        worker, so warming only its primary handle would hide the remaining
        loads in the first measured parallel decision.
        Calling it on a non-model configuration is a harness error rather than
        an invitation to time a different search path.
        """
        if self._config.leaf_eval != "model":
            raise ValueError("warm_model_runtime requires leaf_eval='model'.")
        self._native_handles_for_model_world_workers()

    def warm_public_prefix_for_replay(
        self,
        *,
        battle_id: str,
        player_id: str,
        decision_round_index: int,
        public_materialization_state: Any,
    ) -> None:
        """Build this replayed prefix's incremental fold outside a timed cell.

        The timing corpus reconstructs the public protocol prefix for each
        decision. That reconstruction and its first fold advance are setup,
        not decision work. Clear this seat's fold cache first so a reused
        policy cannot accidentally inherit an unrelated record with the same
        corpus battle id; the following timed selection sees the already-warm
        fold and advances zero lines.
        """
        if self._config.leaf_eval != "model":
            raise ValueError("warm_public_prefix_for_replay requires leaf_eval='model'.")
        # The fold advance does not consult an observation: accepting just its
        # public inputs lets the timing harness include the actual request
        # observation/action-map construction in the measured decision span.
        # Avoiding a dummy PokeZeroObservation here keeps that boundary honest.
        from types import SimpleNamespace  # noqa: PLC0415 — timing-only adapter

        context = SimpleNamespace(
            battle_id=str(battle_id),
            player_id=str(player_id),
            decision_round_index=int(decision_round_index),
            public_materialization_state=public_materialization_state,
        )
        key = (str(context.battle_id), context.player_id)
        self._live_folds.pop(key, None)
        self._fold_consumed.pop(key, None)
        self._fold_broken.discard(key)
        self._fold_annotations_seen.pop(key, None)
        if self._advance_live_fold(context) is None:
            raise EngineSearchFallbackError("timing replay could not warm the public fold")

    # -----------------------------------------------------------------------------------------

    def _notify_world_observer(
        self, context: PolicyContext, world: EngineWorld, state: Any
    ) -> None:
        """Hand one constructed world to the measurement hook, if any.

        A NAMED METHOD, not an inline `if`, so that deleting it is a mutation a
        battery can kill. Report 4 §4.4's third failure mode is a mutant that
        dies of the wrong cause; its mirror is a mutant that cannot be applied at
        all, and an inline guard buried in a 140-line method is the shape that
        survives. Direction 1's independent review found exactly this: mutant M20
        deleted an inline gate and survived the whole suite until the gate was
        extracted.

        Never allowed to break a search. An observer is telemetry; a raising one
        must not turn a measured run into a crashed one, and it must not silently
        change which worlds get searched either -- so the exception is swallowed
        HERE, after the world is already appended.
        """

        observer = self._world_observer
        if observer is None:
            return
        try:
            observer(context, world, state)
        except Exception as error:  # noqa: BLE001 — telemetry never breaks a run
            warnings.warn(
                f"world_observer raised: {type(error).__name__}: {error}",
                EngineSearchFallbackWarning,
                stacklevel=3,
            )

    def _notify_world_attempt_observer(self, context, ordinal, override) -> None:
        """Observe the actual draw without changing construction acceptance.

        Consumers must reconcile missing callbacks with production attempt
        counters. A draw is not proof that its world reached native search.
        """
        observer = self._world_attempt_observer
        if observer is not None:
            try:
                observer(context, ordinal, override)
            except Exception as error:  # noqa: BLE001 — telemetry never changes acceptance
                warnings.warn(f"world_attempt_observer raised: {type(error).__name__}",
                    EngineSearchFallbackWarning, stacklevel=3)

    def _search(self, context: PolicyContext, *, rng: random.Random) -> PolicyDecision:
        self._world_failures_before = dict(self.stats.world_failure_reasons)
        # This is the OUTER clock for a model decision: fold advancement, belief
        # construction, native batches, aggregation and action mapping all share
        # one deadline. Native receives only the remaining duration because its
        # monotonic clock cannot be meaningfully compared with Python's.
        decision_deadline: float | None = None
        if self._config.model_decision_time_ms is not None:
            self.stats.model_time_budget_decisions += 1
            decision_deadline = time.perf_counter() + (
                self._config.model_decision_time_ms / 1000.0
            )
        if context.public_materialization_state is None:
            return self._fallback(context, rng, "no_public_state")
        # Live root fold: advanced at EVERY decision boundary (model mode and
        # cross-check debugging) so the fold state is current whichever
        # decisions end up searched.
        live_fold = None
        if self._config.leaf_eval == "model" or self._config.fold_cross_check:
            live_fold = self._advance_live_fold(context)
            if live_fold is None and self._config.leaf_eval == "model":
                return self._fallback(context, rng, "live_fold_broken")
        blocked_slots, encored_moves, removed_item_species, current_item_overrides, transformed_slots = (
            self._public_effect_signals(context)
        )
        if removed_item_species:
            self.stats.removed_item_decisions += 1
        if current_item_overrides:
            self.stats.item_override_decisions += 1
        recharging_slots = self._recharging_slots(context)
        truant_slots = self._truant_loaf_slots(context)

        worlds: list[tuple[EngineWorld, Any]] = []
        self._capture_world_origins = {}
        attempts_budget = self._config.worlds * self._config.sample_retry_factor
        attempts = 0
        while len(worlds) < self._config.worlds and attempts < attempts_budget:
            if decision_deadline is not None and time.perf_counter() >= decision_deadline:
                # Do not start a new materialization after the decision clock
                # has elapsed. A world already inside `world_battle_spec` is
                # allowed to finish; it has no partially-mutated shared state.
                break
            attempts += 1
            self.stats.worlds_attempted += 1
            if current():
                current().update(world_ordinal=attempts - 1, rng_state_before_draw=rng.getstate(),
                    player_teams={"availability":"unavailable","reason":"draw has not returned"},
                    world_spec={"availability":"unavailable","reason":"draw has not returned"},
                    engine_state={"availability":"unavailable","reason":"draw has not returned"},
                    instruction_list={"availability":"unavailable","reason":"no transition in this attempt"},
                    **{"world.construct":{"availability":"unavailable","reason":"this attempt has not entered construction"}})
            if self._fixed_override is not None:
                override, sample_failure = self._fixed_override, None
            else:
                override, sample_failure = _gen3_randbat_belief_start_override_result(
                    context=context,
                    set_source=self._set_source,
                    rng=rng,
                    witnessed_fallback=True,
                )
            self._notify_world_attempt_observer(context, attempts - 1, override)
            if override is None:
                record_refusal("belief", codes=["belief." + str(sample_failure or "unknown")])
                self.stats.world_failure_reasons[
                    f"belief_sample: {sample_failure or 'unknown'}"
                ] += 1
                if self._config.policy_opponent:
                    raise EngineSearchWitnessError(
                        f"policy opponent belief draw refused: {sample_failure or 'unknown'}"
                    )
                continue
            try:
                if current():
                    current().update(player_teams=dict(override.player_teams))
                world = world_battle_spec(
                    context.public_materialization_state,
                    override,
                    dex=self._dex,
                    approximate_sleep_turns=self._config.approximate_sleep_turns,
                    approximate_substitute_health=self._config.approximate_substitute_health,
                    approximate_partial_trap_turns=self._config.approximate_partial_trap_turns,
                    approximate_hidden_duration_volatiles=self._config.approximate_hidden_duration_volatiles,
                    blocked_slots=blocked_slots,
                    encored_moves=encored_moves,
                    removed_item_species=removed_item_species,
                    current_item_overrides=current_item_overrides,
                    recharging_slots=recharging_slots,
                    truant_slots=truant_slots,
                    transformed_slots=transformed_slots,
                    rng=rng,
                )
                state = build_poke_engine_state(world.spec, module=self._module)
            except PokeEngineAttractUnsupportedError as error:
                # Upstream accepts ATTRACT but ignores its 50% Gen 3
                # immobilization. The adapter proves the local patch before it
                # permits a world; classify a missing patch as an attributed
                # fallback instead of silently searching an optimistic state.
                self.stats.world_failure_reasons["attract_patch_unavailable"] += 1
                if self._config.policy_opponent or self._config.record_joint_actions:
                    raise EngineSearchWitnessError("policy opponent Attract world refused") from error
                continue
            except PokeEngineMoveTrapUnsupportedError as error:
                # Same shape, newly reachable. `require_move_trap_support` has always guarded
                # the TRAPPED volatile, but until the move trap was routed into the payload no
                # production world ever carried one, so the raise had no live caller and would
                # have escaped `_search` as a hard crash on an unpatched wheel. Attribute it
                # like the Attract probe: an unpatched wheel drops TRAPPED silently and would
                # hand the trapped seat its switch options back, so declining is correct --
                # but declining is a fallback, not a crashed run.
                self.stats.world_failure_reasons["move_trap_patch_unavailable"] += 1
                if self._config.policy_opponent or self._config.record_joint_actions:
                    raise EngineSearchWitnessError("policy opponent move-trap world refused") from error
                continue
            except PokeEngineUnavailableError as error:
                # BACKSTOP for the whole capability-probe family, because the specific handler
                # above does NOT cover every raise from the branch it guards. `_build_side_spec`
                # calls `require_move_trap_support()` with no module, so it resolves the engine
                # through `require_poke_engine()`, which raises the BASE
                # `PokeEngineUnavailableError` when `probe_poke_engine()` is not ready -- an
                # importable but mis-built wheel missing a required `State` method, exactly the
                # case these buckets exist for. That is neither the subclass above nor an
                # `EngineWorldUnsupported`, so it escaped `_search` entirely.
                #
                # Not fixed by plumbing `self._module` into the gate instead: production
                # constructs `EngineMctsPolicy` with `module=None`, so `build_poke_engine_state`
                # resolves the same global module two lines below. The two paths already agree;
                # what was missing was a handler.
                #
                # Pre-existing, not introduced here -- `require_charge_state_support()` sits two
                # lines away with the identical shape and has been reachable since `solarbeam`
                # became a tracked volatile. Attributed by exception class so the ledger
                # distinguishes "no engine at all" from a specific missing patch rather than
                # folding both into one bucket.
                self.stats.world_failure_reasons[
                    f"engine_capability_unavailable: {type(error).__name__}"
                ] += 1
                if self._config.policy_opponent or self._config.record_joint_actions:
                    raise EngineSearchWitnessError("policy opponent engine world refused") from error
                continue
            except EngineWorldUnsupported as error:
                self.stats.world_failure_reasons[_world_failure_key(error)] += 1
                if self._config.policy_opponent or self._config.record_joint_actions:
                    raise EngineSearchWitnessError(f"policy opponent world construction refused: {error}") from error
                continue
            self._remember_capture_world(world, state)
            worlds.append((world, state))
            self._notify_world_observer(context, world, state)

        if not worlds:
            if decision_deadline is not None and time.perf_counter() >= decision_deadline:
                self.stats.model_time_budget_exhausted_decisions += 1
                self.stats.model_time_budget_overshoot_seconds += max(
                    0.0, time.perf_counter() - decision_deadline
                )
                return self._fallback(context, rng, "model_time_budget_no_completed_worlds")
            return self._fallback(context, rng, "no_worlds_constructed")

        # Counted HERE, at the single dispatch point, rather than at the append
        # above: this is exactly the list every search path is about to receive,
        # so neither denominator can drift from what `worlds_searched` counts no
        # matter which leaf_eval runs.
        self.stats.worlds_constructed += len(worlds)
        # And the SEARCH-attempt denominator, which starts equal to it. On every
        # non-ladder path it stays equal, so `world_search_abort_rate` reads exactly
        # as it always did; `_search_ladder` adds its extra rungs on top.
        self.stats.world_search_attempts += len(worlds)

        if self._config.leaf_eval == "model":
            return self._search_ladder(
                context, worlds, live_fold, rng, decision_deadline=decision_deadline
            )
        if self._config.leaf_eval == "hp_fraction_crate":
            return self._search_hp_fraction_crate(context, worlds, rng)
        if self._config.leaf_eval == "rollout_crate":
            return self._search_rollout_crate(context, worlds, rng)
        # THE ELSE-RAISE, and the attack it closes. A4's claim was that "a new
        # leaf-eval path is either unregistered and unreachable, or registered and
        # required to carry its own reached-depth accumulation". REGISTER-AND-STARVE
        # broke it, and the review that found it measured ZERO new failures: adding
        # `"anything": None` to `LEAF_EVAL_SEARCH_METHODS` makes the mode SELECTABLE
        # (`__post_init__` validates membership) and exempt from the instrumentation
        # guard (`DEPTH_INSTRUMENTED_SEARCH_METHODS` skips the `None`s), and this
        # dispatch had no final branch -- so the config was accepted, no dispatch
        # matched, and control fell into the block below. The leaves were then priced
        # by `hp_fraction` while every artifact recorded the new mode's NAME. That is
        # the same class as the false witness: a row whose provenance field names a
        # pricer that never ran.
        #
        # Scoped by VALUE, not by "is it in the registry": the fall-through block
        # below IS `hp_fraction`'s implementation and nothing else's, so the only
        # `leaf_eval` that may reach it is that one. A registry entry mapped to `None`
        # is a recorded decision NOT to instrument a path that exists; it is not a
        # licence to have no path at all.
        require_leaf_eval_dispatched(self._config.leaf_eval)

        aggregated: Counter = Counter()
        search_started = time.perf_counter()
        for world, state in worlds:
            self._bind_capture_world(world, state)
            result = self._module.monte_carlo_tree_search(
                state, self._config.search_time_ms, threads=self._config.threads
            )
            own_side = (
                result.side_one
                if world.slot_sides[context.player_id] == "side_one"
                else result.side_two
            )
            total = max(result.total_visits, 1)
            for entry in own_side:
                aggregated[entry.move_choice] += entry.visits / total
            self.stats.total_iterations += result.total_visits
            self.stats.worlds_searched += 1
        self.stats.search_wall_seconds += time.perf_counter() - search_started

        action_index = self._map_choices(context, aggregated)
        if action_index is None:
            return self._fallback(context, rng, "choices_unmapped")

        self.stats.searched_decisions += 1
        return PolicyDecision(
            action_index=action_index,
            policy_id=self.policy_id,
            metadata={
                "engine_mcts": {
                    "worlds_searched": len(worlds),
                    # Always equal to `worlds_searched` here -- this legacy path
                    # has no per-world abort, so its abort rate is structurally
                    # zero. Emitted anyway so every leaf_eval carries the same
                    # denominator and a consumer never has to special-case which
                    # path a shard came from.
                    "worlds_constructed": len(worlds),
                    "aggregated_choices": {
                        choice: round(weight, 4) for choice, weight in aggregated.most_common()
                    },
                }
            },
        )

    def _search_hp_fraction_crate(
        self,
        context: PolicyContext,
        worlds: list[tuple[EngineWorld, Any]],
        rng: random.Random,
    ) -> PolicyDecision:
        """Crate PUCT tree, handcrafted HP-fraction leaves, no learned model.

        The controlled twin of ``_search_model``: same belief worlds, same
        per-world visit-share aggregation, same choice mapping, same fallback
        taxonomy. The ONLY differences are inside the tree —

        - leaves are priced by ``HpFractionEval`` instead of a TorchScript
          forward, so no observation encode, no fold chaining, no priors;
        - the acting side's root priors stay uniform (``model_priors`` has no
          meaning without a model);
        - leaf pricing is inline (``LeafPrice::Ready``), so the driver is the
          sequential one. ``search_batch`` is therefore inert here — it is the
          batched driver's virtual-loss width, and the sequential driver is the
          b=1 limit of it (crate test ``b=1 ≡ sequential``).

        ``max_depth``/``search_sims``/``c_puct``/``deep_ko_split`` carry exactly
        the meanings they carry in model mode: the identical ``MultiPlyConfig``
        reaches the identical ``traverse``/``finalize``.
        """

        require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=getattr(self, '_world_revision', None), set_source=getattr(self, '_set_source', None))
        import pokezero_search  # noqa: PLC0415 — optional native dependency

        config = self._config
        aggregated: Counter[str] = Counter()
        depths_reached: list[int] = []
        worlds_searched_here = 0
        search_started = time.perf_counter()
        for world, state in worlds:
            self._bind_capture_world(world, state)
            side_key = (
                "side_one"
                if world.slot_sides[context.player_id] == "side_one"
                else "side_two"
            )
            try:
                native_world_seed = rng.getrandbits(63)
                if current():
                    current().update(native_world_seed=native_world_seed)
                report = json.loads(
                    pokezero_search.puct_search_multi(
                        state.to_string(),
                        config.search_sims,
                        max_depth=config.search_depth,
                        c_puct=config.c_puct,
                        seed=native_world_seed,
                        deep_ko_split=config.deep_ko_split,
                        # Keyword, and omitted entirely when unset, so this call
                        # stays runnable against a pre-FPU wheel: the depth study
                        # measures this path and a TypeError here would look like
                        # a world failure rather than a stale image.
                        **(
                            {"fpu_reduction": config.fpu_reduction}
                            if config.fpu_reduction is not None
                            else {}
                        ),
                    )
                )
            except Exception as error:  # noqa: BLE001 — count, keep the other worlds
                if current():
                    record_refusal("crate.hp_fraction", error, witness=dict(
                        engine_state=state.to_string(), world_spec=capture_snapshot(world.spec)))
                detail = (
                    _bounded_reason_detail(str(error).splitlines()[0])
                    if str(error)
                    else type(error).__name__
                )
                self.stats.world_failure_reasons[f"crate_search_hp: {detail}"] += 1
                continue
            entries = report[side_key]
            total = max(sum(entry["visits"] for entry in entries), 1)
            for entry in entries:
                aggregated[entry["move"]] += entry["visits"] / total
            reached = int(report["max_depth_reached"])
            depths_reached.append(reached)
            self.stats.depth_reached_samples += 1
            self.stats.depth_reached_sum += reached
            self.stats.depth_reached_max = max(self.stats.depth_reached_max, reached)
            self.stats.depth_reached_histogram[reached] += 1
            self.stats.total_iterations += int(report["iterations"])
            self.stats.worlds_searched += 1
            worlds_searched_here += 1
        self.stats.search_wall_seconds += time.perf_counter() - search_started

        if not worlds_searched_here:
            return self._fallback(context, rng, "crate_search_failed")

        action_index = self._map_choices(context, aggregated)
        if action_index is None:
            return self._fallback(context, rng, "choices_unmapped")

        self.stats.searched_decisions += 1
        return PolicyDecision(
            action_index=action_index,
            policy_id=self.policy_id,
            metadata={
                "engine_mcts": {
                    "leaf_eval": "hp_fraction_crate",
                    "worlds_searched": worlds_searched_here,
                    # This path aborts worlds too (`crate_search_hp:`), so it
                    # needs the same per-decision denominator as the model path.
                    "worlds_constructed": len(worlds),
                    "max_depth_reached": max(depths_reached),
                    "depths_reached": tuple(depths_reached),
                    "aggregated_choices": {
                        choice: round(weight, 4) for choice, weight in aggregated.most_common()
                    },
                }
            },
        )

    def _search_rollout_crate(
        self,
        context: PolicyContext,
        worlds: list[tuple[EngineWorld, Any]],
        rng: random.Random,
    ) -> PolicyDecision:
        """Crate PUCT tree, R-rollout Monte-Carlo leaves (the arbiter arm).

        Deliberately a NEAR-COPY of ``_search_hp_fraction_crate`` rather than a
        shared generic loop. The requirement on this arm is that it cannot
        affect production paths, and a copy discharges that by construction
        while a refactor would put new code inside the depth study's
        instrument. The two bodies differ only in the crate entry point called
        and the extra rollout accounting carried out; if they ever need to
        diverge in the world loop itself, that is a finding, not a merge.

        What "same search" means here, and what proves it: the crate call
        threads the identical ``max_depth``/``c_puct``/``deep_ko_split``/
        ``fpu_reduction`` into the identical ``MultiPlyConfig``, reaching the
        identical ``traverse``/``finalize``. The crate gate
        ``rollout_batch1_matches_sequential_report`` asserts that at
        ``leaf_batch=1`` this driver reproduces ``puct_search_multi``'s report
        field for field once leaf VALUES are held at HP-fraction, and
        ``fidelity_gate_reads_false_on_batch_and_on_pricer`` shows that gate
        reading False on two mutations. So the arm's only degree of freedom
        versus production is the leaf value.

        ESTIMAND, restated because it governs how a result may be read: with
        ``rollout_policy="uniform"`` a leaf is priced at
        ``P(side one wins | uniform-random play from here)``. That is not the
        vhprobe shards' policy-continuation ``true_*``. The per-decision
        metadata carries ``rollout_fallback_fraction`` (share of rollouts that
        hit the ply cap and were priced by the handcrafted evaluator instead of
        reaching a terminal) precisely so a blend is never read as an oracle.
        """

        require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=getattr(self, '_world_revision', None), set_source=getattr(self, '_set_source', None))
        import pokezero_search  # noqa: PLC0415 — optional native dependency

        config = self._config
        aggregated: Counter[str] = Counter()
        depths_reached: list[int] = []
        worlds_searched_here = 0
        rollouts_run = 0
        rollout_plies = 0
        terminal_hits = 0
        cap_hits = 0
        dead_ends = 0
        leaves_priced = 0
        search_started = time.perf_counter()
        for world_index, (world, state) in enumerate(worlds):
            self._bind_capture_world(world, state)
            side_key = (
                "side_one"
                if world.slot_sides[context.player_id] == "side_one"
                else "side_two"
            )
            try:
                native_world_seed = rng.getrandbits(63)
                native_rollout_seed = rng.getrandbits(63)
                if current():
                    current().update(native_world_seed=native_world_seed, rollout_seed=native_rollout_seed)
                report = json.loads(
                    pokezero_search.puct_search_multi_rollout(
                        state.to_string(),
                        config.search_sims,
                        max_depth=config.search_depth,
                        c_puct=config.c_puct,
                        seed=native_world_seed,
                        deep_ko_split=config.deep_ko_split,
                        rollouts=config.rollout_count,
                        rollout_max_plies=config.rollout_max_plies,
                        rollout_policy=config.rollout_policy,
                        # Per-world rollout stream, drawn from the same decision
                        # RNG as the search seed so a replayed decision replays
                        # its rollouts too -- but a SEPARATE draw, so the two
                        # streams cannot alias.
                        rollout_seed=native_rollout_seed,
                        rollout_threads=config.rollout_threads,
                        leaf_batch=config.leaf_batch,
                        leaf_mode="rollout",
                        **(
                            {"fpu_reduction": config.fpu_reduction}
                            if config.fpu_reduction is not None
                            else {}
                        ),
                    )
                )
            except Exception as error:  # noqa: BLE001 — count, keep the other worlds
                detail = (
                    _bounded_reason_detail(str(error).splitlines()[0])
                    if str(error)
                    else type(error).__name__
                )
                self.stats.world_failure_reasons[f"crate_search_rollout: {detail}"] += 1
                if current():
                    record_refusal("crate.rollout", error, witness=dict(
                        engine_state=state.to_string(), world_spec=capture_snapshot(world.spec)))
                continue
            del world_index
            entries = report[side_key]
            total = max(sum(entry["visits"] for entry in entries), 1)
            for entry in entries:
                aggregated[entry["move"]] += entry["visits"] / total
            reached = int(report["max_depth_reached"])
            depths_reached.append(reached)
            self.stats.depth_reached_samples += 1
            self.stats.depth_reached_sum += reached
            self.stats.depth_reached_max = max(self.stats.depth_reached_max, reached)
            self.stats.depth_reached_histogram[reached] += 1
            self.stats.total_iterations += int(report["iterations"])
            self.stats.worlds_searched += 1
            worlds_searched_here += 1
            rollouts_run += int(report["rollouts_run"])
            rollout_plies += int(report["rollout_plies"])
            terminal_hits += int(report["rollout_terminal_hits"])
            cap_hits += int(report["rollout_cap_hits"])
            dead_ends += int(report["rollout_dead_ends"])
            leaves_priced += int(report["leaves_priced"])
        elapsed = time.perf_counter() - search_started
        self.stats.search_wall_seconds += elapsed

        if not worlds_searched_here:
            return self._fallback(context, rng, "crate_search_failed")

        action_index = self._map_choices(context, aggregated)
        if action_index is None:
            return self._fallback(context, rng, "choices_unmapped")

        self.stats.searched_decisions += 1
        denom = max(rollouts_run, 1)
        return PolicyDecision(
            action_index=action_index,
            policy_id=self.policy_id,
            metadata={
                "engine_mcts": {
                    "leaf_eval": "rollout_crate",
                    "worlds_searched": worlds_searched_here,
                    "worlds_constructed": len(worlds),
                    "max_depth_reached": max(depths_reached),
                    "depths_reached": tuple(depths_reached),
                    "aggregated_choices": {
                        choice: round(weight, 4) for choice, weight in aggregated.most_common()
                    },
                    # The cost ledger, per decision, so every estimate quoted
                    # downstream is (measured rate) x (count) with both factors
                    # present in the artifact rather than reconstructed.
                    "rollout_count": config.rollout_count,
                    "rollout_max_plies": config.rollout_max_plies,
                    "rollout_policy": config.rollout_policy,
                    "leaf_batch": config.leaf_batch,
                    "rollout_threads": config.rollout_threads,
                    "leaves_priced": leaves_priced,
                    "rollouts_run": rollouts_run,
                    "rollout_plies": rollout_plies,
                    "decision_wall_seconds": round(elapsed, 6),
                    "rollouts_per_second": round(rollouts_run / elapsed, 2)
                    if elapsed > 0
                    else None,
                    "seconds_per_rollout": round(elapsed / denom, 8),
                    # The honesty columns. A high fallback fraction means the
                    # "oracle" was mostly the handcrafted evaluator.
                    "rollout_terminal_fraction": round(terminal_hits / denom, 6),
                    "rollout_fallback_fraction": round((cap_hits + dead_ends) / denom, 6),
                    "rollout_cap_hits": cap_hits,
                    "rollout_dead_ends": dead_ends,
                    "rollout_mean_plies": round(rollout_plies / denom, 3),
                }
            },
        )

    # ------------------------------------------------------------------------------
    # Live incremental root fold (ledger item: "live root-fold export")
    # ------------------------------------------------------------------------------

    def _advance_live_fold(self, context: PolicyContext) -> Any | None:
        """Advance this battle's fold state over the NEW public lines only.

        ``transitions_fold.FoldState`` from ``initial()`` at battle start;
        each decision folds exactly the lines appended to
        ``replay.public_events`` since the previous decision (``|t:|``
        wall-clock lines are filtered inside ``advance_in_place`` — the
        schema-v2 rule). This is the #718-proven production-cheapening path:
        production refolds the WHOLE log per observe; the incremental
        advance is closure-proven and byte-exact over both corpora.

        Tier-2 annotation overlay: when an ``annotation_source`` is attached
        and its trackers are active, the env trackers' per-index conclusions
        are applied at EVERY boundary (``apply_annotations_in_place`` — the
        same per-boundary transition corpus validation replays), so the live
        fold's annotated surfaces (transition/tier2-pinned cells at search
        leaves) match what the env encodes. Without a source the fold stays
        unannotated — correct only for tracker-inactive envs.

        Returns None when this battle's fold is broken (an advance failed,
        the event stream rewound, or an overlay could not be applied) —
        model-mode callers fall back loudly, and the battle stays broken
        rather than searching on silent garbage.
        """
        from .transitions_fold import FoldState  # noqa: PLC0415 — keep import-light

        key = (str(getattr(context, "battle_id", "?")), context.player_id)
        if key in self._fold_broken:
            return None
        replay = context.public_materialization_state.replay
        events = replay.public_events
        fold = self._live_folds.get(key)
        consumed = self._fold_consumed.get(key, 0)
        if fold is None:
            self._drop_stale_folds(key[0])
            # A fresh fold has applied nothing, so the applied-conclusion record
            # must start empty: re-seating another battle's index into a new fold
            # is the fail-open this reset forecloses.
            self._fold_annotations_seen.pop(key, None)
            fold = FoldState.initial(perspective_slot=context.player_id)
            consumed = 0
        if len(events) < consumed:
            record_refusal("crate.live_fold", codes=["crate.public_event_stream_rewound"],
                witness=dict(consumed_public_events=consumed, actual_public_events=len(events),
                             fold_payload=fold.to_payload()))
            self._mark_fold_broken(context, key, "public event stream rewound")
            return None
        new_lines = [event.raw_line for event in events[consumed:]]
        try:
            fold.advance_in_place(new_lines)
        except Exception as error:  # noqa: BLE001 — loud, then fail closed
            record_refusal("crate.live_fold", error)
            self._mark_fold_broken(
                context, key, f"advance failed: {type(error).__name__}: {error}"
            )
            return None
        if not self._apply_tier2_overlay(context, key, fold):
            return None
        self._live_folds[key] = fold
        self._fold_consumed[key] = len(events)
        self.stats.fold_advanced_lines += len(new_lines)
        if self._config.fold_cross_check:
            self._fold_cross_check(context, fold, replay)
        return fold

    def _apply_tier2_overlay(
        self, context: PolicyContext, key: tuple[str, str], fold: Any
    ) -> bool:
        """Apply the env trackers' conclusions to the live fold (True = ok).

        The source's overlay is CUMULATIVE from battle start; the fold's
        ``annotations`` map is a WINDOW — ``FoldState._prune_annotations``
        drops every index that has left both the action tail and the merged
        tail's representative set. This adapter reconciles the two, so
        ``index not in fold.annotations`` means "not currently held", NEVER
        "never applied": ``self._fold_annotations_seen`` is the record of what
        this fold has actually been given.

        Three cases, per overlay index:

        * currently held, or still identifiable (inside the action tail or the
          open window — ``FoldState._token_identity``'s contract): goes through
          unchanged. Already-applied indices are equality-checked by
          ``apply_annotations_in_place`` (per-index immutability: a changed
          tracker conclusion is a real regression and breaks the fold loudly).
        * applied earlier and since pruned: re-seated from the record before
          the apply, so the fold's OWN immutability check adjudicates it and
          its own pruning drops it again. A no-op on every product — the index
          has no token in the per-action tail and no representative in the
          merged tail, and its contribution to the unpruned full-stream
          reductions (``cb_pinned``, ``investment_pinned_state``) was banked at
          first application. ``tail_start`` never decreases and
          ``rep_index_map`` never regains a dropped index, so a re-seated entry
          is always pruned again and the post-apply state is byte-identical.
        * never applied and no longer identifiable: a genuinely late conclusion
          that would silently desynchronize the encoder-visible surface. Still
          breaks the fold loudly — this is the case the guard was written for.

        What protects the record, and what does NOT
        -------------------------------------------
        The record is refreshed at the bottom of this method from
        ``fold.annotations`` — the values the fold ACTUALLY applied, canonical-
        ized by ``apply_annotations_in_place`` — and no index is ever recorded
        twice with a different value.

        ⚠ **Per-index immutability does NOT establish that, and #1216's merge
        message wrongly said it did.** The equality check in
        ``transitions_fold.apply_annotations_in_place``
        (``transitions_fold.py:316``) runs only inside ``if existing is not
        None`` (``transitions_fold.py:329``) — i.e. only for indices the fold
        CURRENTLY HOLDS. An index the fold does not hold is applied FRESH, with
        nothing to compare against. Every index this record has to defend is
        precisely one the fold no longer holds, so immutability offers this path
        no protection at all. Do not re-derive that argument.

        What does establish it is MONOTONICITY of ``tail_start``. For
        ``record[index]`` to be overwritten with a DIFFERENT value, a pruned
        index would have to re-enter ``[tail_start, action_total]`` and be
        applied fresh from a changed overlay. It cannot:

        * ``tail_start = action_total - len(action_tail)`` is monotonic
          non-decreasing. ``FoldState._close_window``
          (``transitions_fold.py:814-817``) appends the token, trims the tail to
          ``action_tail_limit``, and only THEN increments ``action_total``:
          while the tail is still filling, both sides grow by one and
          ``tail_start`` is unchanged; once the tail sits at its limit,
          ``action_total`` grows alone and ``tail_start`` rises by one. It never
          falls.
        * an index enters the record only while the fold holds it, and is pruned
          only when ``index < tail_start`` and it has no merged-tail
          representative (``FoldState._prune_annotations``,
          ``transitions_fold.py:984-989``). Monotonicity then keeps
          ``index < tail_start`` at every later boundary, so the
          ``tail_start <= index`` branch above is unreachable for it forever,
          and the only way back into ``fold.annotations`` is the re-seat — which
          supplies the RECORDED value and is therefore adjudicated by the
          equality check rather than applied fresh. ``rep_index_map`` cannot
          readmit a dropped index either: its keys are
          ``expansion_cursor + _representative_offset(sub)``
          (``transitions_fold.py:951-956``) with a non-negative offset off a cursor
          that only advances and that the flatten-bijection assertion holds equal
          to ``action_total``, so every key it gains is at or above every key it
          has ever held (dropped by ``FoldState._prune_rep_index_map``,
          ``transitions_fold.py:979-982``).
        * the two sites where a fold's ``action_total`` can REGRESS both drop
          the record first: a rebuilt fold (``fold is None`` →
          ``_fold_annotations_seen.pop``) and a rewound event stream (→
          ``_mark_fold_broken``, which is sticky per ``(battle, seat)``, so that
          key never advances again). ``_drop_stale_folds`` drops other battles'
          records, and the per-seat key keeps seats apart.

        Stronger still, and worth writing down because it bounds the assertion's
        blast radius: in correct operation the record is never even RE-VISITED
        with a second value for one index. ``apply_annotations_in_place`` ends
        with ``self._prune_annotations()`` at ``transitions_fold.py:362``, at
        METHOD level rather than inside its loop, so it runs on every call — and
        a re-seated index is by construction ``< tail_start`` with no merged-tail
        representative, so it is dropped again before control returns here. A
        resettled index is therefore never re-recorded at all. And a still-HELD
        index cannot have changed value, because ``transitions_fold.py:338``
        writes ``self.annotations[index]`` only on the ``existing is None`` path
        (``:329`` returns early otherwise). Both halves of the loop below are
        thus benign in correct operation; the raise is unreachable.

        That is a real dependency rather than a restatement of immutability, and
        the thing that would actually break it is REPOPULATING ``action_tail``
        from a longer history than the live fold's — ``_clone``
        (``transitions_fold.py:1102``) and ``from_payload``
        (``transitions_fold.py:1280-1281``) are the only writers of the whole
        deque, and a fold rebuilt through either with a record carried across
        would lower ``tail_start`` while per-index immutability still held
        exactly as written. (⚠ An earlier revision of this paragraph offered a
        dynamic or growable ``action_tail_limit`` as the example. That is WRONG
        and review caught it: ``_close_window`` appends exactly one token per
        ``action_total`` increment, so raising the limit only stops a
        ``popleft`` — ``tail_start`` stays put — and lowering it pops more, which
        RAISES ``tail_start``. Neither direction can regress it. The wrong
        example is recorded rather than deleted because it was the one
        load-bearing reason offered for why this section is not a wording
        change.) So the record refresh below ASSERTS the invariant instead of
        assuming it.
        """
        source = self._annotation_source
        if source is None or not source.active():
            return True
        try:
            overlay = source.overlay_for(context.player_id)
            if overlay:
                before = len(fold.annotations)
                tail_start = fold.action_total - len(fold.action_tail)
                seen = self._fold_annotations_seen.get(key) or {}
                resettle: dict[int, tuple] = {}
                stale: list[int] = []
                for index in overlay:
                    if index in fold.annotations:
                        continue
                    if tail_start <= index <= fold.action_total:
                        continue
                    if index in seen:
                        resettle[index] = seen[index]
                    else:
                        stale.append(index)
                if stale:
                    raise ValueError(
                        f"tracker annotations for indices {sorted(stale)[:8]} arrived "
                        f"outside the identifiable range [{tail_start}, "
                        f"{fold.action_total}] — encoder-visible surface would desync."
                    )
                if resettle:
                    fold.annotations.update(resettle)
                    self.stats.fold_annotations_resettled += len(resettle)
                    self.stats.fold_annotation_resettle_boundaries += 1
                # The FULL cumulative overlay goes through: already-applied
                # indices are equality-checked inside (per-index immutability
                # — a changed tracker conclusion raises and breaks the fold).
                fold.apply_annotations_in_place(overlay)
                applied = max(0, len(fold.annotations) - before)
                if applied:
                    self.stats.fold_annotations_applied += applied
                    self.stats.fold_annotation_boundaries += 1
                # Refresh the record from what the fold HOLDS (canonicalized by
                # apply_annotations_in_place), never from what the source
                # OFFERED: the record's meaning is "applied once", and a re-seat
                # must hand the fold back a value the fold itself produced.
                #
                # This was `record.setdefault(index, values)` — silently keeping
                # the first value, i.e. defence-in-depth nothing could falsify.
                # It is now the live guard for the monotonicity invariant in the
                # docstring above. An explicit raise, not an `assert` statement,
                # because `python -O` strips those; it is caught below and turns
                # into the loud fold-broken path, which is this method's whole
                # failure convention.
                record = self._fold_annotations_seen.setdefault(key, {})
                for index, values in fold.annotations.items():
                    previous = record.get(index)
                    if previous is None:
                        record[index] = values
                    elif tuple(previous) != tuple(values):
                        raise AssertionError(
                            f"applied-conclusion record for token index {index} "
                            f"changed ({previous!r} -> {values!r}): a pruned index "
                            "was applied FRESH again, so tail_start regressed and "
                            "the re-seat path is no longer sound."
                        )
        except Exception as error:  # noqa: BLE001 — loud, then fail closed
            record_refusal("crate.fold_overlay", error)
            self._mark_fold_broken(
                context, key, f"tier2 overlay failed: {type(error).__name__}: {error}"
            )
            return False
        return True

    def _drop_stale_folds(self, battle_id: str) -> None:
        """Free fold state from earlier battles (drivers run one at a time)."""

        for key in [k for k in self._live_folds if k[0] != battle_id]:
            self._live_folds.pop(key, None)
            self._fold_consumed.pop(key, None)
        self._fold_broken = {k for k in self._fold_broken if k[0] == battle_id}
        for key in [k for k in self._fold_annotations_seen if k[0] != battle_id]:
            self._fold_annotations_seen.pop(key, None)

    def _mark_fold_broken(
        self, context: PolicyContext, key: tuple[str, str], reason: str
    ) -> None:
        self._fold_broken.add(key)
        message = (
            f"live-fold BROKEN: battle={key[0]} seat={key[1]} "
            f"round={getattr(context, 'decision_round_index', '?')} reason={reason}"
        )
        warnings.warn(message, EngineSearchFoldMismatchWarning, stacklevel=4)
        _fold_logger.warning(message)

    def _fold_cross_check(self, context: PolicyContext, fold: Any, replay: Any) -> None:
        """Debug gate: live fold products vs the production surfaces.

        With an active annotation source, the reference arm is the ENV's own
        per-player encoder state — the ANNOTATED per-action/merged streams,
        tendency stats, and the pinned Tier-2 reductions (corpus generation's
        production-binding assertion, ``golden_corpus_fold.build_fold_rows``,
        run live). Otherwise the reference is a from-scratch whole-log batch
        refold (``turn_merged.extract_transition_products``); both arms are
        then UNANNOTATED. Mismatches warn loudly and are counted;
        ``strict_fallbacks`` escalates to a hard error.
        """
        self.stats.fold_cross_checks += 1
        products = fold.products()
        source = self._annotation_source
        if source is not None and source.active():
            from .showdown import _normalize_identifier  # noqa: PLC0415

            state = source.boundary_state(context.player_id)
            tokens = tuple(state.transition_tokens)
            merged = tuple(state.turn_merged_tokens)
            tendencies = state.tendency_stats
            # Production's pinned reductions over the FULL annotated stream
            # (showdown.py tier2_cb_pinned_species / tier2_investment_pinned).
            opponent_slot = state.perspective.opponent_showdown_slot
            self_slot = state.perspective.showdown_slot
            want_cb = frozenset(
                _normalize_identifier(token.actor_species)
                for token in tokens
                if token.cb_bit and token.kind == "move" and token.actor_slot == opponent_slot
            )
            want_investment: dict[str, float] = {}
            for token in tokens:
                if (
                    token.investment
                    and token.kind == "move"
                    and token.actor_slot == self_slot
                    and token.defender_species
                ):
                    want_investment[_normalize_identifier(token.defender_species)] = max(
                        -1.0, min(1.0, token.investment)
                    )
            pinned_checks = (
                ("cb_pinned_species", products.cb_pinned_species == want_cb),
                ("investment_pinned", dict(products.investment_pinned) == want_investment),
            )
        else:
            from .turn_merged import extract_transition_products  # noqa: PLC0415

            tokens, merged, tendencies = extract_transition_products(
                replay, perspective_slot=context.player_id
            )
            pinned_checks = ()
        # A non-v2.2 env never builds merged tokens (include_turn_merged off)
        # while the fold always carries them — compare the merged surfaces
        # only when the reference arm has them (or the fold agrees empty).
        merged_checks = (
            (
                ("turn_merged_total", products.turn_merged_total == len(merged)),
                (
                    "turn_merged_tokens",
                    products.turn_merged_tokens == tuple(merged[-fold.merged_tail_limit :]),
                ),
            )
            if merged or products.turn_merged_total == 0
            else ()
        )
        mismatched = [
            name
            for name, ok in (
                ("transition_token_total", products.transition_token_total == len(tokens)),
                (
                    "transition_tokens",
                    products.transition_tokens == tuple(tokens[-fold.action_tail_limit :]),
                ),
                *merged_checks,
                ("tendency_stats", products.tendency_stats == tendencies),
                *pinned_checks,
            )
            if not ok
        ]
        if mismatched:
            self.stats.fold_cross_check_failures += 1
            message = (
                f"live-fold cross-check MISMATCH: battle={getattr(context, 'battle_id', '?')} "
                f"round={getattr(context, 'decision_round_index', '?')} "
                f"seat={context.player_id} surfaces={mismatched}"
            )
            if self._config.strict_fallbacks:
                raise EngineSearchFallbackError(message)
            warnings.warn(message, EngineSearchFoldMismatchWarning, stacklevel=5)
            _fold_logger.warning(message)

    # ------------------------------------------------------------------------------
    # Full in-crate pipeline (leaf_eval="model")
    # ------------------------------------------------------------------------------

    @boundary("crate.root_inputs")
    def _root_inputs_json(self, context: PolicyContext) -> str:
        """The crate encoder's sanctioned input surface for the LIVE decision.

        Field-for-field the golden corpus's row-inputs contract
        (``scripts/golden_encoder_backends.row_inputs_from_decision_row``):
        identifiers + the seat's ``observation_metadata`` verbatim + the
        public-materialization payload, built with the same helpers corpus
        generation uses — the crate consumes exactly the surface the
        root-parity gate proved byte-exact.
        """
        from .golden_corpus import _json_safe  # noqa: PLC0415
        from .local_showdown import _public_materialization_payload  # noqa: PLC0415

        state = context.public_materialization_state
        row = {
            "battle_id": str(getattr(context, "battle_id", "")),
            "battle_seed": int(getattr(context, "seed", 0) or 0),
            "format_id": str(getattr(context, "format_id", "")),
            "player_id": context.player_id,
            "observation_schema_version": context.observation.schema_version,
            "observation_metadata": _json_safe(
                dict(context.observation.metadata), context="observation_metadata"
            ),
            "public_materialization": _json_safe(
                _public_materialization_payload(state), context="public_materialization"
            ),
        }
        return json.dumps(row, sort_keys=True)

    def _native(self) -> Any:
        """The in-crate TorchScript search handle, loaded once per policy."""

        if self._native_model is None:
            require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=getattr(self, '_world_revision', None), set_source=getattr(self, '_set_source', None))
            import pokezero_search  # noqa: PLC0415 — optional native dependency

            if not getattr(pokezero_search, "MODEL_FEATURE_ENABLED", False):
                raise RuntimeError(
                    "pokezero_search was built without the model feature; rebuild via "
                    "scripts/build_search_crate_model.sh before leaf_eval='model'."
                )
            layout = json.loads(self._tables_json or "{}")["layout"]
            self._native_model = pokezero_search.NativeLeafModel(
                str(self._config.model_path),
                device=self._config.model_device,
                window=1,
                tokens=int(layout["token_count"]),
                categorical_features=int(layout["categorical_feature_count"]),
                numeric_features=int(layout["numeric_feature_count"]),
            )
        return self._native_model

    def _native_handles_for_model_world_workers(self) -> tuple[Any, ...]:
        """Return independent evaluators for fixed-work belief-world dispatch."""

        workers = self._config.model_world_workers
        primary = self._native()
        if workers == 1:
            return (primary,)
        cached = getattr(self, "_native_model_world_workers", None)
        if cached is not None and len(cached) == workers:
            return cached

        require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=getattr(self, '_world_revision', None), set_source=getattr(self, '_set_source', None))
        import pokezero_search  # noqa: PLC0415 — model-mode-only dependency

        layout = json.loads(self._tables_json or "{}")["layout"]
        handles = [primary]
        for _ in range(1, workers):
            handles.append(
                pokezero_search.NativeLeafModel(
                    str(self._config.model_path),
                    device=self._config.model_device,
                    window=1,
                    tokens=int(layout["token_count"]),
                    categorical_features=int(layout["categorical_feature_count"]),
                    numeric_features=int(layout["numeric_feature_count"]),
                )
            )
        frozen = tuple(handles)
        self._native_model_world_workers = frozen
        return frozen

    def _validate_model_root_observation(self, observation: Any) -> None:
        """Fail closed if the live root is outside the checkpoint's trained contract."""

        from .showdown import TRANSITION_TOKEN_OFFSET  # noqa: PLC0415

        config = self._model_config
        if config is None:
            raise EngineSearchFallbackError("model observation contract is not loaded.")
        schema = observation.schema_version
        if schema != config.observation_schema_version:
            raise EngineSearchFallbackError(
                f"leaf_eval='model' checkpoint requires {config.observation_schema_version!r} "
                f"observations; this env produced {schema!r}."
            )
        token_count = len(observation.attention_mask)
        categorical_width = len(observation.categorical_ids[0]) if token_count else 0
        numeric_width = len(observation.numeric_features[0]) if token_count else 0
        actual_shape = (token_count, categorical_width, numeric_width)
        expected_shape = (
            int(config.token_count),
            int(config.categorical_feature_count),
            int(config.numeric_feature_count),
        )
        if actual_shape != expected_shape:
            raise EngineSearchFallbackError(
                f"model root observation shape {actual_shape!r} does not match checkpoint "
                f"shape {expected_shape!r}."
            )
        attended_history = sum(
            bool(value) for value in observation.attention_mask[TRANSITION_TOKEN_OFFSET:]
        )
        if attended_history > config.transition_token_budget:
            raise EngineSearchFallbackError(
                f"model root observation attends {attended_history} history tokens, exceeding "
                f"checkpoint budget {config.transition_token_budget}."
            )

    def _absorb_lossy_subcases(self, report: Mapping[str, Any]) -> None:
        """Count renders that were kept-but-lossy, per sub-case.

        Extracted so the seam is testable. `_search_model` needs a live native module and
        a real state to reach, so a counter absorbed inline there is pinned by nothing --
        and this particular counter exists BECAUSE an unpinned class went invisible for
        two eras. The key name must match what the crate emits (`model.rs`, `lossy_subcases`
        in the search report); a rename on either side silently zeroes the class, which is
        the failure mode, so both sides are asserted together by the test.
        """

        for subcase, count in (report.get("lossy_subcases") or {}).items():
            self.stats.lossy_subcase_renders[str(subcase)] += int(count)

    def _absorb_aborted_lossy_subcases(self, error: BaseException) -> None:
        """Count the sub-cases an ABORTED world observed before it died.

        THE DISCARDED CASE. A native world that hits an attribution-unsafe branch (or any
        other mid-search error, or a contained poke-engine panic) returns before its
        report string is built, so the seam above -- which reads that report -- was never
        reached and every non-refusing diagnostic the world had accumulated was thrown
        away. So `lossy_subcase_renders` described only the clean-completion subset:
        precisely the subset that does not need diagnosing.

        WHAT SHARE OF WORLDS ABORT IS NOT MEASURED, and is deliberately not stated.
        Earlier revisions of this docstring, of `abort_telemetry.rs`, of `model.rs`, of
        `tests/test_engine_search.py` and of the gate workflow all said aborts are "~92%
        of the fallback residue" / "THE MAJORITY CASE". WITHDRAWN: the figure has no
        source. It appears nowhere on `main`, in no committed artifact and in no prior
        report -- all six occurrences arrived with this change -- and it is not derivable
        here either, because the native entry point this seam wraps
        (`search_batched_multi_encoded`) is behind the crate's `model` cargo feature,
        which no CI job and no sweep builds, so nothing available to this repository
        reaches the abort path at all. The committed evidence points the other way: over
        `docs/audit_artifacts/**/*.json` and `reports/**/*.json` (359 files, 22 with a
        non-empty `world_failure_reasons`), all 6,144 recorded failures are
        world-CONSTRUCTION failures -- 5,328 `self_moveset_mismatch`, 416
        `transform_unexpressible`, 160 `materialization_blocker`, 160
        `self_request_state_unsupported`, 64 `volatile_unsupported`, 16
        `encore_move_unknown` -- and exactly ZERO carry the `crate_search:` prefix this
        seam writes. The defect is categorical and needs no magnitude: an abort discarded
        EVERY count it had accumulated. Do not reintroduce a percentage without an
        artifact.

        #1158 paid for this directly: its Protect-marker counter read zero both when the
        fix never fired and when the fix fired but the world died at its NEXT unsafe
        branch, so it answered a narrower question than it was built for. That confound is
        what this method removes on a `model`-feature build; see `events.rs`,
        `protect_marker_rendered`.

        The counts ride on the exception as an ATTRIBUTE, never as text in its message:
        that message becomes the `world_failure_reasons` key, whose bytes are a
        measurement contract compared across eras and which `_bounded_reason_detail`
        truncates at 512 chars.

        Routed through `_absorb_lossy_subcases` rather than incrementing directly, so the
        abort path and the clean path share ONE accumulation point and land in
        `lossy_subcase_renders` identically. They can never both fire for one invocation
        --- a report and an exception are exclusive outcomes --- so nothing is
        double-counted. An early-stop world replayed at full budget contributes twice, on
        purpose: that is two invocations of real render work, the same convention
        `lossy_renders` and `total_iterations` already follow.

        SANITIZED HERE, not in the shared seam, because THIS is the untrusted boundary.
        The report path's counts come from a `format!` in the crate and a malformed one
        there is a bug worth surfacing; these come off an arbitrary caught exception, and
        an `isinstance(payload, Mapping)` check alone is NOT enough -- measured,
        `{"a": "many"}` raises ValueError and `{"a": None}` / `{"a": {"b": 1}}` raise
        TypeError out of `_absorb_lossy_subcases`'s unguarded `int(count)`, out of the
        `except Exception` in `run_world`, and (there is no outer try around
        `_search_model`) straight out of `decide()`. Unreachable from the wheel that
        ships, but it is exactly the "arbitrary exception" case the namespaced attribute
        name exists to bound, and a crash in the handler whose entire job is to keep the
        other worlds alive is a strictly worse defect than the one being fixed. Older
        wheels, and every non-native failure reaching this handler, carry no such
        attribute at all and no-op the same way.

        `bool` is excluded deliberately: it is an `int` subclass, so `True` would
        otherwise count as 1 and put a non-count into a measurement channel.
        """

        payload = getattr(error, _ABORT_LOSSY_SUBCASES_ATTR, None)
        if not isinstance(payload, Mapping):
            return
        counts = {
            str(subcase): count
            for subcase, count in payload.items()
            if isinstance(count, int) and not isinstance(count, bool)
        }
        self._absorb_lossy_subcases({"lossy_subcases": counts})

    def _turn_allocation(self, available_worlds: int) -> tuple[int, int | None, int]:
        """This TURN's allocation: (worlds, sims_per_world, depth).

        `search_sims` is the TOTAL sim-equivalents for ONE DECISION and it is spent
        exactly once, at whatever allocation the per-battle state currently names.
        4 worlds x 4,096 and 1 world x 16,384 are the same 16,384 spent two ways --
        that is the compute-neutrality the whole design rests on, and it means a
        dynamic cell costs the same per decision as a fixed one.

        THE LADDER WALKS ACROSS TURNS, NOT WITHIN A DECISION. An earlier revision read
        the owner's "once you have enough information to drop to 3w, then you can scale
        up sims" as a within-decision escalation and ran a FRESH full-budget search per
        rung, so a decision that climbed 6.7 rungs spent 6.7 x 16,384 ~ 110,000 sims.
        Measured on a canary against the banked fixed comparator: 36-63 s per decision
        against 10.06 s, a 3.6x-6.3x cost REGRESSION rather than the saving the feature
        is for. It also destroyed the saturation gate, because a rung that gets a fresh
        full budget saturates as easily at depth 8 as at depth 2 -- measured at 0-3
        unsaturated stops per ~25 decisions, i.e. depth marching unconditionally.

        With one budget per turn the gate becomes binding on its own: sims-per-world is
        set by the world count, so as depth climbs the same allocation fills less of the
        tree and the climb stops where the budget genuinely runs out.

        Returns `sims_per_world=None` on a FIXED cell so the native positional list is
        byte-identical to what it was before this feature existed.
        """
        cfg = self._config
        depth_cap = int(cfg.search_depth)
        worlds_cap = max(1, min(int(cfg.worlds), available_worlds))
        if cfg.depth_min is None and cfg.worlds_min is None:
            # NO LADDER. `sims=None` means "use the configured budget untouched", which
            # is what keeps a fixed cell poolable with every banked shard. A number here
            # would silently run it at budget/worlds -- the F1 defect.
            return (worlds_cap, None, depth_cap)
        worlds = worlds_cap if self._ladder_worlds is None else min(
            self._ladder_worlds, worlds_cap
        )
        depth = depth_cap if self._ladder_depth is None else min(
            self._ladder_depth, depth_cap
        )
        # Integer division, so the turn never costs MORE than the budget: 3 worlds of
        # 16,384 is 5,461 x 3 = 16,383, one short rather than one over.
        # `__post_init__` refuses `search_sims < worlds` on a dynamic cell, so this
        # cannot round to zero.
        per_world = int(cfg.search_sims) // worlds
        return (worlds, per_world, depth)

    def _reset_ladder_for_battle(self, battle_id: str) -> None:
        """Per-battle reset. A new team and a new opponent is a new problem."""
        cfg = self._config
        self._ladder_battle = battle_id
        self._ladder_worlds = max(1, int(cfg.worlds))
        self._ladder_depth = (
            int(cfg.search_depth) if cfg.depth_min is None
            else max(LADDER_MIN_DEPTH_FLOOR, int(cfg.depth_min))
        )
        self._ladder_depth_ceiling = {}
        self._ladder_probing = False

    def _advance_ladder_state(
        self, worlds: int, depth: int, saturated: bool, agree: bool
    ) -> None:
        """Choose the NEXT turn's allocation from what THIS turn measured.

        A WORLD is dropped once the per-world visit leaders AGREE -- more draws of a
        belief every draw already agrees on cannot buy information. Dropping raises
        sims-per-world, the only thing that can change the saturating depth, so it also
        clears the depth latch for the level it is moving to.

        DEPTH is NOT raised here. It moves only on evidence from a SHADOW search at
        depth+1 (see `_search_ladder`), never on a bare "the current depth saturated",
        because both naive rules are broken: up-only parks one depth PAST the ceiling
        (it moves to D+1 on saturating at D and has no way back), and up-and-down
        oscillates D <-> D+1 forever -- and in that case half of all turns play a move
        chosen from exactly the thin tree the saturation rule exists to avoid.
        """
        cfg = self._config
        worlds_floor = worlds if cfg.worlds_min is None else max(1, int(cfg.worlds_min))
        if agree and worlds > worlds_floor:
            self._ladder_worlds = worlds - 1
            # NOTHING to clear. The latch is KEYED BY WORLD COUNT, and worlds only ever
            # decrease within a battle, so the new count has no entry and probing is
            # allowed again automatically. An earlier revision popped `worlds - 1` here
            # to "clear the latch"; the latch is stored under `worlds`, so the pop
            # removed a key that was never set -- dead code that read like a load-bearing
            # invariant. Caught by a mutation screen: deleting it changed nothing.
            self.stats.ladder_world_drops += 1
        elif not agree:
            self.stats.ladder_worlds_disagree_stops += 1
        if not saturated:
            self.stats.ladder_unsaturated_stops += 1

    def _should_shadow_probe(self, worlds: int, depth: int, saturated: bool) -> bool:
        """Is a shadow search at depth+1 worth its budget on this turn?

        Only when the current depth SATURATED (so there is headroom to spend), the cap
        allows, and this world count has no latched ceiling yet. That bounds probes to
        at most one per world count per battle -- four for a 4->1 ladder -- which is what
        makes the doubled budget on those turns affordable: about four extra budgets
        across a ~30-turn battle, and `ladder_shadow_probes` reports the real count
        rather than leaving it assumed.
        """
        cfg = self._config
        if not saturated or depth >= int(cfg.search_depth):
            return False
        return depth < self._ladder_depth_ceiling.get(worlds, int(cfg.search_depth))

    def _search_ladder(
        self,
        context: PolicyContext,
        worlds: list[tuple[EngineWorld, Any]],
        live_fold: Any,
        rng: random.Random,
        decision_deadline: float | None = None,
    ) -> PolicyDecision:
        """ONE PLAYED search per decision, plus an occasional discarded shadow.

        The move is always chosen from a depth already known to saturate. When there is
        headroom, a SHADOW search runs at depth+1 purely to answer "would this
        allocation fill one more ply?", and its decision is thrown away. That is what
        makes this better than spending a real turn at depth+1 and reverting: no move is
        ever played from a tree we then judge too thin.

        The shadow's CLAIMS are rewound and its WORK is not -- exactly the distinction
        `LADDER_PER_DECISION_CLAIMS` was built to express. It made no decision, so it
        gets no vote in any per-decision rate; it really did burn the simulations and
        the wall, so a cost analysis must see them.
        """
        dynamic = (
            self._config.depth_min is not None or self._config.worlds_min is not None
        )
        battle = str(getattr(context, "battle_id", "?"))
        if dynamic and battle != self._ladder_battle:
            self._reset_ladder_for_battle(battle)
        stage_worlds, stage_sims, stage_depth = self._turn_allocation(len(worlds))
        self.stats.ladder_decisions += 1
        if dynamic:
            self.stats.ladder_dynamic = True

        def _run(depth: int):
            """One search. Returns (decision, fell_back, saturated, agree)."""
            before = self.stats.fallback_decisions
            self.stats.ladder_rungs_run += 1
            self._ladder_saturated = False
            self._ladder_worlds_agree = True
            self._ladder_depth_override = depth
            self._ladder_sims_override = stage_sims
            self._ladder_pending_addresses = None
            prior_deadline = getattr(self, "_model_decision_deadline", None)
            self._model_decision_deadline = decision_deadline
            try:
                out = self._search_model(context, worlds[:stage_worlds], live_fold, rng)
            finally:
                self._ladder_depth_override = None
                self._ladder_sims_override = None
                self._model_decision_deadline = prior_deadline
            return (
                out,
                self.stats.fallback_decisions > before,
                bool(getattr(self, "_ladder_saturated", False)),
                bool(getattr(self, "_ladder_worlds_agree", True)),
            )

        rows_before = len(self.stats.root_decision_rows)
        decision, fell_back, saturated, agree = _run(stage_depth)
        if dynamic:
            for row in self.stats.root_decision_rows[rows_before:]:
                row["ladder_rung"] = 0
                row["ladder_superseded"] = False
                row["ladder_worlds"] = stage_worlds
                row["ladder_depth"] = stage_depth

        if fell_back:
            # Measured nothing, so it moves nothing: letting a broken turn choose the
            # next allocation would adapt to an absence.
            self.stats.ladder_unsearched_decisions += 1
            return decision

        if dynamic and self._should_shadow_probe(stage_worlds, stage_depth, saturated):
            claims_before = tuple(
                getattr(self.stats, name) for name in LADDER_PER_DECISION_CLAIMS
            )
            hists_before = tuple(
                Counter(getattr(self.stats, name))
                for name in LADDER_PER_DECISION_CLAIM_HISTOGRAMS
            )
            addresses_before = len(self.stats.override_disagreements)
            rows_before_shadow = len(self.stats.root_decision_rows)
            self.stats.ladder_shadow_probes += 1
            _, shadow_failed, shadow_saturated, _ = _run(stage_depth + 1)
            for name, value in zip(LADDER_PER_DECISION_CLAIMS, claims_before):
                setattr(self.stats, name, value)
            for name, hist in zip(LADDER_PER_DECISION_CLAIM_HISTOGRAMS, hists_before):
                live = getattr(self.stats, name)
                live.clear()
                live.update(hist)
            superseded = len(self.stats.override_disagreements) - addresses_before
            if superseded > 0:
                del self.stats.override_disagreements[addresses_before:]
                self.stats.override_addresses_superseded += superseded
            del self.stats.root_decision_rows[rows_before_shadow:]
            if shadow_failed:
                # No information either way, so latch NOTHING -- a latch on a failure
                # would record a ceiling the search never measured.
                self.stats.ladder_shadow_probe_failures += 1
            elif shadow_saturated:
                self._ladder_depth = stage_depth + 1
                self.stats.ladder_depth_rungs += 1
            else:
                self._ladder_depth_ceiling[stage_worlds] = stage_depth
                self.stats.ladder_depth_latches += 1

        if dynamic:
            self._advance_ladder_state(stage_worlds, stage_depth, saturated, agree)
        return decision


    def _policy_opponent_native_kwargs(
        self, context: PolicyContext, record: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Build one tree's private-safe provider without advancing decision RNG.

        Seed derivation is domain-separated from native chance randomness.
        Every invocation owns its callback and vocabulary OOV tracker; neither
        histories nor inferred rows can leak between parallel worlds.
        """
        if not self._config.policy_opponent:
            return {}
        from .policy_opponent import make_policy_opponent_callback
        from .policy_opponent_view import public_policy_lines

        result, model = self._policy_opponent_result, self._policy_opponent_model
        if result is None or model is None:
            raise EngineSearchWitnessError("policy opponent own-head runtime is missing")
        replay = context.public_materialization_state.replay
        order = record.get("_policy_opponent_request_order")
        if not order:
            raise EngineSearchWitnessError("policy opponent sampled request order is missing")
        policy_seed = policy_opponent_world_seed(self._config, context, record)
        # The category tokens are checkpoint-bound. This allocates a fresh
        # tracker but does not infer vocabulary from a different runtime Dex.
        from .category_vocab import CategoryVocabulary
        vocab_tables = json.loads(self._tables_json)["vocab"]
        tokens = tuple(result.model_config.category_vocab)
        if (tuple(vocab_tables["tokens"]) != tokens
                or vocab_tables["oov_buckets"] != result.model_config.category_oov_buckets
                or any(vocab_tables["index"].get(token.strip().lower()) != index
                       for index, token in enumerate(tokens, 1))):
            raise EngineSearchWitnessError("policy opponent native vocabulary differs from checkpoint")
        aliases = {}
        for alias, row in vocab_tables["index"].items():
            if type(row) is not int or not 1 <= row <= len(tokens):
                raise EngineSearchWitnessError("policy opponent native vocabulary alias is invalid")
            aliases[alias] = tokens[row - 1]
        vocab = CategoryVocabulary(
            tokens=tokens, aliases=aliases,
            oov_buckets=result.model_config.category_oov_buckets,
        )
        callback = make_policy_opponent_callback(
            public_lines=replay.public_lines, hp_visibility=replay.hp_visibility,
            opponent_slot="p2" if context.player_id == "p1" else "p1",
            battle_id=context.battle_id, battle_seed=context.seed,
            format_id=context.format_id, set_source=self._set_source,
            model=model, result=result, category_vocab=vocab, dex=self._dex,
            device=self._config.model_device, inference_lock=self._policy_opponent_inference_lock,
            # The root prefix is the game's own wire: replay it under the game's revision.
            simulator_revision=context.public_materialization_state.belief_engine.simulator_revision,
        )
        return {"policy_opponent_callback": callback,
                "policy_opponent_seed": policy_seed,
                "policy_opponent_request_order": list(order),
                "policy_opponent_public_lines": list(public_policy_lines(
                    replay.public_lines, hp_visibility=replay.hp_visibility))}

    def _search_model(
        self,
        context: PolicyContext,
        worlds: list[tuple[EngineWorld, Any]],
        live_fold: Any,
        rng: random.Random,
    ) -> PolicyDecision:
        """Full in-crate pipeline per belief world.

        Per sampled world: engine state → ``search_batched_multi_encoded``
        (live root fold + per-branch synthesized-event observations +
        TorchScript leaf eval + self-side model priors) → the acting side's
        root visit distribution; distributions aggregate uniformly across
        worlds and map to an action through the same request-candidate
        correspondence as the hp_fraction path. Every failure shape stays
        inside the loud fallback taxonomy (world failures are counted per
        reason; a decision with zero searched worlds falls back).
        """
        require_undeclared('engine_search.EngineMctsPolicy', simulator_revision=getattr(self, '_world_revision', None), set_source=getattr(self, '_set_source', None))
        import pokezero_search  # noqa: PLC0415 — optional native dependency

        self._validate_model_root_observation(context.observation)
        try:
            root_inputs = self._root_inputs_json(context)
            fold_payload = live_fold.to_payload()
            if current():
                current().update(root_inputs_json=root_inputs, root_fold_payload=fold_payload)
            rust_fold = pokezero_search.FoldState.from_payload(fold_payload)
        except Exception as error:  # noqa: BLE001 — taxonomy, never a crash
            record_refusal("crate.model_root_inputs", error)
            self.stats.world_failure_reasons[
                f"root_inputs: {type(error).__name__}: {str(error)[:120]}"
            ] += 1
            return self._fallback(context, rng, "root_inputs_failed")
        native = self._native()
        replay = context.public_materialization_state.replay
        turn = int(getattr(replay, "turn_number", 0) or 0)
        config = self._config
        decision_deadline = getattr(self, "_model_decision_deadline", None)
        if config.model_decision_time_ms is not None and decision_deadline is None:
            # Direct `_search_model` callers are test/probe surfaces that bypass
            # `_search`; retain the same contract rather than silently disabling
            # an explicitly configured deadline there.
            decision_deadline = time.perf_counter() + (config.model_decision_time_ms / 1000.0)

        # Relative to THIS RUNG's per-world budget. `early_stop_min_sims` is
        # validated against `search_sims`, which on a ladder cell is the TOTAL for
        # the decision -- so a floor of 64 against a total of 128 across 4 worlds is
        # a floor ABOVE the 32-sim rung, and the stop rule could never fire on the
        # rungs that need it most. Found in review.
        #
        # AND THE CLAMP IS THE CONSERVATIVE DIRECTION, which is worth stating because
        # it reads like a relaxed bar. Clamping the floor to the rung sets it to the
        # rung's ENTIRE budget, so the earliest a stop can fire is the last batch of
        # that rung -- it cannot fire early. The absolute evidence is smaller (32 sims
        # rather than 64) only because 32 is all that rung has; the alternative is not
        # "more evidence", it is early-stop being silently dead on every rung below
        # the floor while the cell's name still claims the feature. A fixed cell is
        # untouched: `_ladder_sims_override` is None there, so the configured floor
        # reaches the crate byte-identically and no banked measurement moves.
        stop_floor = config.early_stop_min_sims if config.early_stop else 0
        _rung_sims = getattr(self, "_ladder_sims_override", None)
        if stop_floor and _rung_sims:
            stop_floor = max(1, min(stop_floor, int(_rung_sims)))
        world_runs: list[dict[str, Any]] = []
        # Kept separately from ``world_runs``: a full-budget replay supersedes
        # a final belief record but does not erase the already-completed native
        # prefix or its fallback count.
        branch_prior_fallback_events: list[dict[str, Any]] = []
        # Duplicate belief completions, grouped per DECISION by search-problem
        # identity. Never shared across turns.
        duplicates: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        search_started = time.perf_counter()
        # THIS DECISION'S ROLLOUT LEDGER, accumulated per INVOCATION so a
        # conservatively replayed world that priced its leaves twice reports both --
        # the same unit as `model_evals` and the phase walls, and the unit a cost
        # figure needs. `rollout_modes` counts WORLDS per pricer name, because "which
        # pricer priced the leaves" is the question the witness exists to answer and
        # the answer must survive a run that somehow mixed two.
        rollout_leaf_eval = bool(getattr(config, "rollout_leaf_eval", False))
        rollout_leaf_shadow = bool(getattr(config, "rollout_leaf_shadow", False))
        rollout_ledger: Counter[str] = Counter()
        rollout_modes: Counter[str] = Counter()
        model_rollout_shadow_reports: list[Mapping[str, Any]] = []
        budget_skipped_worlds = 0
        native_budget_exhausted = False
        # These are compute invocations, not belief-world rows.  A collapsed
        # duplicate group performs one native search at a multiplicity-scaled
        # allocation and then contributes several belief rows; preserving the
        # distinction is necessary to audit a deadline prefix honestly.
        native_time_budget_invocations: list[dict[str, Any]] = []
        policy_opponent_invocations: list[dict[str, Any]] = []
        joint_action_invocations: list[dict[str, Any]] = []
        native_batch_guard_seconds = config.model_native_batch_guard_ms / 1000.0
        time_budget_duration_seconds = (
            config.model_decision_time_ms / 1000.0
            if decision_deadline is not None
            else 0.0
        )
        finalized_time_budget: tuple[float, float, bool] | None = None

        def finalize_time_budget() -> tuple[float, float, bool]:
            """Account for the whole decision exactly once, including fallback exits."""
            nonlocal finalized_time_budget
            if finalized_time_budget is not None:
                return finalized_time_budget
            if decision_deadline is None:
                finalized_time_budget = (0.0, 0.0, False)
                return finalized_time_budget
            finished = time.perf_counter()
            elapsed = max(
                0.0,
                finished - (decision_deadline - time_budget_duration_seconds),
            )
            overshoot = max(0.0, elapsed - time_budget_duration_seconds)
            exhausted = bool(budget_skipped_worlds or native_budget_exhausted) or (
                finished >= decision_deadline
            )
            if exhausted:
                self.stats.model_time_budget_exhausted_decisions += 1
            self.stats.model_time_budget_overshoot_seconds += overshoot
            finalized_time_budget = (elapsed, overshoot, exhausted)
            return finalized_time_budget

        def time_budget_metadata() -> dict[str, Any]:
            """Return the decision and native-invocation deadline witnesses."""
            elapsed, overshoot, exhausted = finalize_time_budget()
            return {
                "scope": "whole_model_decision",
                "requested_ms": config.model_decision_time_ms,
                "native_batch_guard_ms": config.model_native_batch_guard_ms,
                "deadline_elapsed_ms": round(elapsed * 1000.0, 3),
                "deadline_overshoot_ms": round(overshoot * 1000.0, 3),
                "exhausted": exhausted,
                "worlds_budget_skipped": budget_skipped_worlds,
                "native_invocations": native_time_budget_invocations,
            }

        def native_time_budget_at_call_seam() -> int | None:
            """Return the native budget after reserving an opt-in batch guard.

            A started native batch is intentionally allowed to finish.  The
            guard therefore reserves time *before* the ABI call rather than
            pretending to interrupt native work; a nonpositive usable window
            means that the belief world was never started.
            """
            if decision_deadline is None:
                return None
            usable_seconds = (
                decision_deadline - time.perf_counter() - native_batch_guard_seconds
            )
            if usable_seconds <= 0:
                return None
            # Native requires a positive integer deadline.  Ceil preserves a
            # still-positive window rather than converting it to a false zero.
            return max(1, math.ceil(usable_seconds * 1000.0))

        def time_budget_fallback_extra() -> dict[str, Any] | None:
            if decision_deadline is None:
                return None
            return {"time_budget": time_budget_metadata()}

        def run_world(
            record: Mapping[str, Any],
            early_stop_min_sims: int,
            sims: int | None = None,
            weight: int = 1,
            depth: int | None = None,
            prefetched: _ParallelWorldPrefetch | None = None,
        ) -> Optional[dict]:
            nonlocal budget_skipped_worlds, native_budget_exhausted
            if current():
                current().update(**record.get("capture_origin", {}))
                current().update(engine_state=record["state_str"],
                    native_world_seed=record["seed"], native_context=record.get("ctx_json"),
                    world_spec=record.get("world_spec", {"availability": "unavailable", "reason": "legacy record omitted world spec"}))
            time_budget_ms: int | None = None
            expected_requested_iterations: int | None = None
            native_invocation_started = False
            if prefetched is not None and prefetched.skipped:
                if decision_deadline is None:
                    raise EngineSearchWitnessError(
                        "parallel world dispatch reported a deadline skip without a deadline."
                    )
                if prefetched.time_budget_ms is not None or prefetched.native_invocation_started:
                    raise EngineSearchWitnessError(
                        "parallel deadline skip carried a native invocation receipt."
                    )
                budget_skipped_worlds += weight
                native_budget_exhausted = True
                return None
            if prefetched is not None:
                time_budget_ms = prefetched.time_budget_ms
                native_invocation_started = prefetched.native_invocation_started
                if decision_deadline is not None:
                    if time_budget_ms is None:
                        raise EngineSearchWitnessError(
                            "parallel deadline invocation omitted its remaining-time receipt."
                        )
                    expected_requested_iterations = int(
                        config.search_sims if sims is None else sims
                    )
            elif time_budget_ms is not None:
                raise EngineSearchWitnessError(
                    "fixed-work parallel invocation carried a deadline receipt."
                )
            elif decision_deadline is not None:
                time_budget_ms = native_time_budget_at_call_seam()
                if time_budget_ms is None:
                    budget_skipped_worlds += weight
                    native_budget_exhausted = True
                    return None
                # `sims` is the exact allocation threaded to native.  A
                # duplicate group supplies its multiplicity-scaled amount;
                # with no override the configured per-world allocation is the
                # actual request.  Never let the native report name its own
                # denominator without comparing it to this boundary value.
                expected_requested_iterations = int(
                    config.search_sims if sims is None else sims
                )
            try:
                if prefetched is None:
                    search_args = native_search_args(
                        config,
                        record,
                        tables_json=self._tables_json,
                        root_inputs=root_inputs,
                        rust_fold=rust_fold,
                        early_stop_min_sims=early_stop_min_sims,
                        sims=sims,
                        depth=depth,
                        time_budget_ms=time_budget_ms,
                    )
                    policy_kwargs = self._policy_opponent_native_kwargs(context, record)
                    policy_kwargs.update(native_selection_kwargs(config))
                    policy_kwargs.update(native_training_kwargs(config))
                    if config.record_joint_actions:
                        policy_kwargs["record_joint_actions"] = True
                    native_invocation_started = time_budget_ms is not None
                    if (
                        decision_deadline is not None
                        and (config.model_native_batch_guard_ms > 0 or config.policy_opponent)
                    ):
                        # Argument construction is inside the outer decision
                        # clock.  Re-check at the actual call seam so it cannot
                        # consume the reserved batch guard and still begin native
                        # work with the earlier receipt.
                        time_budget_ms = native_time_budget_at_call_seam()
                        if time_budget_ms is None:
                            budget_skipped_worlds += weight
                            native_budget_exhausted = True
                            return None
                        if not search_args or not isinstance(search_args[-1], int):
                            raise EngineSearchWitnessError(
                                "deadline serial task omitted its final native deadline budget."
                            )
                        search_args[-1] = time_budget_ms
                        native_invocation_started = True
                    report = json.loads(
                        native.search_batched_multi_encoded(*search_args, **policy_kwargs)
                    )
                else:
                    completed, payload = prefetched.completed, prefetched.payload
                    if not completed:
                        if not isinstance(payload, BaseException):
                            raise EngineSearchWitnessError(
                                "parallel world dispatch returned a non-exception refusal."
                            )
                        raise payload
                    # Keep JSON-decoded values *as is*.  The serial path accepts
                    # ``json.loads`` here and consumes the native report below;
                    # an array/scalar therefore raises from that shared
                    # consumption seam.  Coercing or rejecting it inside this
                    # parallel-only branch turns the malformed world into a
                    # recoverable per-world refusal, letting a healthy sibling
                    # produce a partial aggregate where the serial policy
                    # rejects the whole decision.  The dispatch mode may change
                    # throughput, never that failure boundary.
                    report = payload
                record_native_refusals(report)
                validate_native_selection(config, report)
                if config.record_joint_actions:
                    joint = validate_native_joint_action_witness(report)
                    joint_action_invocations.append({
                        "world_seed": record["seed"], "belief_multiplicity": weight,
                        "witness": joint,
                    })
                if config.policy_opponent:
                    # No healthy sibling may hide an absent or malformed mode
                    # witness, nor a uniform subject-prior fallback at a child.
                    expected_seed = policy_opponent_world_seed(config, context, record)
                    if (report.get("policy_opponent_mode") != "own_policy_callback"
                            or type(report.get("policy_opponent_seed")) is not int
                            or report["policy_opponent_seed"] != expected_seed
                            or report.get("model_priors") is not True
                            or type(report.get("prior_fallbacks")) is not int
                            or report["prior_fallbacks"] != 0):
                        raise EngineSearchWitnessError("policy opponent native mode/seed/prior witness mismatch")
                    requested_work = int(config.search_sims if sims is None else sims)
                    if time_budget_ms is None and (
                            type(report.get("iterations")) is not int
                            or report["iterations"] != requested_work
                            or type(report.get("requested_iterations")) is not int
                            or report["requested_iterations"] != requested_work
                            or type(report.get("remaining_iterations")) is not int
                            or report["remaining_iterations"] != 0):
                        raise EngineSearchWitnessError("policy opponent fixed-work witness mismatch")
                    for key in ("policy_opponent_evals", "policy_opponent_provider_calls", "policy_opponent_samples"):
                        if type(report.get(key)) is not int or report[key] < 0:
                            raise EngineSearchWitnessError(f"policy opponent invalid {key}")
                    if report["policy_opponent_evals"] > report["policy_opponent_provider_calls"]:
                        raise EngineSearchWitnessError("policy opponent evaluations exceed certified provider calls")
                    duration = report.get("policy_opponent_s")
                    if (isinstance(duration, bool) or not isinstance(duration, (float, int))
                            or not math.isfinite(duration) or duration < 0):
                        raise EngineSearchWitnessError("policy opponent invalid duration")
                    policy_opponent_invocations.append({
                        "world_seed": record["seed"], "policy_seed": expected_seed,
                        "belief_multiplicity": weight,
                        "evaluations": report["policy_opponent_evals"],
                        "provider_calls": report["policy_opponent_provider_calls"],
                        "samples": report["policy_opponent_samples"], "seconds": duration,
                    })
                if time_budget_ms is not None:
                    # A native wheel that accepts the new positional but does
                    # not witness its use is not a timed search. Refuse it
                    # rather than recording Python's elapsed wall time beside
                    # a tree that may have run the historical fixed-work path.
                    if report.get("time_budget_enabled") is not True:
                        raise EngineSearchWitnessError(
                            "native_time_budget_witness_missing: "
                            "time_budget_enabled is not true"
                        )
                    reported_time_budget_ms = report.get("time_budget_ms")
                    if (
                        type(reported_time_budget_ms) is not int
                        or reported_time_budget_ms != time_budget_ms
                    ):
                        raise EngineSearchWitnessError(
                            "native_time_budget_witness_missing: "
                            f"time_budget_ms={reported_time_budget_ms!r}, expected "
                            f"{time_budget_ms!r}"
                        )
                    for field_name in (
                        "time_budget_elapsed_ms",
                        "time_budget_exhausted",
                        "time_budget_batch_overshoot_ms",
                    ):
                        if field_name not in report:
                            raise EngineSearchWitnessError(
                                "native_time_budget_witness_missing: "
                                f"{field_name} absent"
                            )
                    try:
                        def nonnegative_int(field_name: str) -> int:
                            value = report[field_name]
                            if type(value) is not int or value < 0:
                                raise ValueError(
                                    f"{field_name} must be a nonnegative integer"
                                )
                            return value

                        def nonnegative_finite_number(field_name: str) -> float:
                            value = report[field_name]
                            if (
                                isinstance(value, bool)
                                or not isinstance(value, (int, float))
                                or not math.isfinite(float(value))
                                or value < 0
                            ):
                                raise ValueError(
                                    f"{field_name} must be a finite nonnegative number"
                                )
                            return float(value)

                        requested_iterations = nonnegative_int("requested_iterations")
                        remaining_iterations = nonnegative_int("remaining_iterations")
                        completed_iterations = requested_iterations - remaining_iterations
                        reported_iterations = nonnegative_int("iterations")
                        if (
                            completed_iterations < 0
                            or reported_iterations != completed_iterations
                            or requested_iterations != expected_requested_iterations
                        ):
                            raise ValueError(
                                "requested/completed/remaining iteration accounting does not "
                                "match the native request"
                            )
                        native_elapsed_ms = nonnegative_finite_number(
                            "time_budget_elapsed_ms"
                        )
                        native_batch_overshoot_ms = nonnegative_finite_number(
                            "time_budget_batch_overshoot_ms"
                        )
                        native_time_budget_exhausted = report["time_budget_exhausted"]
                        if type(native_time_budget_exhausted) is not bool:
                            raise ValueError("time_budget_exhausted must be a boolean")
                        # Native serializes each duration with three decimal
                        # places.  Permit that last-place rounding, but no
                        # wider disagreement between the fields that certify a
                        # deadline prefix.  With early stopping forbidden for
                        # this config, unfinished requested work can only come
                        # from native observing its deadline.  A *completed*
                        # final batch may still overrun without a subsequent
                        # native check, so the converse is intentionally not
                        # required for zero remaining work.
                        native_duration_rounding_tolerance_ms = 0.001
                        if (
                            native_time_budget_exhausted
                            and native_elapsed_ms + native_duration_rounding_tolerance_ms
                            < float(time_budget_ms)
                        ):
                            raise ValueError(
                                "time_budget_exhausted precedes the native budget"
                            )
                        expected_batch_overshoot_ms = max(
                            0.0, native_elapsed_ms - float(time_budget_ms)
                        )
                        if (
                            abs(
                                native_batch_overshoot_ms
                                - expected_batch_overshoot_ms
                            )
                            > native_duration_rounding_tolerance_ms
                        ):
                            raise ValueError(
                                "time_budget_batch_overshoot_ms does not match elapsed time"
                            )
                        if (
                            remaining_iterations > 0
                            and not native_time_budget_exhausted
                        ):
                            raise ValueError(
                                "unfinished iterations lack a native deadline witness"
                            )

                        root_visits: dict[str, int] = {}
                        for side in ("side_one", "side_two"):
                            entries = report[side]
                            if not isinstance(entries, list):
                                raise ValueError(f"{side} is not a list")
                            visits = 0
                            for entry in entries:
                                if not isinstance(entry, Mapping):
                                    raise ValueError(f"{side} contains a non-object arm")
                                arm_visits = entry["visits"]
                                if type(arm_visits) is not int or arm_visits < 0:
                                    raise ValueError(
                                        f"{side} contains a non-integer or negative visit count"
                                    )
                                visits += arm_visits
                            root_visits[side] = visits
                            if visits != completed_iterations:
                                raise ValueError(
                                    f"{side} root visits do not equal completed iterations"
                                )
                    except (KeyError, TypeError, ValueError) as error:
                        raise EngineSearchWitnessError(
                            "native_time_budget_invocation_invalid: "
                            f"{error}"
                        ) from error
                    native_time_budget_invocations.append(
                        {
                            "status": "completed",
                            "world_seed": int(record["seed"]),
                            "multiplicity": weight,
                            "requested_iterations": requested_iterations,
                            "completed_iterations": completed_iterations,
                            "remaining_iterations": remaining_iterations,
                            "time_budget_ms": time_budget_ms,
                            "time_budget_elapsed_ms": native_elapsed_ms,
                            "time_budget_batch_overshoot_ms": native_batch_overshoot_ms,
                            "time_budget_exhausted": native_time_budget_exhausted,
                            "root_visits": root_visits,
                        }
                    )
            except Exception as error:  # noqa: BLE001 — count, keep the other worlds
                detail = (
                    _bounded_reason_detail(str(error).splitlines()[0])
                    if str(error)
                    else type(error).__name__
                )
                reason = (
                    f"native_early_stop_unsupported: {detail}"
                    if early_stop_min_sims and isinstance(error, TypeError)
                    else f"native_time_budget_unsupported: {detail}"
                    if time_budget_ms is not None and isinstance(error, TypeError)
                    # The telemetry flag appends a positional, so a stale image
                    # rejects the call outright -- as a TypeError, from the same
                    # arity mismatch the early-stop flag hit. Named, because
                    # "every world failed" against a rebuilt-Python/old-image pod
                    # is otherwise indistinguishable from a search defect.
                    else f"native_override_telemetry_unsupported: {detail}"
                    if config.override_telemetry and isinstance(error, TypeError)
                    else detail
                )
                record_refusal("crate.model_search", error, witness=dict(
                    engine_state=record["state_str"], native_world_seed=record["seed"]))
                if native_invocation_started:
                    # The native call occurred but did not produce a receipt we
                    # can trust.  Keep the boundary facts and bounded reason;
                    # never invent its completed work, timing, or visits.  A
                    # later healthy world must not erase this failed attempt
                    # from a deadline qualification record.
                    native_time_budget_invocations.append(
                        {
                            "status": "refused",
                            "world_seed": int(record["seed"]),
                            "multiplicity": weight,
                            "requested_iterations": expected_requested_iterations,
                            "time_budget_ms": time_budget_ms,
                            "refusal": reason,
                        }
                    )
                # Unsafe renderer branches abort the native world before a
                # chance outcome can be silently omitted from its expectation.
                # The native report is unavailable on that error path, so
                # retain the same observability counter at the fallback seam.
                if "attribution-unsafe renderer branch rejected before" in reason:
                    self.stats.attribution_unsafe_renders += weight
                # RECORD THE FAILURE REASON FIRST. `_absorb_aborted_lossy_subcases` is
                # written to swallow everything a malformed payload can throw, and its
                # own docstring says an escape would propagate out of `decide()` -- but
                # "written to" is not "proven to", and the ordering costs nothing. With
                # the absorb first, any escape loses this world's `world_failure_reasons`
                # entry, and those keys are a measurement contract compared across eras:
                # the fallback would be undercounted rather than merely undiagnosed, so
                # the failure mode would be a wrong number instead of a missing one.
                # Reason first, diagnostics second, is strictly fail-safer.
                #
                # WEIGHTED by the collapse multiplicity, for the same reason the depth
                # samples below are, and to keep the measurement contract this comment
                # invokes: this is a per-WORLD event whose denominators --
                # `worlds_attempted` and `worlds_constructed` -- are still counted per
                # DRAW. A refusal is deterministic in the state, so EVERY draw of an
                # aborting completion aborts; counting the abort once per SEARCH would
                # deflate these keys by the duplicate multiplicity while their
                # denominators kept the old unit, silently shifting
                # `world_search_abort_rate` and every cross-era ranking the
                # fallback-burndown campaign builds on them.
                self.stats.world_failure_reasons[f"crate_search: {reason}"] += weight
                # ... and everything ELSE the world observed before it aborted, which
                # this seam used to discard wholesale.
                self._absorb_aborted_lossy_subcases(error)
                if config.policy_opponent or config.record_joint_actions or config.selection == "regret":
                    finalize_time_budget()
                    if config.policy_opponent:
                        _note_policy_opponent_refusal(error)
                    raise EngineSearchWitnessError(
                        f"{'policy opponent' if config.policy_opponent else 'regret selection' if config.selection == 'regret' else 'joint-action measurement'} world refused (chance seed={record['seed']}): {reason}"
                    ) from error
                return None
            # Invocation-level counters reflect actual compute. A stopped
            # world that is conservatively replayed at full budget counts both
            # invocations; worlds_searched is updated only for final records.
            self.stats.total_iterations += int(report["iterations"])
            no_completed_batch = (
                decision_deadline is not None and int(report["iterations"]) == 0
            )
            native_budget_exhausted = native_budget_exhausted or bool(
                report.get("time_budget_exhausted", False)
            )
            self.stats.model_evals += int(report["model_evals"])
            if config.policy_opponent:
                self.stats.policy_opponent_invocations += 1
                self.stats.policy_opponent_evals += report["policy_opponent_evals"]
                self.stats.policy_opponent_provider_calls += report["policy_opponent_provider_calls"]
                self.stats.policy_opponent_samples += report["policy_opponent_samples"]
                self.stats.policy_opponent_wall_seconds += report["policy_opponent_s"]
            # Reached depth, same accumulation the hp_fraction path already does.
            # Without this the model path -- the one every strength campaign runs
            # -- reports nothing about whether the depth CAP was ever binding, so
            # a flat depth ladder cannot be distinguished from a ladder whose
            # rungs all built the same undersized tree. Per WORLD, like the
            # hp_fraction path: depth_reached_samples counts worlds, not decisions.
            reached = report.get("max_depth_reached")
            if reached is not None:
                reached = int(reached)
                self.stats.depth_reached_samples += weight
                self.stats.depth_reached_sum += reached * weight
                self.stats.depth_reached_histogram[reached] += weight
                self.stats.depth_reached_max = max(self.stats.depth_reached_max, reached)
            # OCCUPANCY, which is a different question from the max above and the one the
            # saturation gate actually needs. `max_depth_reached` is satisfied by a single
            # deep line, so a ceiling share computed from it means "the ceiling was
            # REACHABLE", not "the depth is filled" -- measured on this campaign at a gate
            # that fired on only 14-16% of turns. `depth_occupancy[d]` counts traversals
            # that opened a decision node at depth d, so ONE search at the cap yields the
            # whole profile and the saturating depth is a read rather than a scan.
            occ = report.get("depth_occupancy")
            if isinstance(occ, list) and occ:
                for depth, count in enumerate(occ):
                    if count:
                        self.stats.depth_occupancy[depth] += int(count) * weight
                record["_depth_occupancy"] = [int(c) for c in occ]
            # Crate-measured phase walls are per-INVOCATION compute, exactly like
            # iterations/model_evals above: a conservatively replayed world spent
            # that encode/model/tree time twice and must report it.
            self.stats.encode_wall_seconds += float(report.get("encode_s") or 0.0)
            self.stats.model_wall_seconds += float(report.get("model_s") or 0.0)
            self.stats.tree_wall_seconds += float(report.get("tree_s") or 0.0)
            self.stats.fold_clone_wall_seconds += float(report.get("fold_clone_s") or 0.0)
            self.stats.render_wall_seconds += float(report.get("render_s") or 0.0)
            self.stats.fold_advance_wall_seconds += float(report.get("fold_advance_s") or 0.0)
            self.stats.tensor_wall_seconds += float(report.get("tensor_s") or 0.0)
            self.stats.action_map_wall_seconds += float(report.get("action_map_s") or 0.0)
            self.stats.row_input_wall_seconds += float(report.get("row_input_s") or 0.0)
            self.stats.products_wall_seconds += float(report.get("products_s") or 0.0)
            self.stats.row_write_wall_seconds += float(report.get("row_write_s") or 0.0)
            self.stats.lossy_renders += int(report.get("lossy_renders") or 0)
            self._absorb_lossy_subcases(report)
            self.stats.attribution_unsafe_renders += int(
                report.get("attribution_unsafe_renders") or 0
            )
            reported_prior_fallbacks = report.get("prior_fallbacks") or 0
            if (
                type(reported_prior_fallbacks) is not int
                or reported_prior_fallbacks < 0
            ):
                raise EngineSearchWitnessError(
                    "native_prior_fallbacks_invalid: aggregate must be a non-negative integer"
                )
            root_prior_fallbacks = report.get("root_prior_fallbacks")
            branch_prior_fallbacks = report.get("branch_prior_fallbacks")
            if root_prior_fallbacks is None and branch_prior_fallbacks is None:
                # A pre-split native report cannot demonstrate that its
                # fallbacks were only interior. Charge any nonzero legacy
                # aggregate to the root conservatively; source-isolated
                # strength comparisons require the explicit split instead.
                root_prior_fallbacks = reported_prior_fallbacks
                branch_prior_fallbacks = 0
            elif root_prior_fallbacks is None or branch_prior_fallbacks is None:
                raise EngineSearchWitnessError(
                    "native_prior_fallback_scope_incomplete: root and branch counters "
                    "must be reported together"
                )
            if (
                type(root_prior_fallbacks) is not int
                or root_prior_fallbacks < 0
                or type(branch_prior_fallbacks) is not int
                or branch_prior_fallbacks < 0
                or root_prior_fallbacks + branch_prior_fallbacks != reported_prior_fallbacks
            ):
                raise EngineSearchWitnessError(
                    "native_prior_fallback_scope_invalid: aggregate must equal root plus branch"
                )
            # Normalize the legacy aggregate-only shape for later
            # decision-local projection.  The native source report remains the
            # authority at this boundary; below it, every completed report has
            # an explicit scoped zero rather than forcing the ledger to guess.
            report["root_prior_fallbacks"] = root_prior_fallbacks
            report["branch_prior_fallbacks"] = branch_prior_fallbacks
            branch_reason_counts = report.get("branch_prior_fallback_reasons")
            if branch_reason_counts is not None:
                if not isinstance(branch_reason_counts, Mapping) or set(
                    branch_reason_counts
                ) != BRANCH_PRIOR_FALLBACK_REASON_VALUES:
                    raise EngineSearchWitnessError(
                        "native_branch_prior_fallback_reasons_invalid: "
                        "expected the complete native reason vocabulary"
                    )
                if any(
                    type(count) is not int or count < 0
                    for count in branch_reason_counts.values()
                ) or sum(branch_reason_counts.values()) != branch_prior_fallbacks:
                    raise EngineSearchWitnessError(
                        "native_branch_prior_fallback_reasons_invalid: "
                        "reason counts must be non-negative and sum to branch fallbacks"
                    )
            self.stats.prior_fallbacks += reported_prior_fallbacks
            self.stats.root_prior_fallbacks += root_prior_fallbacks
            self.stats.branch_prior_fallbacks += branch_prior_fallbacks
            if branch_reason_counts is not None:
                self.stats.branch_prior_fallback_reasons.update(
                    {
                        reason: count
                        for reason, count in branch_reason_counts.items()
                        if count
                    }
                )
            branch_unmapped_action_witness = report.get(
                "branch_prior_unmapped_action_witness"
            )
            if branch_unmapped_action_witness is not None:
                branch_unmapped_action_witness = _validated_branch_prior_unmapped_action_witness(
                    branch_unmapped_action_witness
                )
                if branch_reason_counts is None or _branch_prior_unmapped_action_witness_nodes(
                    branch_unmapped_action_witness
                ) != branch_reason_counts["unmapped_action"]:
                    raise EngineSearchWitnessError(
                        "native_branch_prior_unmapped_action_witness_invalid: "
                        "witness nodes must equal classified unmapped-action fallbacks"
                    )
                report["branch_prior_unmapped_action_witness"] = branch_unmapped_action_witness
            allowed_lost_active_permutation_root_fallback = False
            allowed_lost_active_permutation_opponent_prior_omission = False
            if config.use_opponent_priors:
                expected_order_status = record.get("_opponent_request_order_status")
                if expected_order_status not in OPPONENT_REQUEST_ORDER_STATUS_VALUES:
                    raise EngineSearchWitnessError(
                        "opponent_request_order_status_missing_at_python_boundary"
                    )
                reported_order_status = report.get("opponent_request_order_status")
                if reported_order_status != expected_order_status:
                    raise EngineSearchWitnessError(
                        "native_opponent_request_order_status_mismatch: "
                        f"expected {expected_order_status!r}, got {reported_order_status!r}"
                    )
                opponent_prior_root_eligible = report.get(
                    "opponent_prior_root_eligible"
                )
                if type(opponent_prior_root_eligible) is not bool:
                    raise EngineSearchWitnessError(
                        "native_opponent_prior_root_eligible_missing_or_invalid"
                    )
                opponent_prior_root_assessment = report.get(
                    "opponent_prior_root_assessment"
                )
                if opponent_prior_root_assessment not in {
                    "unassessed",
                    "disabled",
                    "no_choice",
                    "missing_opponent_head",
                    "eligible",
                }:
                    raise EngineSearchWitnessError(
                        "native_opponent_prior_root_assessment_missing_or_invalid"
                    )
                if opponent_prior_root_eligible != (
                    opponent_prior_root_assessment == "eligible"
                ):
                    raise EngineSearchWitnessError(
                        "native_opponent_prior_root_assessment_eligibility_mismatch"
                    )
                self.stats.opponent_request_order_statuses[reported_order_status] += 1
                if root_prior_fallbacks:
                    self.stats.opponent_request_order_root_fallback_statuses[
                        reported_order_status
                    ] += root_prior_fallbacks
                # An unresolvable public active permutation is not evidence
                # that the model's acting policy, the action map, or a
                # resolved opponent order failed *only when native proves the
                # opponent had no root choice to price*.  In that case native
                # has historically represented the same harmless omission in
                # two ledgers: either zero root fallbacks, or one unclassified
                # root fallback. The latter is seed-2026092006's concrete
                # form. A boolean eligibility bit is not enough here: false
                # also used to mean unassessed or a missing opponent head.
                # All other statuses -- including a parser/walk error -- stay
                # terminal for a registered experiment.
                allowed_lost_active_permutation_root_fallback = (
                    config.allow_lost_active_permutation_opponent_root_fallback
                    and expected_order_status == "lost_active_permutation"
                    and reported_order_status == "lost_active_permutation"
                    and opponent_prior_root_assessment == "no_choice"
                    and root_prior_fallbacks == 1
                    and report.get("root_prior_fallback_reason") is None
                )
                # A lost active permutation does not always mean native search
                # attempted and failed to gather opponent priors. When the
                # opponent has no real root choice, it has no prior to apply;
                # zero root fallbacks is then the correct ledger. The native
                # eligibility witness keeps this from hiding a failed gather or
                # any acting-seat failure.
                allowed_lost_active_permutation_opponent_prior_omission = (
                    config.allow_lost_active_permutation_opponent_prior_omission
                    and expected_order_status == "lost_active_permutation"
                    and reported_order_status == "lost_active_permutation"
                    and opponent_prior_root_assessment == "no_choice"
                    and root_prior_fallbacks == 0
                    and report.get("root_prior_fallback_reason") is None
                )
                if allowed_lost_active_permutation_opponent_prior_omission:
                    self.stats.opponent_request_order_root_omission_statuses[
                        reported_order_status
                    ] += 1
                if (
                    reported_order_status != "resolved"
                    and root_prior_fallbacks < 1
                    and not allowed_lost_active_permutation_opponent_prior_omission
                ):
                    raise EngineSearchWitnessError(
                        "native_opponent_request_order_refusal_not_counted_at_root: "
                        f"status={reported_order_status!r} "
                        f"battle={getattr(context, 'battle_id', '?')} "
                        f"round={getattr(context, 'decision_round_index', '?')} "
                        f"seat={getattr(context, 'player_id', '?')}"
                        + (
                            " order_failure_witness=" + json.dumps(
                                record["_opponent_order_failure_witness"],
                                sort_keys=True, separators=(",", ":"),
                            )
                            if record.get("_opponent_order_failure_witness") is not None
                            else ""
                        )
                    )
            if (
                config.strict_fallbacks
                and root_prior_fallbacks
                and not allowed_lost_active_permutation_root_fallback
            ):
                reason = report.get("root_prior_fallback_reason")
                if not isinstance(reason, str) or not reason:
                    order_status = report.get("opponent_request_order_status")
                    reason = (
                        f"opponent_order_{order_status}"
                        if isinstance(order_status, str) and order_status
                        else "unclassified_root_prior_fallback"
                    )
                raise EngineSearchFallbackError(
                    "engine-search root-prior fallback: "
                    f"battle={getattr(context, 'battle_id', '?')} "
                    f"round={getattr(context, 'decision_round_index', '?')} "
                    f"seat={getattr(context, 'player_id', '?')} reason={reason} "
                    f"count={root_prior_fallbacks}"
                    + (
                        " order_failure_witness=" + json.dumps(
                            record["_opponent_order_failure_witness"],
                            sort_keys=True, separators=(",", ":"),
                        )
                        if record.get("_opponent_order_failure_witness") is not None
                        else ""
                    )
                )
            # Per-INVOCATION like the phase walls above: a conservatively
            # replayed world collided that many times twice and must report it.
            # `.get(...) or 0` keeps a pre-collision-counter wheel readable.
            for field_name in (
                "collision_rounds",
                "collision_pending_rounds",
                "collision_selections",
                "collision_joint_repeats",
                "collision_self_repeats",
                "collision_opponent_repeats",
                "collision_traversals",
                "collision_leaf_repeats",
            ):
                setattr(
                    self.stats,
                    field_name,
                    getattr(self.stats, field_name) + int(report.get(field_name) or 0),
                )
            if no_completed_batch:
                # The native core may have completed root-prior work before it
                # reached the deadline seam, even though it completed no full
                # traversal batch. Keep that real model/phase/fallback cost in
                # the run ledger, but do not turn a root-only tree into a world
                # aggregate or demand rollout witnesses for leaves that do not
                # exist.
                budget_skipped_worlds += weight
                native_budget_exhausted = True
                return None
            # THE ROLLOUT WITNESS, absorbed here rather than nowhere. Every field
            # below was already in the report and was already being read on the
            # SEQUENTIAL path; on this one -- the path the arbiter runs, and the only
            # path where priors are on -- the whole ledger was dropped on the floor.
            #
            # `report[...]` and not `.get(..., 0)`: a missing key here is a crate that
            # engaged the seam and did not report what it did, which must refuse
            # rather than default to a zero that reads as "no fallbacks". This is the
            # opposite of the `.get(...) or 0` used for the collision family above,
            # and deliberately so -- those tolerate an OLDER wheel, whereas the seam's
            # own columns are emitted by the very code that priced the leaves, so
            # their absence cannot be a version skew.
            if rollout_leaf_eval:
                # ONE SOURCE for the refusal and the accumulation below. These were
                # two hand-written literals over the same field set, and neither was
                # pinned -- which is why dropping `rollout_encode_skipped` from the
                # refusal list survived a mutation round: the sibling copy kept
                # accumulating it, so nothing observable changed.
                missing = [
                    key for key in ROLLOUT_LEAF_REPORT_FIELDS if key not in report
                ]
                if missing:
                    raise EngineSearchWitnessError(
                        "the config asked for the rollout arm and the native report "
                        f"carries no {', '.join(missing)}. Either the seam did not "
                        "engage -- in which case these leaves were priced by the "
                        "MODEL and the decision is a raw-arm decision wearing the "
                        "arm's config -- or the wheel predates the seam. Both are "
                        "refusals: a rollout number cannot be read off a search that "
                        "ran no rollouts."
                    )
                mode = str(report["rollout_leaf_mode"])
                rollout_modes[mode] += weight
                rollout_ledger["worlds"] += weight
                # The SHARD-level ledger, in the same pass and the same unit. Two
                # surfaces from one datum, which this module has been burned by
                # before (`root_q_gap_sum` vs its histogram) -- so they are written
                # together rather than in two places that can drift.
                self.stats.rollout_leaf_modes[mode] += weight
                self.stats.rollout_leaf_worlds += weight
                for source, stat_name in ROLLOUT_LEAF_REPORT_FIELDS.items():
                    if stat_name is None:
                        # The pricer NAME, absorbed above into `rollout_leaf_modes`.
                        continue
                    value = int(report[source])
                    rollout_ledger[source] += value
                    setattr(
                        self.stats, stat_name, getattr(self.stats, stat_name) + value
                    )
            if rollout_leaf_shadow:
                # Do not fold this into the rollout-arm ledger: that ledger
                # means "these values drove backup" while shadow rollouts must
                # never drive selection or backup.  Preserve one native report
                # per invocation; duplicate belief weighting has already been
                # spent in the fixed-work tree and must not duplicate labels.
                model_rollout_shadow_reports.append(report)
            return report

        for world, state in worlds:
            self._bind_capture_world(world, state)
            opponent_order_resolution = opponent_request_order_resolution(
                context,
                world.party_species["p2" if context.player_id == "p1" else "p1"],
                **({"sampled_own_party": True} if config.policy_opponent else {}),
                **({"capture_failure_witness": True}
                   if config.use_opponent_priors and config.strict_fallbacks else {}),
            )
            ctx_payload: dict[str, Any] = {
                "p1": list(world.party_species["p1"]),
                "p2": list(world.party_species["p2"]),
                "turn": turn,
                # Construction-only provenance for a root Toxic zero.
                # The leaf context consumes this outside model metadata.
                "toxic_stage_zero_after_upkeep": _root_toxic_zero_after_upkeep_attestation(
                    replay
                ),
            }
            if opponent_order_resolution.order is not None:
                ctx_payload["opponent_request_order"] = list(
                    opponent_order_resolution.order
                )
            if config.use_opponent_priors:
                # An opponent-prior run is invalid unless the native report
                # echoes this exact source-derived outcome.  The flag-off path
                # deliberately sends no new byte through the native boundary.
                ctx_payload["opponent_request_order_status"] = (
                    opponent_order_resolution.status
                )
            ctx_json = json.dumps(ctx_payload)
            world_seed = rng.getrandbits(63)
            side_key = (
                "side_one"
                if world.slot_sides[context.player_id] == "side_one"
                else "side_two"
            )
            record: dict[str, Any] = {
                "state_str": state.to_string(),
                "ctx_json": ctx_json,
                "seed": world_seed,
                "side_key": side_key,
            }
            if current():
                record["world_spec"] = capture_snapshot(world.spec)
                origin = getattr(self, "_capture_world_origins", {}).get(id(world))
                if origin is None:
                    raise ValueError("scientific model world lacks construction-time capture origin")
                record["capture_origin"] = capture_snapshot(origin)
            if config.use_opponent_priors:
                record["_opponent_request_order_status"] = (
                    opponent_order_resolution.status
                )
                if opponent_order_resolution.failure_witness is not None:
                    # Python-only failure evidence. Do not change native model
                    # inputs, the status vocabulary, or any successful search.
                    record["_opponent_order_failure_witness"] = dict(
                        opponent_order_resolution.failure_witness
                    )
            if config.policy_opponent:
                if opponent_order_resolution.order is None:
                    raise EngineSearchWitnessError(
                        "policy opponent public request order refused: "
                        + opponent_order_resolution.status
                    )
                record["_policy_opponent_request_order"] = opponent_order_resolution.order
            # CONCENTRATE duplicate belief completions instead of skipping them.
            #
            # Two worlds with the same serialized state, context and seat are one
            # hypothesis drawn twice. It is tempting to search it once and reuse
            # the answer, but that is WRONG about what the duplicate searches
            # were doing: the per-world seed drives chance-node sampling
            # (model.rs -> tree.rs sample_branch_index), so repeated draws of one
            # completion are INDEPENDENT Monte-Carlo estimates whose average
            # reduces the variance of that completion's contribution. Skipping
            # them keeps the estimator unbiased but drops its effective sample
            # size from N to 1 and reinvests nothing -- a strength regression
            # bought with wall-clock, worst in exactly the fully-revealed case
            # where every draw is the same.
            #
            # So: search each unique completion ONCE at N x the sim budget, and
            # append N records carrying that report. Same total compute as
            # searching N times, same belief weighting (aggregation gives every
            # record weight 1, so N records weigh N), and one tree with N x S
            # sims dominates the average of N trees with S sims -- deeper, and
            # UCB gets to exploit the budget instead of restarting cold N times.
            cache_key = world_cache_key(record, side_key)
            duplicates.setdefault(cache_key, []).append(record)

        duplicate_groups = list(duplicates.items())
        # A completed native call may feed several belief records when duplicate
        # completions are collapsed.  Keep an invocation identity separate from
        # the collapse key: a stopped duplicate can later replay once per record,
        # and those replays are distinct trees even though they retain the same
        # collapse key for the belief accounting.
        native_invocation_serial = 0

        def record_branch_prior_fallback_event(
            report: Mapping[str, Any], *, belief_records: int, collapse_multiplicity: int
        ) -> None:
            """Store one completed native tree before any replay can replace it."""
            branch_prior_fallback_events.append(
                {
                    "native_invocation": native_invocation_serial,
                    "belief_records": belief_records,
                    "collapse_multiplicity": collapse_multiplicity,
                    "branch_prior_fallbacks": report["branch_prior_fallbacks"],
                    "reason_counts": (
                        None
                        if report.get("branch_prior_fallback_reasons") is None
                        else dict(report["branch_prior_fallback_reasons"])
                    ),
                    "unmapped_action_witness": report.get(
                        "branch_prior_unmapped_action_witness"
                    ),
                }
            )
        # Parallel dispatch gives each task both an independent native evaluator
        # and an independent immutable FoldState.  Results are always absorbed
        # in this original group order, preserving the aggregation and
        # cumulative-accounting order.  Fixed work can prebuild complete native
        # argument lists; a deadline cannot.  Its worker computes the remaining
        # decision wall immediately before calling native and returns that exact
        # receipt for source-order validation below.
        prefetched_reports: dict[tuple[str, str, str], _ParallelWorldPrefetch] = {}
        parallel_worker_count = 0
        parallel_invocation_count = 0
        parallel_mode: str | None = None
        parallel_deadline_dispatch = False
        if config.model_world_workers > 1 and len(duplicate_groups) > 1:
            parallel_worker_count = min(config.model_world_workers, len(duplicate_groups))
            try:
                handles = self._native_handles_for_model_world_workers()[
                    :parallel_worker_count
                ]
                if len(handles) != parallel_worker_count:
                    raise EngineSearchWitnessError(
                        "parallel world dispatch did not provide one native model per worker."
                    )
                available_handles: Queue = Queue()
                for handle in handles:
                    available_handles.put(handle)

                # Fold construction is part of the whole-decision wall.  Do it
                # before the worker pool so a clone/setup failure preserves the
                # established all-or-nothing setup taxonomy; the workers still
                # decline the native call if this preparation exhausted the
                # deadline.
                parallel_tasks: list[
                    tuple[
                        tuple[str, str, str],
                        Mapping[str, Any],
                        int | None,
                        Any,
                        list[Any] | None,
                    ]
                ] = []
                for cache_key, records in duplicate_groups:
                    multiplicity = len(records)
                    sims = config.search_sims * multiplicity if multiplicity > 1 else None
                    task_fold = pokezero_search.FoldState.from_payload(fold_payload)
                    # Fixed work keeps its established setup boundary: every
                    # native argument list is constructed before any task is
                    # submitted, so a setup failure remains a whole-decision
                    # setup fallback rather than a partial aggregate.  Deadline
                    # tasks must leave this slot empty because their budget is
                    # only valid at worker start.
                    fixed_search_args = (
                        native_search_args(
                            config,
                            records[0],
                            tables_json=self._tables_json,
                            root_inputs=root_inputs,
                            rust_fold=task_fold,
                            early_stop_min_sims=stop_floor,
                            sims=sims,
                            depth=None,
                            time_budget_ms=None,
                        )
                        if decision_deadline is None
                        else None
                    )
                    parallel_tasks.append(
                        (
                            cache_key,
                            records[0],
                            sims,
                            task_fold,
                            fixed_search_args,
                        )
                    )
            except Exception as error:  # noqa: BLE001 -- a setup failure is not a crash
                if current():
                    current().update(parallel_setup_records=[dict(r) for _, group in duplicate_groups for r in group],
                                     root_fold_payload=fold_payload)
                record_refusal("crate.model_world_parallel_setup", error)
                detail = (
                    _bounded_reason_detail(str(error).splitlines()[0])
                    if str(error)
                    else type(error).__name__
                )
                self.stats.world_failure_reasons[
                    f"model_world_parallel_setup: {type(error).__name__}: {detail}"
                ] += 1
                return self._fallback(context, rng, "model_world_parallel_setup_failed")

            def invoke_fixed_world(
                task: tuple[
                    tuple[str, str, str], Mapping[str, Any], int | None, Any, list[Any] | None
                ],
            ) -> _ParallelWorldPrefetch:
                _cache_key, _record, _sims, _task_fold, search_args = task
                handle = available_handles.get()
                try:
                    if search_args is None:
                        raise EngineSearchWitnessError(
                            "fixed-work parallel task omitted its prepared native arguments."
                        )
                    return _ParallelWorldPrefetch(
                        completed=True,
                        payload=json.loads(handle.search_batched_multi_encoded(
                            *search_args, **self._policy_opponent_native_kwargs(context, _record),
                            **native_selection_kwargs(config),
                            **native_training_kwargs(config),
                            **({"record_joint_actions": True} if config.record_joint_actions else {}))),
                        native_invocation_started=True,
                    )
                except Exception as error:  # preserve serial refusal taxonomy
                    return _ParallelWorldPrefetch(
                        completed=False,
                        payload=error,
                        native_invocation_started=True,
                    )
                finally:
                    available_handles.put(handle)

            def invoke_deadline_world(
                task: tuple[
                    tuple[str, str, str], Mapping[str, Any], int | None, Any, list[Any] | None
                ],
            ) -> _ParallelWorldPrefetch:
                _cache_key, record, sims, task_fold, fixed_search_args = task
                handle = available_handles.get()
                try:
                    # The only budget that native may receive is measured at the
                    # instant this queued task is about to start.  A task that
                    # waited behind a sibling therefore cannot revive an expired
                    # decision with the stale budget it had when the executor was
                    # populated.
                    assert decision_deadline is not None
                    if fixed_search_args is not None:
                        raise EngineSearchWitnessError(
                            "deadline parallel task carried fixed-work native arguments."
                        )
                    time_budget_ms = native_time_budget_at_call_seam()
                    if time_budget_ms is None:
                        return _ParallelWorldPrefetch(completed=False, skipped=True)
                    try:
                        search_args = native_search_args(
                            config,
                            record,
                            tables_json=self._tables_json,
                            root_inputs=root_inputs,
                            rust_fold=task_fold,
                            early_stop_min_sims=stop_floor,
                            sims=sims,
                            depth=None,
                            time_budget_ms=time_budget_ms,
                        )
                        policy_kwargs = self._policy_opponent_native_kwargs(context, record)
                        policy_kwargs.update(native_selection_kwargs(config))
                        policy_kwargs.update(native_training_kwargs(config))
                        if config.record_joint_actions:
                            policy_kwargs["record_joint_actions"] = True
                    except Exception as error:
                        # No native call occurred.  Keep the planned budget out
                        # of the invocation ledger, just like serial argument
                        # construction failures.
                        return _ParallelWorldPrefetch(
                            completed=False,
                            payload=error,
                            time_budget_ms=time_budget_ms,
                        )
                    # Argument construction is part of the outer decision
                    # clock.  The first read above only establishes that it is
                    # worthwhile to construct the positional ABI; it cannot
                    # authorize the native invocation itself.  Re-read at the
                    # call seam so slow construction or scheduler delay cannot
                    # start a new native search after the wall has expired.
                    # Refresh the final positional at that same seam: the
                    # receipt must record the budget actually handed to native,
                    # never the earlier construction budget.
                    time_budget_ms = native_time_budget_at_call_seam()
                    if time_budget_ms is None:
                        return _ParallelWorldPrefetch(completed=False, skipped=True)
                    if not search_args or not isinstance(search_args[-1], int):
                        return _ParallelWorldPrefetch(
                            completed=False,
                            payload=EngineSearchWitnessError(
                                "deadline parallel task omitted its final native deadline budget."
                            ),
                        )
                    search_args[-1] = time_budget_ms
                    try:
                        return _ParallelWorldPrefetch(
                            completed=True,
                            payload=json.loads(handle.search_batched_multi_encoded(*search_args, **policy_kwargs)),
                            time_budget_ms=time_budget_ms,
                            native_invocation_started=True,
                        )
                    except Exception as error:  # preserve serial refusal taxonomy
                        return _ParallelWorldPrefetch(
                            completed=False,
                            payload=error,
                            time_budget_ms=time_budget_ms,
                            native_invocation_started=True,
                        )
                finally:
                    available_handles.put(handle)

            if decision_deadline is None:
                invoke = invoke_fixed_world
                parallel_mode = "fixed_work"
            else:
                invoke = invoke_deadline_world
                parallel_mode = "deadline_remaining_budget"
                parallel_deadline_dispatch = True
            with ThreadPoolExecutor(max_workers=parallel_worker_count) as executor:
                outcomes = list(executor.map(invoke, parallel_tasks))
            prefetched_reports = {
                cache_key: outcome
                for (cache_key, _record, _sims, _fold, _fixed_args), outcome in zip(
                    parallel_tasks, outcomes, strict=True
                )
            }
            parallel_invocation_count = sum(
                outcome.native_invocation_started for outcome in outcomes
            )
            self.stats.model_world_parallel_dispatches += 1
            self.stats.model_world_parallel_invocations += parallel_invocation_count
        for group_index, (cache_key, records) in enumerate(duplicate_groups):
            multiplicity = len(records)
            lead = records[0]
            sims = None
            if multiplicity > 1:
                # The whole point: N draws of one completion buy N x the sims on
                # ONE tree, not N cold restarts. Total compute is unchanged.
                sims = config.search_sims * multiplicity
            ladder_sims = getattr(self, "_ladder_sims_override", None)
            if ladder_sims is not None:
                # The rung's PER-WORLD budget, still scaled by multiplicity so a
                # collapsed group keeps searching one tree at N x its share -- the
                # #1009 property, preserved under the ladder.
                sims = ladder_sims * multiplicity
            report = run_world(
                lead, stop_floor, sims, multiplicity,
                # getattr, not attribute access: the policy is constructed by
                # several paths in this codebase and its tests, and a ladder that
                # is not running must not require its scratch state to exist.
                depth=getattr(self, "_ladder_depth_override", None),
                prefetched=prefetched_reports.get(cache_key),
            )
            if report is None:
                # A deadline cannot become un-expired. Avoid even building the
                # later native request records once no remaining time exists on
                # the serial path.  Parallel deadline tasks that reached native
                # before the wall expired may complete out of order, so their
                # source-order receipts must still be absorbed rather than
                # discarded merely because the consumer is now past the wall.
                if (
                    decision_deadline is not None
                    and not parallel_deadline_dispatch
                    and time.perf_counter() >= decision_deadline
                ):
                    for _, remaining_records in duplicate_groups[group_index + 1:]:
                        budget_skipped_worlds += len(remaining_records)
                    break
                continue
            native_invocation_serial += 1
            record_branch_prior_fallback_event(
                report,
                belief_records=multiplicity,
                collapse_multiplicity=multiplicity,
            )
            # Both counters move ONLY on a search that returned a report, and
            # only together. Incrementing `worlds_collapsed` before the call --
            # where the sim scaling is decided -- broke the invariant below the
            # moment a collapsed group aborted: the failing group's records never
            # reach `worlds_searched`, so the difference went NEGATIVE (measured:
            # -2 for one aborting 3-group). Aborts are the common case for a
            # duplicated completion, not a corner one.
            self.stats.worlds_collapsed += multiplicity - 1
            self.stats.unique_worlds_searched += 1
            for record in records:
                # SHALLOW copy: the top-level dicts are distinct but nested
                # values -- notably report["side_one"], the visit list anyone
                # would realistically mutate -- are STILL SHARED between twins.
                # Safe today only because no consumer mutates a report in place
                # (the replay path rebinds record["report"]). Do not read this as
                # isolation; deepen it if that ever changes.
                record["report"] = dict(report)
                record["_collapse_key"] = cache_key
                record["_collapse_multiplicity"] = multiplicity
                world_runs.append(record)

        # Count each SEARCH once, not each record. Duplicate draws share one
        # search, so counting records attributed a stopped search's savings to
        # twins that were never issued -- measured at 120 simulations_saved
        # where the true figure was 40.
        stopped_runs = []
        _stopped_seen: set[Any] = set()
        for record in world_runs:
            if not bool(record["report"].get("early_stopped")):
                continue
            marker = record.get("_collapse_key")
            if marker in _stopped_seen:
                continue
            _stopped_seen.add(marker)
            stopped_runs.append(record)
        # WORLDS, matching meta["worlds_stopped"] and full_budget_replays.
        # Counting searches here under-reported by the collapse multiplicity --
        # the mirror of the 120-vs-40 over-count this dedupe fixed.
        self.stats.early_stop_triggered_worlds += sum(
            int(r.get("_collapse_multiplicity", 1)) for r in stopped_runs
        )
        if self._config.root_selector_shadow and stopped_runs:
            # The shadow contract names a FULL completed tree.  Its own config
            # sends no early-stop floor, so an `early_stopped` report here is a
            # stale or malformed native boundary, not a licence to inherit the
            # ordinary visit-max lock.  Returning any action while attaching a
            # Q-max comparison would falsely call a stopped prefix full-budget;
            # refuse the decision instead.  In the declared strict-fallback
            # run this raises, and even a diagnostic non-strict caller gets no
            # shadow denominator or recommendation from partial work.
            return self._fallback(context, rng, "root_selector_shadow_stopped_prefix")
        locked_choice: Optional[str] = None
        full_budget_replays = 0
        simulations_saved = 0
        replay_failed = False
        if stopped_runs:
            locked_choice = _locked_aggregate_choice(
                [(record["side_key"], record["report"]) for record in world_runs]
            )
            if locked_choice is not None and self._map_choices(
                context, Counter({locked_choice: 1.0})
            ) is None:
                locked_choice = None
            if locked_choice is not None:
                simulations_saved = sum(
                    int(record["report"].get("remaining_iterations") or 0)
                    for record in stopped_runs
                )
                self.stats.early_stop_accepted_decisions += 1
                self.stats.early_stop_sims_saved += simulations_saved
            else:
                # Per-world STOP does not by itself preserve the normalized
                # aggregate across belief worlds. Replay only stopped worlds
                # at full budget; this is intentionally fail-open to the
                # pre-feature behavior in ambiguous cases.
                #
                # NOT COLLAPSED, deliberately: this walks RECORDS, so an N-group
                # replays N times at the base budget rather than once at N x it.
                # That is the pre-feature behaviour exactly -- which is the point
                # of a fail-open path -- and it keeps `full_budget_replays`
                # counting records like `worlds_stopped` does. The cost is N
                # identical searches on an ambiguous stop; measured and accepted
                # rather than silently inherited. Collapsing here would also have
                # to re-derive the weight for the depth samples, which is the bug
                # the replay-weight test above pins.
                final_runs: list[dict[str, Any]] = []
                for record in world_runs:
                    if not record["report"].get("early_stopped"):
                        final_runs.append(record)
                        continue
                    full_budget_replays += 1
                    # The RUNG's allocation, not the configured cap. Passing
                    # neither ran the replay at the total budget per world AND at
                    # the depth cap -- a depth the ladder had not licensed -- and
                    # those reports then fed the saturation test, handing the
                    # ladder a forged licence to deepen. Found in review.
                    # `rung_sims` ALONE, with no multiplicity factor. This loop
                    # walks RECORDS, so an N-group is replayed N times -- the
                    # multiplicity is already spent by the iteration. Scaling each
                    # replay by it as well cost N^2 x rung_sims for one group: at
                    # a 4,096 rung and a 3-group, 36,864 sims against an intended
                    # 12,288, i.e. 2.25x the whole decision's budget, and the
                    # oversized trees then fed the saturation test and re-forged
                    # the licence F3 removed. Found by review of the F3 fix.
                    rung_sims = getattr(self, "_ladder_sims_override", None)
                    report = run_world(
                        record,
                        0,
                        sims=rung_sims,
                        depth=getattr(self, "_ladder_depth_override", None),
                    )
                    if report is None:
                        replay_failed = True
                        break
                    native_invocation_serial += 1
                    record_branch_prior_fallback_event(
                        report,
                        belief_records=1,
                        collapse_multiplicity=1,
                    )
                    record["report"] = report
                    final_runs.append(record)
                world_runs = final_runs
                self.stats.early_stop_full_budget_replays += full_budget_replays
        # THE LADDER'S SIGNALS. Two, each answering the question its own axis can
        # act on.
        #
        # NOT `_locked_aggregate_choice`: that predicate compares the visit
        # leader's edge against UNSPENT simulations, which is right where the
        # early-stop path uses it -- mid-search, at a batch boundary. Here the rung
        # has run to completion, `remaining` is 0, and it degenerates to "is there a
        # unique leader": measured at 447 of 447 canary decisions, which pinned the
        # ladder to its floor.
        #
        # * SATURATION licenses DEPTH, and nothing else does. A deeper search that
        #   did not fill the shallower depth explores its new plies too thinly to
        #   back them up and can be worse than the depth beneath it.
        # * AGREEMENT licenses dropping a WORLD. Once every world's leader agrees,
        #   more draws of that belief cannot buy information, so the budget is
        #   better spent concentrating what remains.
        self._ladder_worlds_agree = True
        # SATURATION: the share of this rung's worlds whose tree reached the depth
        # ceiling. D-1, not the cap: `depth_reached == cap` is unreachable by
        # construction (tree.rs:487/553), so a saturated depth-6 search reports 5.
        ceiling = max(
            0,
            int(getattr(self, "_ladder_depth_override", None) or config.search_depth) - 1,
        )
        reached = [
            int(r["report"]["max_depth_reached"])
            for r in world_runs
            if r.get("report", {}).get("max_depth_reached") is not None
        ]
        self._ladder_saturated = bool(reached) and (
            sum(1 for x in reached if x >= ceiling) / len(reached)
        ) >= float(config.ladder_saturation)
        if world_runs:
            # PER-WORLD LEADERS, not an aggregate. Aggregating first would let one
            # world's landslide hide two others' disagreement, and disagreement is
            # the whole signal: it says another draw of this belief can still change
            # the answer. `_world_visit_shares` normalises within each world so a
            # collapsed group, searched at multiplicity x sims, does not outvote the
            # rest on budget alone. A world whose report is unreadable is SKIPPED,
            # never counted as agreeing.
            per_world_leaders: list[str] = []
            for record in world_runs:
                side = _world_visit_shares(record["side_key"], record["report"])
                if side is None:
                    continue
                per_world_leaders.append(max(side, key=lambda m: side[m]))
            if per_world_leaders:
                self._ladder_worlds_agree = len(set(per_world_leaders)) <= 1
        self.stats.search_wall_seconds += time.perf_counter() - search_started

        if budget_skipped_worlds:
            # `_search` charged every constructed world before it knew which
            # ones a deadline would defer. Remove only those from the abort
            # denominator: a deadline is a policy budget result, not a native
            # search failure.
            # Normal decisions were charged by `_search` before entering this
            # method. Direct probe callers deliberately bypass that outer
            # accounting, so never fabricate a negative abort denominator when
            # they exercise only the native boundary.
            self.stats.world_search_attempts = max(
                0, self.stats.world_search_attempts - budget_skipped_worlds
            )
            self.stats.model_time_budget_skipped_worlds += budget_skipped_worlds
        # A prefix means the model tree itself was truncated.  It is deliberately
        # distinct from a deadline that expires later while mapping/telemetry is
        # finishing: the latter is still a full tree, but its whole-decision wall
        # witness must report the overrun honestly.
        deadline_tree_prefix = bool(budget_skipped_worlds or native_budget_exhausted)

        if replay_failed:
            return self._fallback(
                context,
                rng,
                "early_stop_replay_failed",
                engine_mcts_extra=time_budget_fallback_extra(),
            )
        worlds_searched_here = len(world_runs)
        if not worlds_searched_here:
            _, _, budget_exhausted = finalize_time_budget()
            if decision_deadline is not None and budget_exhausted:
                return self._fallback(
                    context,
                    rng,
                    "model_time_budget_no_completed_worlds",
                    engine_mcts_extra=time_budget_fallback_extra(),
                )
            return self._fallback(
                context,
                rng,
                "crate_search_failed",
                engine_mcts_extra=time_budget_fallback_extra(),
            )
        self.stats.worlds_searched += worlds_searched_here
        aggregated: Counter[str] = Counter()
        for record in world_runs:
            entries = record["report"][record["side_key"]]
            total = max(sum(entry["visits"] for entry in entries), 1)
            for entry in entries:
                aggregated[entry["move"]] += entry["visits"] / total
        # Both counters are accumulated ONCE, above the loop. This block used to also
        # bump ``stats.worlds_searched`` and ``worlds_searched_here`` per record and
        # re-add the wall interval after the loop, so model-mode telemetry reported
        # every world twice and roughly twice the search time (the same interval, both
        # times measured from ``search_started``). The hp_fraction paths never had it.
        # Scores were never affected — nothing here feeds ``aggregated``.

        if not worlds_searched_here:
            return self._fallback(context, rng, "crate_search_failed")
        choice_weights = (
            Counter({locked_choice: 1.0}) if locked_choice is not None else aggregated
        )
        action_index = self._map_choices(context, choice_weights)
        if action_index is None:
            return self._fallback(
                context,
                rng,
                "choices_unmapped",
                engine_mcts_extra=time_budget_fallback_extra(),
            )
        self.stats.searched_decisions += 1
        # AFTER `searched_decisions`, so the two counters this telemetry
        # partitions can never be incremented on different sets of decisions.
        override = (
            self._record_root_telemetry(
                context,
                world_runs,
                branch_prior_fallback_events,
                aggregated,
                action_index,
            )
            if config.override_telemetry
            else None
        )
        # Mapping and root telemetry are part of the same live decision, so
        # collect the deadline witness only after both complete.
        finalize_time_budget()
        # THE WITNESS TRAVELS WITH THE DECISION, and the run-level ledger with the
        # shard. Both, not either: the per-decision row is what a turn-level reading
        # joins on, and the shard aggregate is where `rollout_fallback_fraction`
        # becomes a column a campaign can sort by. Built here, one level up from
        # `run_world`, because the unit is the DECISION -- the same reason
        # `aggregated_choices` is built here.
        rollout_witness = (
            self._rollout_leaf_witness(rollout_modes, rollout_ledger)
            if rollout_leaf_eval
            else None
        )
        model_rollout_shadow = (
            aggregate_model_rollout_shadow(model_rollout_shadow_reports)
            if rollout_leaf_shadow
            else None
        )
        metadata = {
            "engine_mcts": {
                "leaf_eval": "model",
                **({"training_targets": self._training_targets(
                    context, world_runs,
                    complete=(len(world_runs) == len(worlds)
                              and not deadline_tree_prefix and locked_choice is None),
                )} if config.record_training_targets else {}),
                **({"selection": "regret"} if config.selection == "regret" else {}),
                **({"joint_actions": {
                    "scope": "per_native_invocation_without_belief_reweighting",
                    "native_invocations": joint_action_invocations,
                }} if config.record_joint_actions else {}),
                **({"policy_opponent": {
                    "mode": "own_policy_callback", "seed_root": config.policy_opponent_seed,
                    "seed_derivation": "sha256-domain-separated-v1",
                    "native_invocations": policy_opponent_invocations,
                }} if config.policy_opponent else {}),
                "worlds_searched": worlds_searched_here,
                # Per-decision denominator. A decision that searched 1 of 4
                # constructed worlds is NOT a fallback and so is invisible in
                # `fallback_rate`, but its belief aggregate rests on a
                # quarter of the sampled hypotheses. Carrying the
                # denominator per decision is what lets a shard tell a
                # healthy decision from a barely-survived one.
                "worlds_constructed": len(worlds),
                "aggregated_choices": {
                    choice: round(weight, 4) for choice, weight in aggregated.most_common()
                },
                "aggregated_choices_basis": (
                    "deadline_prefix"
                    if deadline_tree_prefix
                    else "stopped_prefix"
                    if locked_choice is not None
                    else "full_budget"
                ),
                **(
                    {
                        "world_parallelism": {
                            "workers": parallel_worker_count,
                            "native_invocations": parallel_invocation_count,
                            "independent_native_models": parallel_worker_count,
                            "mode": parallel_mode,
                        }
                    }
                    if parallel_worker_count
                    else {}
                ),
                "early_stop": {
                    "enabled": config.early_stop,
                    # WORLDS, not searches: full_budget_replays counts
                    # records, so counting searches here put the two on
                    # different denominators for the same event.
                    "worlds_stopped": sum(
                        int(r.get("_collapse_multiplicity", 1)) for r in stopped_runs
                    ),
                    "aggregate_locked": locked_choice is not None,
                    "locked_choice": locked_choice,
                    "full_budget_replays": full_budget_replays,
                    "simulations_saved": simulations_saved,
                },
                **(
                    {"time_budget": time_budget_metadata()}
                    if decision_deadline is not None
                    else {}
                ),
                # Present only with the flag on, so a flag-off decision's
                # metadata is exactly what it has always been. The shard's
                # aggregate lives in `policy_stats`; this is the per-decision
                # row, which is what the fork probe forks on.
                **({"override": override} if override is not None else {}),
                # This is deliberately a second view of the same completed tree,
                # not a selector replacement.  Keeping it beside (rather than
                # inside) the raw-prior override block makes the two questions
                # legible to downstream consumers: model-vs-search and
                # visit-max-vs-Q-max have different denominators.
                **(
                    {"root_selector_shadow": override["root_selector_shadow"]}
                    if config.root_selector_shadow and override is not None
                    else {}
                ),
                # Same rule, and the same reason the crate's own seam columns are
                # appended rather than always emitted: with the arm off there is
                # no `rollout_leaf` key, so a production decision's metadata is
                # exactly what it was before this seam existed. `is not None`,
                # never truthiness -- see the guard, which refuses an empty
                # witness rather than letting it be omitted as falsey.
                **({"rollout_leaf": rollout_witness} if rollout_witness is not None else {}),
                **(
                    {"model_rollout_shadow": model_rollout_shadow}
                    if model_rollout_shadow is not None
                    else {}
                ),
            }
        }
        # AND THE RUN REFUSES IF THE TWO DISAGREE. This call is what makes a missing
        # witness LOUD instead of silent, and it is placed after the metadata is
        # complete and before the decision escapes -- there is no later stage at
        # which the measurement could be recovered, because `run_world`'s reports go
        # out of scope with this frame.
        require_rollout_leaf_witness(metadata, rollout_leaf_eval=rollout_leaf_eval)
        return PolicyDecision(
            action_index=action_index,
            policy_id=self.policy_id,
            metadata=metadata,
        )

    def _rollout_leaf_witness(
        self, modes: Mapping[str, int], ledger: Mapping[str, int]
    ) -> dict[str, Any]:
        """This decision's rollout provenance, in the units a reader needs.

        A NAMED METHOD, not an inline dict literal, for the reason the module
        already records for `_notify_world_observer`: deleting a named method is a
        mutation a battery can apply and kill, while an inline block buried in a
        400-line method is the shape that survives untouched. Given the class this
        fixes was *absent code*, the shape that makes a deletion detectable is worth
        the indirection.
        """

        rollouts_run = int(ledger["rollouts_run"])
        cap = int(ledger["rollout_cap_hits"])
        dead = int(ledger["rollout_dead_ends"])
        denominator = max(rollouts_run, 1)
        return {
            # WHICH PRICER, per world. The field whose absence made an arm decision
            # and a raw-arm decision the same row.
            "rollout_leaf_modes": dict(sorted(modes.items())),
            "rollout_leaf_worlds": int(ledger["worlds"]),
            # THE COST LEDGER, so every downstream estimate is (measured rate) x
            # (count) with both factors present in the artifact.
            "leaves_priced": int(ledger["leaves_priced"]),
            "rollouts_run": rollouts_run,
            "rollout_plies": int(ledger["rollout_plies"]),
            "rollout_encode_skipped": int(ledger["rollout_encode_skipped"]),
            # THE PARTITION, then its quotients. A rollout ends in exactly one of
            # these three, and the last two ARE the handcrafted HP-fraction leaf.
            "rollout_terminal_hits": int(ledger["rollout_terminal_hits"]),
            "rollout_cap_hits": cap,
            "rollout_dead_ends": dead,
            # THE HONESTY COLUMNS. `fallback` is the share of this decision's
            # "oracle" that was the handcrafted evaluator; a high value means the arm
            # is a blend and must be read as one. NOT rounded -- the guard checks the
            # fraction against its own partition, and rounding to 6 places would make
            # that identity hold only approximately for no benefit a reader gets.
            "rollout_terminal_fraction": int(ledger["rollout_terminal_hits"]) / denominator,
            "rollout_fallback_fraction": (cap + dead) / denominator,
            "rollout_mean_plies": int(ledger["rollout_plies"]) / denominator,
        }

    def _record_root_telemetry(
        self,
        context: PolicyContext,
        world_runs: list[dict[str, Any]],
        branch_prior_fallback_events: Sequence[Mapping[str, Any]],
        aggregated: Mapping[str, float],
        search_action_index: int,
    ) -> dict[str, Any]:
        """Absorb this searched decision's ROOT state: override, gaps, opponent arm.

        One pass, one row, three hypotheses. The investigation plan's offline
        legs were blocked on the same thing and not on three different things:
        the crate emits the root's arms with their visits, values and (with
        `arm_priors`) their priors, and the Python boundary absorbed only the
        visit aggregate and threw the rest away. So this is mostly ABSORPTION,
        not new measurement --

          * override (H1/section 2): the model's argmax vs the search's, as
            ACTION INDICES;
          * the top-1/top-2 root Q and visit-share gaps (H2): whether the value
            head separates the two arms search is actually choosing between;
          * the in-tree opponent's top arm (H4): the predictor side of "does the
            opponent we search against play what FoulPlay plays", which joins to
            the #1188 opponent journal on (battle_id, round).

        Every exit either scores the override or names a cause: no searched
        decision is left out of both counters, which is what the plan's
        denominator (`overrides / (searched - unmeasured)`) rests on.
        """
        arms = _aggregate_root_arms(world_runs)
        branch_prior_fallbacks = _decision_branch_prior_fallback_ledger(
            branch_prior_fallback_events,
            belief_worlds=len(world_runs),
        )
        worlds = max(len(world_runs), 1)
        # Preserve the production path byte-for-byte when both observational
        # instruments are disabled.  Constructing the request vocabulary is
        # deliberately deferred: it is a separate projection of the live
        # request and should not become work a production search performs
        # merely because the shadow code exists.
        vocabulary: Optional[_ChoiceVocabulary] = None
        # --- the override, on action indices -------------------------------
        cause: Optional[str] = arms.prior_cause
        model_choice: Optional[str] = None
        model_action: Optional[int] = None
        if cause is None:
            # This is the pre-existing override-telemetry path.  It needs the
            # vocabulary to map the model-prior leader; only the shadow's
            # *additional* projection is deferred below.
            vocabulary = self._choice_vocabulary(context)
            model_choice = _leading_choice(arms.prior_share)
            model_action = (
                None if vocabulary is None or model_choice is None
                else vocabulary.action_index(model_choice)
            )
            if model_action is None:
                # `_map_choices` already returned an index for this decision, so
                # the candidate list exists and the search's own choice mapped:
                # what failed is this arm specifically.
                cause = _OVERRIDE_UNMEASURED_UNMAPPED
        model_override: Optional[bool] = None
        if cause is not None:
            self.stats.search_override_unmeasured += 1
            self.stats.search_override_unmeasured_causes[
                _registered_override_cause(cause)
            ] += 1
        else:
            self.stats.override_measured_decisions += 1
            # ACTION INDICES, not displays. The engine and the request name the
            # same forced action differently ("No Move" / `recharge` /
            # `struggle`, typed Hidden Power / plain `hiddenpower`), so comparing
            # displays reports a pure naming difference as an override -- the
            # translation `_ChoiceVocabulary` exists for. Both sides go through
            # it, so only a real change of action can move this counter.
            model_override = model_action != search_action_index
            if model_override:
                self.stats.model_override_decisions += 1
                self._record_override_address(
                    context, model_action, search_action_index, model_choice
                )
        # --- one-world visit-max / Q-max shadow ----------------------------
        selector_shadow: Optional[dict[str, Any]] = None
        selector_shadow_cause: Optional[str] = None
        if self._config.root_selector_shadow:
            if vocabulary is None:
                vocabulary = self._choice_vocabulary(context)
            selector_shadow, selector_shadow_cause = _root_selector_shadow(
                context,
                arms,
                aggregated,
                search_action_index,
                worlds=worlds,
                vocabulary=vocabulary,
            )
            if selector_shadow_cause is None:
                self.stats.root_selector_shadow_measured_decisions += 1
                if bool(selector_shadow["disagrees"]):
                    self.stats.root_selector_shadow_disagreements += 1
            else:
                self.stats.root_selector_shadow_unmeasured += 1
                self.stats.root_selector_shadow_unmeasured_causes[
                    selector_shadow_cause
                ] += 1
        # --- the two top-arm gaps (H2) ------------------------------------
        leaders = _leading_pair(aggregated)
        q_gap: Optional[float] = None
        visit_gap: Optional[float] = None
        if len(leaders) == 2:
            first, second = leaders
            first_q, second_q = arms.arm_q.get(first), arms.arm_q.get(second)
            # `aggregated` sums a per-world share, so it totals to the record
            # count; dividing puts the gap back on [0, 1] and makes a w1 cell
            # comparable to a w4 one.
            visit_gap = (aggregated[first] - aggregated[second]) / worlds
            if first_q is not None and second_q is not None:
                # ABSOLUTE. The visit leader can hold the LOWER value -- that is
                # PUCT tracking the prior, which is H1's finding and not H2's --
                # and folding both cases into one signed histogram would let them
                # cancel. The sign stays recoverable from the row, which carries
                # both values.
                q_gap = abs(first_q - second_q)
                self.stats.root_arm_gap_samples += 1
                self.stats.root_q_gap_sum += q_gap
                self.stats.root_q_gap_histogram[_gap_bucket(q_gap)] += 1
                self.stats.root_visit_gap_sum += visit_gap
                self.stats.root_visit_gap_histogram[_gap_bucket(visit_gap)] += 1
        # A public audit cannot reproduce `_leading_pair` from a sorted display
        # list: it must preserve this native aggregation order, including its
        # zero-arm exclusion and tie rule. Emit only request action indices so
        # the durable sidecar need not retain engine-rendered labels.
        root_gap_action_indices = [
            None if vocabulary is None else vocabulary.action_index(choice)
            for choice in leaders
        ]
        # --- the in-tree opponent's arm (H4) ------------------------------
        opponent_choice = _leading_choice(arms.opponent_visit_share)
        if opponent_choice is not None:
            self.stats.opponent_top_arm_decisions += 1
        opponent_prior_choice = (
            _leading_choice(arms.opponent_prior_share)
            if self._config.use_opponent_priors and arms.opponent_prior_share
            else None
        )
        if opponent_prior_choice is not None:
            self.stats.opponent_prior_arm_decisions += 1
        # This is the complete root-allocation witness used by the own-policy
        # prior replay.  It is a projection of the reports the completed native
        # searches already returned -- it neither runs another search nor feeds
        # any selection.  Keep the raw reported prior separate from the
        # authority-backed model prior: with ``model_priors=False`` the native
        # arms correctly retain their uniform ``1 / n`` initialization while
        # ``root_priors`` remains null.  Conflating those would manufacture a
        # model preference in the uniform arm.
        allocation_choices = sorted(
            set(arms.visit_share).union(arms.reported_prior_share).union(arms.prior_share)
        )
        # The root allocation is exported for an external, public-decision
        # audit.  Preserve the request-vocabulary index already constructed by
        # the measured override path: a rendered move label alone is neither a
        # stable action identity (e.g. typed Hidden Power) nor enough to prove
        # that an exported arm was legal for this public decision.  Do not add
        # a vocabulary projection to an unmeasured root merely for telemetry;
        # its absence stays explicit and downstream audit rejects it.
        root_allocation = {
            "worlds": worlds,
            "prior_authority": cause is None,
            "prior_cause": cause,
            "arms": [
                {
                    "move": choice,
                    "action_index": (
                        None if vocabulary is None else vocabulary.action_index(choice)
                    ),
                    "visit_share": round(arms.visit_share.get(choice, 0.0) / worlds, 6),
                    "q": (
                        None if arms.arm_q.get(choice) is None
                        else round(arms.arm_q[choice], 6)
                    ),
                    "reported_prior": (
                        None
                        if arms.reported_prior_worlds.get(choice, 0) != worlds
                        else round(arms.reported_prior_share[choice] / worlds, 6)
                    ),
                    "model_prior": (
                        None
                        if cause is not None
                        else round(arms.prior_share.get(choice, 0.0) / worlds, 6)
                    ),
                    # Exact collector/live correspondence must observe the
                    # aggregate before the legacy display rounding above.
                    # Native serializer quantization remains part of that
                    # production quantity; this does not recover model f32s.
                    **({"model_prior_pre_display": (
                        None if cause is not None
                        else arms.prior_share.get(choice, 0.0) / worlds
                    )} if self._config.root_prior_exact_aggregate else {}),
                }
                for choice in allocation_choices
            ],
        }
        row = {
            "battle_id": str(getattr(context, "battle_id", "?")),
            "round": getattr(context, "decision_round_index", None),
            "seat": str(getattr(context, "player_id", "?")),
            "model_argmax": model_action,
            "search_argmax": search_action_index,
            "model_override": model_override,
            "unmeasured_cause": cause,
            "model_choice": model_choice,
            # The two arms the search ranked first and second, with the values it
            # ranked them on, in the ACTING seat's frame. This is H2's raw datum;
            # the histograms above are its summary.
            "top_arms": [
                {
                    "move": choice,
                    "visit_share": round(aggregated[choice] / worlds, 6),
                    "q": (
                        None if arms.arm_q.get(choice) is None
                        else round(arms.arm_q[choice], 6)
                    ),
                }
                for choice in leaders
            ],
            # H4's predictor side. `opponent_prior_arm` is present only when the
            # opponent seat was actually priced from the model -- see
            # `_aggregate_root_arms` on why uniform priors are refused here.
            "opponent_top_arm": opponent_choice,
            "opponent_prior_arm": opponent_prior_choice,
            **(
                {
                    "root_selector_shadow": selector_shadow,
                    "root_selector_shadow_unmeasured_cause": selector_shadow_cause,
                }
                if self._config.root_selector_shadow
                else {}
            ),
        }
        # FREE features, for the static depth rule. Kept separate from the labels above
        # by the `f_` prefix: a rule may only be fitted on these, because only these are
        # knowable before the search that produced everything else.
        row.update(free_decision_features(
            context,
            getattr(self, "_ladder_sims_override", None) or int(self._config.search_sims),
            arms.prior_share,
        ))
        # OCCUPANCY, the label the rule is fitted AGAINST, pooled over this decision's
        # searched worlds. Distinct from `max_depth_reached`, which is a MAX and so
        # cannot tell a filled depth from a single deep line.
        occupancy: Counter = Counter()
        for record in world_runs:
            for depth, count in enumerate(record.get("_depth_occupancy") or []):
                if count:
                    occupancy[depth] += int(count)
        if occupancy:
            row["depth_occupancy"] = {
                str(depth): occupancy[depth] for depth in sorted(occupancy)
            }
        if len(self.stats.root_decision_rows) < _ROOT_DECISION_ROWS:
            self.stats.root_decision_rows.append(row)
        else:
            # Non-zero means the per-decision block is TRUNCATED -- the
            # aggregates above are not, so an H4 join over a truncated shard must
            # use its own row count as the denominator, never
            # `searched_decisions`.
            self.stats.root_decision_rows_dropped += 1
        return {
            "model_argmax": model_action,
            "search_argmax": search_action_index,
            "model_override": model_override,
            "unmeasured_cause": cause,
            "root_allocation": root_allocation,
            "model_choice": model_choice,
            "root_q_gap": None if q_gap is None else round(q_gap, 6),
            "root_visit_gap": None if visit_gap is None else round(visit_gap, 6),
            "root_gap_action_indices": root_gap_action_indices,
            "opponent_top_arm": opponent_choice,
            # The aggregate run ledger names total interior fallbacks; this
            # decision-local projection names which completed native trees
            # produced them.  It is observational only and is emitted only with
            # the existing override-telemetry arm.
            "branch_prior_fallbacks": branch_prior_fallbacks,
            **(
                {
                    "root_selector_shadow": selector_shadow,
                    "root_selector_shadow_unmeasured_cause": selector_shadow_cause,
                }
                if self._config.root_selector_shadow
                else {}
            ),
        }

    def _record_override_address(
        self,
        context: PolicyContext,
        model_action: int,
        search_action_index: int,
        model_choice: Optional[str],
    ) -> None:
        """Retain a forkable address for one disagreement, or count the overflow.

        SEPARATE from `root_decision_rows` even though those carry the same
        fields, and for the reason `fallback_samples` is keyed per class: both
        stores truncate first-N, so a run long enough to fill the row block would
        keep only the disagreements that happened early. A store that fills ONLY
        on the rare event cannot be crowded out by the common one.
        """
        # STAGED when a ladder is running, so a rung the ladder is about to discard
        # cannot consume a cap slot. Appending eagerly meant a 4-rung decision that
        # overrode on every rung burned four slots, charged three of them to
        # `..._addresses_dropped`, and could lose the WINNING rung's address while
        # free slots remained -- measured at 62 pre-existing addresses. Found in
        # review. The cap is applied at commit time in `_search_ladder`.
        address = {
            # (battle_id, round, seat) is what replay needs -- the battle id
            # carries the seed, so the fork probe can reach this exact decision.
            "battle_id": str(getattr(context, "battle_id", "?")),
            "round": getattr(context, "decision_round_index", None),
            "seat": str(getattr(context, "player_id", "?")),
            "model_argmax": model_action,
            "search_argmax": search_action_index,
            "model_choice": model_choice,
        }
        staging = getattr(self, "_ladder_pending_addresses", None)
        if staging is not None:
            staging.append(address)
            return
        self._commit_override_address(address)

    def _commit_override_address(self, address: dict[str, Any]) -> None:
        """Apply the first-N cap to one address. The single point that can drop."""
        if len(self.stats.override_disagreements) >= _OVERRIDE_DISAGREEMENT_ADDRESSES:
            # Non-zero means the sample is INCOMPLETE, and truncated toward the
            # shard's early battles; `model_override_decisions` remains the count,
            # so the invariant a reader can rely on is
            #   len(override_disagreements) + override_disagreement_addresses_dropped
            #     == model_override_decisions
            # and NOT `len == count`, which the cap makes unsatisfiable.
            self.stats.override_disagreement_addresses_dropped += 1
            return
        self.stats.override_disagreements.append(address)

    # Gen 3 pool's only recharge move; the recharge turn itself is public.
    _RECHARGE_MOVES = frozenset({"hyperbeam"})

    def _recharging_slots(self, context: PolicyContext) -> tuple[str, ...]:
        """Slots publicly forced to recharge THIS turn (Hyper Beam landed last round).

        BOTH SIDES, since the self side went live. Our own slot comes from
        ``self_must_recharge`` and the opponent's from ``opponent_must_recharge`` -- two keys of
        the ONE parser ``must_recharge`` tracker, published per seat. The notes below describe
        the opponent side, whose reconstruction fallback predates the tracker.

        CORRECTED: the self side is no longer tracker-only. ``_feature_pack_metadata`` publishes
        ``self_must_recharge`` under the v4 schemas ALONE (deliberately -- an always-present key
        changed world seeding for the v2.2/v3 arms in flight), so on every earlier schema our own
        recharge turn carried no lock, the world got no ``mustrecharge`` volatile, and
        ``_require_world_reproduces_trap`` refused the request's disclosed ``trapped`` flag with
        ``self_request_state_unsupported``. The recharge turn was unsearchable on those schemas.

        The self side does have a second proof, and it is not a reconstruction:
        ``self_recharge_from_action_candidates`` reads the request's own legal choice set off the
        UNGATED ``action_candidates`` metadata. It is schema-independent, so it closes the gap
        without republishing the pack, and it is mirrorable from a recorded corpus row -- see
        ``scripts/fidelity_gate_events.py::production_recharging_slots``, which must stay a
        faithful mirror of this function or the four fidelity gates stop measuring it.

        PREFERRED SOURCE: the parser's own ``must_recharge`` tracker, surfaced on the
        observation metadata as ``opponent_must_recharge`` (spec v4 pack A1). The parser reads
        the ``|-mustrecharge|SLOT`` line the sim emits when a recharge move LANDS, which is
        strictly better evidence than the reconstruction below: a missed Hyper Beam never emits
        it, the line names its own actor, and it cannot scroll out of a rolling window. Taking it
        here is what makes the world and the observation ONE PARSER TRUTH with TWO CONSUMERS
        rather than two derivations that can disagree.

        The reconstruction below remains the fallback for callers whose observation metadata
        predates the pack (older cached rollouts, hand-built contexts). It is strictly weaker,
        never stronger, so preferring the tracker can only remove wrong locks, never add one.

        FALLBACK — turn-exact signal: the round-indexed public action record (not the
        rolling event window) must show the opponent's action in the
        immediately-preceding round was a recharge move, and the rolling
        window must not carry a miss marker for it (a missed Hyper Beam does
        not recharge in gen3). If the record is unavailable the signal stays
        off — fail-open to the pre-fix behavior rather than inventing a lock.
        """

        opponent_slot = "p2" if context.player_id == "p1" else "p1"
        observation_metadata = getattr(context.observation, "metadata", None)

        # OUR OWN slot, from the same parser tracker. Until this existed only the opponent could
        # be locked.
        #
        # CORRECTED after review, because the obvious rationale is wrong and was asserted in
        # three places: the old world did NOT let our recharging mon pick any move. Showdown sets
        # `trapped: true` on a recharge request, so `engine_world` rejected these worlds outright
        # as `self_request_state_unsupported` and search FAILED CLOSED to the fallback. The real
        # effect of the asymmetry was that our recharge turns were UNSEARCHABLE, not mis-searched
        # -- except in the rare sub-case where the foe independently traps us, where the request
        # is accepted and the free-choice harm is real.
        #
        # It also forced leaf.rs to root-freeze the self-side MUSTRECHARGE volatile: deriving it
        # live would have contradicted a world that never carried it.
        #
        # `self_must_recharge` is the same `must_recharge` tracker that feeds
        # `opponent_must_recharge`, published per seat, so this is one parser truth applied to
        # both sides rather than a second derivation that can disagree with the first. Measured
        # on corpus/golden-v4: 1208 decision-row PAIRS (of 1295 rows; the rest have no partner
        # row in the corpus) where seat X's `self_must_recharge` equals seat Y's
        # `opponent_must_recharge`, zero disagreements.
        #
        # SECOND PROOF, unioned rather than preferred: the request's own legal choice set, read
        # off the UNGATED `action_candidates` metadata. `getMoveRequestData` sets `trapped: true`
        # and `getMoves` collapses the moveset to the lone `recharge` pseudo-move exactly when
        # `mustrecharge` is held, so "the request offers nothing but recharge" is the SAME fact
        # the tracker reports, disclosed directly to us. A union rather than a fallback because
        # it cannot lose a lock the tracker found, and there is no reading of that request under
        # which the mon is free. See `self_recharge_from_action_candidates` for why the metadata
        # lane and not the raw request -- the gate harness has to be able to mirror this.
        #
        # It is not the `opponent_must_recharge is False` case in reverse: that False is a
        # negative proof about a seat whose request we cannot see, and the weaker reconstruction
        # must not overrule it. Here both inputs are positive proofs about OUR seat.
        self_slot: tuple[str, ...] = ()
        if self_recharge_from_action_candidates(observation_metadata):
            self_slot = (context.player_id,)
        if isinstance(observation_metadata, Mapping):
            if observation_metadata.get("self_must_recharge") is True:
                self_slot = (context.player_id,)

            tracked = observation_metadata.get("opponent_must_recharge")
            if tracked is True:
                return self_slot + (opponent_slot,)
            if tracked is False:
                # An explicit False from the tracker is a public PROOF of no lock, not an absent
                # signal — do not let the weaker fallback manufacture one behind it.
                return self_slot
        # The self side is settled by the tracker; the opponent side is not, so fall through to
        # the reconstruction and let it decide only the opponent. `self_slot` is () when we are
        # not locked, so one expression covers both cases -- review found the guarded and
        # unguarded forms were identical and one was dead.
        #
        # Prefixing HERE rather than inside the fallback is the point: that function has eleven
        # early `return ()` statements, each meaning "no OPPONENT lock", and any one of them
        # would otherwise silently drop our own. Pinned in
        # tests/test_recharging_slots_symmetry.py, which review demonstrated was necessary --
        # dropping the prefix left the entire suite green.
        return self_slot + self._opponent_recharging_fallback(context, opponent_slot)

    def _opponent_recharging_fallback(
        self, context: PolicyContext, opponent_slot: str
    ) -> tuple[str, ...]:
        """The pre-tracker reconstruction, for observations whose metadata predates the pack.

        Extracted verbatim from `_recharging_slots` when the self side became live: its eleven
        early `return ()` statements each meant "no OPPONENT lock", and once our own slot can
        also be locked those returns must no longer be able to discard it. Keeping them here and
        prefixing the self lock at the single call site is what removes the need to remember it
        eleven times -- but structure is not a test, and review showed dropping the prefix left
        the whole suite green, so it is pinned in tests/test_recharging_slots_symmetry.py.

        Strictly weaker than the tracker, never stronger, so it can only fail to add a lock.
        """
        trajectory = getattr(context, "trajectory", None)
        round_index = getattr(context, "decision_round_index", None)
        if trajectory is None or not isinstance(round_index, int):
            return ()
        rounds = public_action_rounds_from_trajectory_metadata(trajectory)
        previous = rounds.get(round_index - 1)
        if previous is None:
            return ()
        action = previous.actions.get(opponent_slot)
        if action is None or action.kind != "move":
            return ()
        if normalize_id(str(action.move_id or "")) not in self._RECHARGE_MOVES:
            return ()
        # The round record proves the move happened but stores no hit/miss and
        # no actor identity. Require the ANCHOR: the |move| line must still be
        # visible in the rolling event window, its actor must match the
        # CURRENT active opponent (species continuity — double-faint guard),
        # and no adjacent |-miss| may follow. If the anchor scrolled out we
        # cannot verify the hit, so the lock stays OFF (fail-open to the
        # pre-fix behavior — never a wrong lock on a missed Hyper Beam).
        metadata = context.observation.metadata
        if not isinstance(metadata, Mapping):
            return ()
        belief_view = metadata.get("belief_view")
        opponents = belief_view.get("opponent_pokemon") if isinstance(belief_view, Mapping) else None
        active_species = next(
            (
                str(mon.get("species") or "")
                for mon in opponents or ()
                if isinstance(mon, Mapping) and mon.get("active")
            ),
            "",
        )
        if not active_species:
            return ()
        events = metadata.get("recent_public_events")
        if not isinstance(events, Sequence):
            return ()
        lines = [str(line) for line in events]
        for index in range(len(lines) - 1, -1, -1):
            parts = lines[index].split("|")
            if len(parts) < 4 or parts[1] != "move":
                continue
            if normalize_id(parts[3]) not in self._RECHARGE_MOVES:
                continue
            actor = parts[2]
            actor_species = actor.split(":", 1)[-1].strip() if ":" in actor else actor
            if normalize_id(actor_species) != normalize_id(active_species):
                return ()
            if not actor.strip().lower().startswith(opponent_slot):
                return ()
            if any(rest.startswith(f"|-miss|{actor}") for rest in lines[index + 1 : index + 3]):
                return ()
            return (opponent_slot,)
        return ()


    def _truant_loaf_slots(self, context: PolicyContext) -> tuple[str, ...]:
        """Slots whose active is a Truant mon that ACTED last round (loafs now).

        The alternation is public: a Truant mon that publicly moved in the
        immediately-preceding round loafs this turn. Evidence of acting comes
        from the round-indexed public action record (turn-exact). Without
        clear acted-last-round evidence the volatile stays off (fail-open:
        the mon is modeled as free to act — the pre-fix behavior).

        Where the world keeps Truant's volatile beside its clock (``truant_state``
        ``clock_and_volatile``, read from the replay-rule registry for the world's
        revision), the before-move check reads a volatile that a Trace acquired
        after the residual does not set, so acting last round says nothing about
        this turn: no slot is proxied, and engine_world refuses a holder whose
        phase the parser does not know. Otherwise (``clock_only``, or no revision
        given) the proxy stands, as before.
        """

        materialization = getattr(context, "public_materialization_state", None)
        revision = getattr(getattr(materialization, "belief_engine", None), "simulator_revision", None)
        if revision is not None and described_rules(revision).truant_state == "clock_and_volatile":
            return ()
        trajectory = getattr(context, "trajectory", None)
        round_index = getattr(context, "decision_round_index", None)
        if trajectory is None or not isinstance(round_index, int):
            return ()
        rounds = public_action_rounds_from_trajectory_metadata(trajectory)
        previous = rounds.get(round_index - 1)
        if previous is None:
            return ()
        metadata = context.observation.metadata
        if not isinstance(metadata, Mapping):
            return ()
        slots: list[str] = []
        opponent_slot = "p2" if context.player_id == "p1" else "p1"
        belief_view = metadata.get("belief_view")
        opponents = belief_view.get("opponent_pokemon") if isinstance(belief_view, Mapping) else None
        for mon in opponents or ():
            if not isinstance(mon, Mapping) or not mon.get("active"):
                continue
            ability = normalize_id(str(mon.get("revealed_ability") or ""))
            possible = [normalize_id(str(a)) for a in mon.get("possible_abilities") or ()]
            if ability == "truant" or (not ability and possible == ["truant"]):
                action = previous.actions.get(opponent_slot)
                if action is not None and action.kind == "move":
                    slots.append(opponent_slot)
        # Self seat: our own Truant mon's phase from our own action record.
        self_team = metadata.get("self_team")
        if isinstance(self_team, Sequence):
            for row in self_team:
                if not isinstance(row, Mapping) or not row.get("active"):
                    continue
                if normalize_id(str(row.get("ability") or "")) == "truant":
                    action = previous.actions.get(context.player_id)
                    if action is not None and action.kind == "move":
                        slots.append(context.player_id)
        return tuple(slots)

    def _public_effect_signals(
        self, context: PolicyContext
    ) -> tuple[
        dict[str, str],
        dict[str, str],
        dict[str, tuple[str, ...]],
        dict[str, dict[str, str]],
        dict[str, str],
    ]:
        """Public-information signals engine_world cannot see in the payload.

        - blocked_slots: the opponent's active is publicly Transformed (the
          belief engine tracks it; the payload does not) — the sampled world
          cannot express the copied moveset/stats, so construction must fail
          closed rather than search a silently wrong world.
        - encored_moves: the opponent's publicly-observed last move, consumed
          by engine_world only when that side carries the encore volatile.
        - removed_item_species: per slot, species whose held item is publicly
          GONE (Knock Off, an item-taking Trick, or a public consumption —
          berry eaten / White Herb) and not replaced since — the current
          public item state is exactly "no item", which the sampled world
          expresses by clearing the sampled set's item.
        - current_item_overrides: per slot, species → CURRENT item id for mons
          whose held item was Trick-swapped AND whose resulting item the
          protocol positively named (belief ``current_public_item``, set only
          by the audited ``|-item|...|[from] move: Trick`` line, holder
          identified from the line itself) — the sampled world substitutes the
          revealed current item for the sampled assignment's. A mutated mon
          with NO protocol-confirmed current item stays fail-closed: wrong
          items in searched worlds are strictly worse than falling back.

        Item signals cover BOTH seats: the self side's sampled world is the
        battle-START packed team, so after a Trick/eat our own mon's world
        item is just as stale as an opponent's (the self seat never walled —
        it was silently wrong; belief tracks both sides from the same public
        lines).
        """

        blocked: dict[str, str] = {}
        encored: dict[str, str] = {}
        transformed: dict[str, str] = {}
        removed: dict[str, tuple[str, ...]] = {}
        overridden: dict[str, dict[str, str]] = {}
        metadata = context.observation.metadata
        if not isinstance(metadata, Mapping):
            return blocked, encored, removed, overridden, transformed
        self_slot = context.player_id
        opponent_slot = "p2" if context.player_id == "p1" else "p1"
        belief_view = metadata.get("belief_view")
        opponents = belief_view.get("opponent_pokemon") if isinstance(belief_view, Mapping) else None
        self_rows = belief_view.get("self_pokemon") if isinstance(belief_view, Mapping) else None

        for slot, rows in ((opponent_slot, opponents), (self_slot, self_rows)):
            for mon in rows or ():
                if not isinstance(mon, Mapping):
                    continue
                species_id = normalize_id(str(mon.get("species") or ""))
                if mon.get("item_removed"):
                    # Publicly holds nothing NOW (stripped or consumed) —
                    # checked before item_mutated: a consumed berry does not
                    # mutate, and a mutated-then-consumed mon is still just
                    # itemless. Any stale current_public_item loses to this.
                    if species_id:
                        removed[slot] = removed.get(slot, ()) + (species_id,)
                elif mon.get("item_mutated"):
                    current_item = normalize_id(str(mon.get("current_public_item") or ""))
                    if species_id and current_item:
                        overridden.setdefault(slot, {})[species_id] = current_item
                    else:
                        # Mutated with no protocol-confirmed current item
                        # (unaudited mutation source, or a pre-override
                        # serialized payload): no sampled world can express
                        # it, so construction fails closed.
                        blocked[slot] = f"item mutated on {mon.get('species')} with unconfirmed current item"

        # Transform is symmetric: our OWN Ditto desyncs just as hard, and worse
        # -- the request advertises the copied moveset while the sampled world
        # still holds Ditto's real one, which surfaced as self_moveset_mismatch
        # rather than a transform block and was the larger half of the two.
        for slot, rows in ((opponent_slot, opponents), (self_slot, self_rows)):
            for mon in rows or ():
                if not isinstance(mon, Mapping) or not mon.get("active"):
                    continue
                if not mon.get("transformed"):
                    continue
                target = str(mon.get("transform_species") or "")
                if target:
                    transformed[slot] = target
                else:
                    # Publicly transformed but the copied species was never
                    # named: nothing to bake in, so keep failing closed.
                    blocked[slot] = "active transformed into an unnamed species"

        active_species: str | None = None
        for mon in opponents or ():
            if not isinstance(mon, Mapping):
                continue
            if not mon.get("active"):
                continue
            active_species = str(mon.get("species") or "") or None
        if active_species:
            events = metadata.get("recent_public_events")
            for line in reversed(list(events) if isinstance(events, Sequence) else []):
                move = _move_from_public_event_line(
                    str(line),
                    opponent_slot=opponent_slot,
                    self_slot=context.player_id,
                    species=active_species,
                )
                if move is not None:
                    encored[opponent_slot] = move
                    break
        return blocked, encored, removed, overridden, transformed

    def _choice_vocabulary(self, context: PolicyContext) -> Optional[_ChoiceVocabulary]:
        """The request's action space, indexed the way an engine display names it.

        Extracted from `_map_choices` for ONE reason: the override telemetry has
        to translate a SECOND engine display -- the model's prior argmax -- into
        an action index, and `_map_choices` cannot be called twice per decision
        without its counters double-counting. `unmapped_choices` and
        `choices_unmapped_causes` are campaign stop-condition terms
        (`choices_unmapped` is required at zero independently of the fallback
        rate), and the early-stop path's probe call already inflates the second
        one -- a documented wart. A telemetry probe that fired on EVERY searched
        decision would make both counters unreadable, so the translation is pure
        and the counting stays in `_map_choices`.
        """
        candidates = context.observation.metadata.get("action_candidates")
        # `str` and `bytes` ARE Sequences, so `isinstance(candidates, Sequence)` alone lets a
        # stringified metadata field walk straight past this guard and land in the POLICY
        # bucket below -- defeating the purpose of the one token that exists to say "this is
        # plumbing, not a game state". Review found exactly that.
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
            return None
        mask = context.observation.legal_action_mask

        move_index_by_id: dict[str, int] = {}
        hidden_power_index: Optional[int] = None
        switch_index_by_species: dict[str, int] = {}
        switch_index_by_canonical: dict[str, int] = {}
        for candidate in candidates:
            if not isinstance(candidate, Mapping) or not candidate.get("legal"):
                continue
            index = candidate.get("action_index")
            if not isinstance(index, int) or not (0 <= index < len(mask)) or not mask[index]:
                continue
            if candidate.get("kind") == "move":
                move_id = normalize_id(str(candidate.get("move_id") or ""))
                if move_id:
                    move_index_by_id[move_id] = index
                    if move_id.startswith("hiddenpower"):
                        hidden_power_index = index
            elif candidate.get("kind") == "switch":
                pokemon = candidate.get("pokemon")
                species = (
                    normalize_id(str(pokemon.get("species") or ""))
                    if isinstance(pokemon, Mapping)
                    else ""
                )
                if species:
                    switch_index_by_species[species] = index
                    # Cosmetic-forme tolerance: the engine displays the
                    # collapsed base id ("switch unown") while the request
                    # candidate carries the lettered forme ("Unown-C");
                    # species clause keeps the canonical key unique per team.
                    switch_index_by_canonical[
                        canonical_gen3_randbat_species_id(species)
                    ] = index

        # Recorded BEFORE the mapping loop, because the loop's own bookkeeping cannot
        # distinguish "the engine proposed a move and no move was legal" from "the engine
        # proposed a move and a DIFFERENT move was legal". The first is a switch-only
        # decision -- a force switch, or an active mon with no usable move -- and the fix is
        # for the policy to propose a switch. The second is a legality mismatch between the
        # engine's world and the request: PP exhaustion, Taunt, Disable, or a choice/Encore
        # lock. Those are different bugs with different owners, and era 60 could not tell
        # them apart.
        any_legal_move = bool(move_index_by_id) or hidden_power_index is not None
        any_legal_switch = bool(switch_index_by_species)

        # The request's SUBSTITUTED Struggle, and only that. See the `_ENGINE_FORCED_NO_MOVE_IDS`
        # translation below for what it is translated to and why; this is the admission test,
        # kept beside the two counters it is built from.
        #
        # Showdown substitutes Struggle at exactly one site -- `sim/pokemon.ts`
        # `getMoveRequestData`, the `else if (!moves.length)` arm -- so a substituted Struggle
        # is ALWAYS the request's only move, and a `struggle` candidate sitting beside another
        # legal move is a real Struggle MOVE SLOT, not the pseudo-move. `local_showdown.py`'s
        # `_request_reports_only_struggle` separates the two by the absent `pp`/`maxpp` fields
        # and says of that check: "the check is what makes that a checked fact rather than an
        # assumed one". `_action_candidate_metadata` (`showdown.py:7563`) publishes no `pp`, so
        # the mirror available here is the count: exactly one legal move, spelled `struggle`.
        # Review MEASURED the unguarded version absorbing a genuine mismatch -- a
        # `gen3customgame` Blissey with moves `("Struggle", "Soft-Boiled")` mapped "No Move"
        # onto the Struggle slot while `softboiled` was legal, which is precisely the
        # `all_unmapped_legality_mismatch` this class is named for.
        #
        # NO LEGAL SWITCH is required too, and that clause is about OBSERVABILITY, not
        # legality. With a bench the request offers `['struggle', 'switch:X']`; the engine
        # proposing `MoveChoice::None` there means its world sees no switch where the request
        # has one, and pre-translation that disagreement was counted in `unmapped_choices`
        # (measured: `{"No Move": 3.0, "switch shedinja": 1.0}` mapped to the SWITCH and logged
        # the miss). Translating it would keep the decision searched and erase the only trace.
        # A campaign whose stop condition is `choices_unmapped == 0` cannot afford a path that
        # reaches zero by becoming unobservable, so that shape deliberately still misses.
        #
        # What survives both clauses is the request that offers ONE action, and it is Struggle.
        # There the translation cannot change which action is taken -- there is nothing else to
        # take -- it only stops a pure naming difference from being booked as a refusal.
        #
        # No separate `hidden_power_index is None` clause: the loop above writes EVERY legal
        # move id into `move_index_by_id`, including the Hidden Power one it additionally
        # remembers under its own name, so a legal Hidden Power beside Struggle already fails
        # the one-key test. A clause for it was written, and the null-world runner scored
        # dropping it EQUIVALENT against a 14-case differential battery -- an unfalsifiable
        # guard, removed rather than shipped. `test_a_legal_hidden_power_beside_struggle_
        # blocks_the_translation` pins the behaviour instead of the redundant clause.
        forced_struggle_index: Optional[int] = None
        if not any_legal_switch and list(move_index_by_id) == [_STRUGGLE_REQUEST_MOVE_ID]:
            forced_struggle_index = move_index_by_id[_STRUGGLE_REQUEST_MOVE_ID]

        return _ChoiceVocabulary(
            move_index_by_id=move_index_by_id,
            hidden_power_index=hidden_power_index,
            switch_index_by_species=switch_index_by_species,
            switch_index_by_canonical=switch_index_by_canonical,
            forced_struggle_index=forced_struggle_index,
            any_legal_move=any_legal_move,
            any_legal_switch=any_legal_switch,
        )

    def _map_choices(
        self, context: PolicyContext, aggregated: Mapping[str, float]
    ) -> Optional[int]:
        vocabulary = self._choice_vocabulary(context)
        if vocabulary is None:
            self.stats.choices_unmapped_causes[_CAUSE_NO_ACTION_CANDIDATES] += 1
            return None
        best_index: Optional[int] = None
        best_weight = 0.0
        mapped_any = False
        for choice, weight in aggregated.items():
            index = vocabulary.action_index(choice)
            if index is None:
                self.stats.unmapped_choices[choice] += 1
                continue
            mapped_any = True
            if weight > best_weight:
                best_weight = weight
                best_index = index
        if best_index is None:
            self.stats.choices_unmapped_causes[
                _registered_cause_or_unclassified(_classify_unmapped(
                    aggregated=aggregated,
                    mapped_any=mapped_any,
                    any_legal_move=vocabulary.any_legal_move,
                    any_legal_switch=vocabulary.any_legal_switch,
                ))
            ] += 1
        return best_index



    def _training_targets(self, context, world_runs, *, complete):
        if not complete:
            return {"status": "UNLABELED", "reason": "incomplete_search_work"}
        from .search_labels import search_targets_from_reports
        try:
            vocabulary = self._choice_vocabulary(context)
            return search_targets_from_reports(
                world_runs, context.observation.legal_action_mask, vocabulary.action_index,
            )
        except Exception as error:
            record_refusal("search.training_targets", error,
                codes=["training.targets_invalid"],
                witness={"world_runs": [{"side_key": r["side_key"], "report": r["report"]}
                                        for r in world_runs]})
            return {"status": "UNLABELED", "reason": "invalid_native_training_target"}

    def _fallback(
        self,
        context: PolicyContext,
        rng: random.Random,
        reason: str,
        *,
        engine_mcts_extra: Mapping[str, Any] | None = None,
    ) -> PolicyDecision:
        record_refusal("fallback", codes=["fallback." + reason])
        self.stats.fallback_decisions += 1
        self.stats.fallback_reasons[reason] += 1
        battle_id = getattr(context, "battle_id", "?")
        round_index = getattr(context, "decision_round_index", None)
        player = getattr(context, "player_id", "?")
        # Per-decision world-failure context: the cumulative counters minus
        # the snapshot taken at the top of _search.
        delta = {
            key: count - self._world_failures_before.get(key, 0)
            for key, count in self.stats.world_failure_reasons.items()
            if count - self._world_failures_before.get(key, 0) > 0
        }
        # Retain the address under EVERY class this decision failed on AND under the
        # fallback reason -- always, not only when there are no world failures.
        #
        # Keying on the reason unconditionally is what makes a rare REASON
        # addressable. Reasons and classes are separate axes: `choices_unmapped`
        # co-occurs with world failures, so a delta-only key files its one address
        # under a class whose three slots the dominant reason has already taken, and
        # the rare reason ends up with no address at all. That is the exact era-57
        # failure mode this store exists to prevent, on the other axis. The reason
        # set is closed and small (7 literals), so this adds at most 7 keys.
        # Reason key FIRST, and exempt from the ceiling. The EXEMPTION is what carries
        # the property -- reverting the ordering alone leaves the suite green, so the
        # ordering is defence-in-depth, not load-bearing, and is recorded as such rather
        # than claimed as tested. The ceiling
        # below exists to bound an unbounded CLASS space; applying it to reason keys
        # reintroduced the very bug this loop was fixed for -- past 256 classes a rare
        # reason lost its key and became unaddressable again, and because classes were
        # served first they took the last slot and the reason key was what got dropped.
        # Exactly backwards. The reason set is 7 closed literals and can never be the
        # thing that blows up a report, so it never competes.
        for key in [f"fallback:{reason}", *delta]:
            bucket = self.stats.fallback_samples.get(key)
            if bucket is None:
                if (not key.startswith("fallback:")
                        and len(self.stats.fallback_samples)
                        >= _FALLBACK_SAMPLE_KEY_CEILING):
                    self.stats.fallback_sample_addresses_dropped += 1
                    continue
                bucket = self.stats.fallback_samples[key] = []
            if len(bucket) >= _FALLBACK_SAMPLES_PER_CLASS:
                continue
            # One address per BATTLE. A refusal cause typically closes worlds for the
            # rest of the battle it appears in, so first-3 retention would hand back
            # rounds N, N+1 and N+2 of a single battle -- three views of one incident,
            # which cannot tell you whether the class generalises. Three DIFFERENT
            # battles can. A class confined to one battle keeps one address, which is
            # all replay needs, and the count still lives in world_failure_reasons.
            if any(entry["battle_id"] == str(battle_id) for entry in bucket):
                continue
            bucket.append({
                "battle_id": str(battle_id),
                "round": round_index,
                "seat": str(player),
                "reason": reason,
            })
        message = (
            f"engine-search FALLBACK: battle={battle_id} round={round_index} seat={player} "
            f"reason={reason} world_failures={delta or '{}'}"
        )
        if self._config.strict_fallbacks:
            raise EngineSearchFallbackError(message)
        warnings.warn(message, EngineSearchFallbackWarning, stacklevel=3)
        _fallback_logger.warning(message)
        legal = legal_action_indices(context.observation.legal_action_mask)
        return PolicyDecision(
            action_index=rng.choice(legal),
            policy_id=self.policy_id,
            metadata={
                "engine_mcts": {
                    "fallback": reason,
                    **(dict(engine_mcts_extra) if engine_mcts_extra is not None else {}),
                }
            },
        )


# ---------------------------------------------------------------------------------------------
# Bench CLI.
# ---------------------------------------------------------------------------------------------


class _ArgmaxComparePolicy:
    """Bench-only wrapper: the primary (model-mode) policy drives the game;
    the reference (hp_fraction engine MCTS) is ALSO asked on the first
    ``limit`` decisions and both argmax choices are recorded.

    Sanity contract: both decisions must be LEGAL under the request mask;
    AGREEMENT IS NOT EXPECTED — the two modes price leaves with different
    evaluations by design. The record shows both, per the gate's honesty rule.
    """

    def __init__(self, primary: Any, reference: Any, *, limit: int, records: list) -> None:
        self.primary = primary
        self.reference = reference
        self.limit = limit
        self.records = records
        self.policy_id = primary.policy_id

    def select_action(self, observation: Any, *, rng: random.Random) -> PolicyDecision:
        return self.primary.select_action(observation, rng=rng)

    def select_action_with_context(
        self, context: PolicyContext, *, rng: random.Random
    ) -> PolicyDecision:
        decision = self.primary.select_action_with_context(context, rng=rng)
        if len(self.records) < self.limit:
            mask = context.observation.legal_action_mask
            reference_rng = random.Random(
                (int(getattr(context, "seed", 0) or 0) * 1000003)
                + int(getattr(context, "decision_round_index", 0) or 0)
            )
            reference = self.reference.select_action_with_context(context, rng=reference_rng)
            primary_meta = (decision.metadata or {}).get("engine_mcts", {})
            reference_meta = (reference.metadata or {}).get("engine_mcts", {})
            self.records.append(
                {
                    "battle_id": str(getattr(context, "battle_id", "?")),
                    "round": getattr(context, "decision_round_index", None),
                    "model_action": decision.action_index,
                    "model_legal": bool(mask[decision.action_index]),
                    "hp_fraction_action": reference.action_index,
                    "hp_fraction_legal": bool(mask[reference.action_index]),
                    "agree": decision.action_index == reference.action_index,
                    "model_fallback": primary_meta.get("fallback"),
                    "hp_fraction_fallback": reference_meta.get("fallback"),
                }
            )
        return decision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bench: engine MCTS over belief worlds (hp_fraction or full model pipeline)"
    )
    parser.add_argument("--showdown-root", required=True)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=7000)
    parser.add_argument("--opponent", choices=("random-legal", "simple-legal"), default="simple-legal")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--search-time-ms", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fail-on-fallback", action="store_true",
                        help="exit nonzero if any decision fell back (CI gate)")
    parser.add_argument("--strict-sleep", action="store_true",
                        help="fail worlds closed on publicly-asleep mons instead of approximating")
    parser.add_argument("--out", default=None)
    # --- full in-crate pipeline (leaf_eval="model") ---
    parser.add_argument("--leaf-eval", choices=("hp-fraction", "model"), default="hp-fraction")
    parser.add_argument("--model-path", default=None,
                        help="TorchScript artifact (scripts/export_model.py)")
    parser.add_argument("--checkpoint", default=None,
                        help="source transformer checkpoint whose observation contract is latched")
    parser.add_argument("--tables", default=None,
                        help="encoder tables JSON (scripts/export_encoder_tables.py)")
    parser.add_argument("--model-device", default="cpu")
    parser.add_argument("--sims", type=int, default=256,
                        help="per-world simulation budget (model mode)")
    parser.add_argument("--batch", type=int, default=16,
                        help="leaf-eval batch size (model mode; keep << sims)")
    parser.add_argument("--depth", type=int, default=2,
                        help="max decision plies (model mode)")
    parser.add_argument("--no-model-priors", action="store_true",
                        help="model mode with uniform priors (A/B kill switch)")
    parser.add_argument("--selection", choices=("puct", "regret"), default="puct",
                        help="model search selector; regret is an unmeasured opt-in")
    parser.add_argument("--early-stop", action="store_true",
                        help="model mode: stop only when remaining sims cannot change the action")
    parser.add_argument("--early-stop-min-sims", type=int, default=64,
                        help="minimum per-world sims before safe STOP checks (default: 64)")
    parser.add_argument("--fold-cross-check", action="store_true",
                        help="debug: batch-refold vs the live incremental fold per decision")
    parser.add_argument("--argmax-compare", type=int, default=0,
                        help="model mode: also run the hp_fraction policy on the first N "
                             "decisions and record both argmaxes (legality sanity, not agreement)")
    args = parser.parse_args(argv)

    from .dex import load_showdown_dex
    from .local_showdown import LocalShowdownConfig, LocalShowdownEnv
    from .policy import RandomLegalPolicy, SimpleLegalPolicy
    from .randbat import Gen3RandbatSource
    from .rollout import RolloutConfig, RolloutDriver

    model_mode = args.leaf_eval == "model"
    dex = load_showdown_dex(args.showdown_root)
    set_source = Gen3RandbatSource.from_showdown_root(args.showdown_root)
    base_config = dict(
        worlds=args.worlds,
        search_time_ms=args.search_time_ms,
        threads=args.threads,
        approximate_sleep_turns=not args.strict_sleep,
    )
    config = EngineMctsConfig(
        **base_config,
        leaf_eval="model" if model_mode else "hp_fraction",
        model_path=args.model_path,
        checkpoint_path=args.checkpoint,
        tables_path=args.tables,
        model_device=args.model_device,
        search_sims=args.sims,
        search_batch=args.batch,
        search_depth=args.depth,
        model_priors=not args.no_model_priors,
        selection=args.selection,
        early_stop=args.early_stop,
        early_stop_min_sims=args.early_stop_min_sims,
        fold_cross_check=args.fold_cross_check,
    )
    # Model mode needs the belief candidate-set source: the checkpoint observation's
    # belief columns (candidate variants, possible sets) are part of the
    # surface the model was trained on. With the source attached and the
    # checkpoint's feature masks, the env's Tier-2 trackers may be active —
    # the policy therefore needs the annotation source (below) or a Tier-2-on
    # checkpoint's live fold would present unannotated surfaces at search leaves.
    env_config = LocalShowdownConfig(
        showdown_root=args.showdown_root,
        set_belief_source=True if model_mode else None,
    )
    if model_mode:
        from .local_showdown import env_config_from_checkpoint_provenance  # noqa: PLC0415
        from .neural_policy import (  # noqa: PLC0415
            category_vocab_from_model_config,
            feature_masks_from_model_config,
            load_transformer_model_config,
            observation_spec_from_model_config,
        )

        model_config = load_transformer_model_config(str(args.checkpoint))
        env_config = env_config_from_checkpoint_provenance(
            env_config,
            feature_masks_from_model_config(model_config),
            required_specs=observation_spec_from_model_config(model_config),
            required_vocabs=category_vocab_from_model_config(
                model_config, env_config.resolved_showdown_root()
            ),
            context="engine MCTS model benchmark",
        )
    env = LocalShowdownEnv(env_config)
    annotation_source = EnvTier2AnnotationSource(env)
    policy = EngineMctsPolicy(
        dex=dex, set_source=set_source, config=config, annotation_source=annotation_source
    )
    compare_records: list[dict[str, Any]] = []
    p1_policy: Any = policy
    if model_mode and args.argmax_compare > 0:
        reference = EngineMctsPolicy(
            dex=dex, set_source=set_source, config=EngineMctsConfig(**base_config)
        )
        p1_policy = _ArgmaxComparePolicy(
            policy, reference, limit=args.argmax_compare, records=compare_records
        )
    opponent = RandomLegalPolicy() if args.opponent == "random-legal" else SimpleLegalPolicy()
    driver = RolloutDriver(
        env=env,
        policies={"p1": p1_policy, "p2": opponent},
        config=RolloutConfig(format_id="gen3randombattle"),
    )
    wins = 0
    games = []
    try:
        for offset in range(args.games):
            seed = args.seed_start + offset
            decisions_before = policy.stats.decisions
            fallbacks_before = policy.stats.fallback_decisions
            removed_before = policy.stats.removed_item_decisions
            overrides_before = policy.stats.item_override_decisions
            fallback_reasons_before = Counter(policy.stats.fallback_reasons)
            world_failures_before = Counter(policy.stats.world_failure_reasons)
            result = driver.run(seed=seed, battle_id=f"engine-mcts-bench-{seed}")
            won = result.terminal.winner == "p1"
            wins += int(won)
            game_fallbacks = policy.stats.fallback_decisions - fallbacks_before
            games.append({
                "seed": seed,
                "winner": result.terminal.winner,
                "decision_rounds": result.decision_round_count,
                # Per-battle attribution: fallback walls cluster per battle
                # (an item mutation or Transform fails worlds closed for the
                # REST of that battle), so per-seed deltas are the surface
                # that localizes them.
                "decisions": policy.stats.decisions - decisions_before,
                "fallback_decisions": game_fallbacks,
                "removed_item_decisions": policy.stats.removed_item_decisions - removed_before,
                "item_override_decisions": policy.stats.item_override_decisions - overrides_before,
                "fallback_reasons": dict(
                    Counter(policy.stats.fallback_reasons) - fallback_reasons_before
                ),
                "world_failure_reasons": dict(
                    Counter(policy.stats.world_failure_reasons) - world_failures_before
                ),
            })
            print(
                f"seed {seed}: winner={result.terminal.winner} rounds={result.decision_round_count}"
                + (f" fallbacks={game_fallbacks}" if game_fallbacks else "")
            )
    finally:
        env.close()

    report = {
        "config": {
            "worlds": args.worlds,
            "search_time_ms": args.search_time_ms,
            "threads": args.threads,
            "approximate_sleep_turns": not args.strict_sleep,
            "opponent": args.opponent,
            "games": args.games,
            "leaf_eval": config.leaf_eval,
            "model_path": args.model_path,
            "sims": args.sims,
            "batch": args.batch,
            "depth": args.depth,
            "model_priors": config.model_priors,
            "use_opponent_priors": config.use_opponent_priors,
            "fpu_reduction": config.fpu_reduction,
            **({"selection": "regret"} if config.selection == "regret" else {}),
            "early_stop": config.early_stop,
            "early_stop_min_sims": config.early_stop_min_sims,
        },
        "wins": wins,
        "win_rate": wins / args.games if args.games else 0.0,
        "games": games,
        "engine_mcts": policy.stats.to_dict(),
    }
    if compare_records:
        illegal = [r for r in compare_records if not (r["model_legal"] and r["hp_fraction_legal"])]
        agreements = sum(1 for r in compare_records if r["agree"])
        report["argmax_compare"] = {
            "decisions": len(compare_records),
            "agreements": agreements,
            "illegal_decisions": len(illegal),
            "records": compare_records,
        }
        print(
            f"argmax compare: {agreements}/{len(compare_records)} agree, "
            f"{len(illegal)} illegal decisions (must be 0; agreement not required)"
        )
    # THE FIFTH **AND SEVENTH** WRITERS, both this module's own CLI, and the refusal
    # now dominates BOTH of them.
    #
    # THE SEVENTH WRITER, and why the enumeration said "six". The
    # `print(json.dumps(printable, ...))` below is an UNCONDITIONAL top-level
    # statement of `main`: with a shell redirect and no `--out` it reaches disk
    # having passed no guard at all. The refusal used to sit nine lines down INSIDE
    # `if args.out:`, so it covered the `--out` arm and not the stdout arm -- which
    # is verbatim the shape `_shard_json_text`'s own docstring names ("`--json` and
    # a shell redirect but no `--summary-out`"), reproduced in the module that
    # documents it. Latent rather than live -- no `add_argument` exposes the rollout
    # arm here -- so it was a MISCOUNT of the writer surface rather than a live
    # corruption path, and it is fixed as a miscount: the guard is hoisted above
    # both emissions, and the count is seven.
    #
    # `report` rather than `printable`: `printable` is a derived subset, so guarding
    # the full document covers both the subset that is printed and the whole that is
    # written, and there is no arm on which the refusal is skipped.
    require_rollout_leaf_document_schema(report)
    printable = {k: v for k, v in report.items() if k != "games"}
    if "argmax_compare" in printable:
        printable["argmax_compare"] = {
            k: v for k, v in printable["argmax_compare"].items() if k != "records"
        }
    print(json.dumps(printable, indent=2))
    if args.out:
        # THE FIFTH WRITER. Its `engine_mcts` block is `stats.to_dict()` DIRECTLY --
        # so it has a `decisions` field and no nested `policy_stats`, i.e. exactly
        # the shape `require_banked_shard_witness` refuses -- and it never went near
        # `_write_json`. Refused on the column-keyed walk instead, which is the check
        # that is actually about this payload. Written THROUGH the funnel so the
        # refusal is not a deletable statement standing beside the write.
        write_guarded_document(args.out, report)
    fallback_count = policy.stats.fallback_decisions
    if fallback_count:
        import sys as _sys

        print(
            f"\n{'!' * 72}\n!! {fallback_count} FALLBACK DECISION(S) — reasons: "
            f"{dict(policy.stats.fallback_reasons)}\n"
            f"!! attribute every fallback via world_failure_reasons before accepting a run\n{'!' * 72}",
            file=_sys.stderr,
        )
        if args.fail_on_fallback:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
