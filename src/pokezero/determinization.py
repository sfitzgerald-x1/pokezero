"""Belief-backed start-state materialization for hidden-information search."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
from itertools import permutations
import json
import math
import operator
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

from .actions import MOVE_ACTION_COUNT, canonical_switch_action_map, is_switch_action
from .belief import (
    BeliefEvidence,
    PlayerBeliefView,
    RevealedPokemonBelief,
)
from .env import BattleStartOverride
from .observation import PokeZeroObservationV0
from .policy import PolicyContext
from .public_action_capture import public_action_rounds_from_trajectory_metadata
from .randbat import Gen3RandbatSource, Gen3RandbatVariant, canonical_gen3_randbat_species_id
from .search import StartOverrideSource
from .search_policy import OpponentActionScenario, StartOverridePlanner
from .showdown_fixture import FixturePokemon, pack_team
from .tier2 import canonical_move_id
from .trajectory import TrajectoryStep


DEFAULT_RANDBAT_TEAM_SIZE = 6
DEFAULT_BELIEF_WORLD_SAMPLE_CAP = 4
_STAT_ORDER = ("hp", "atk", "def", "spa", "spd", "spe")
_PINCH_BERRIES = {"salacberry", "petayaberry", "liechiberry"}
_HIDDEN_POWER_IVS: Mapping[str, Mapping[str, int]] = {
    "bug": {"atk": 30, "def": 30, "spd": 30},
    "dark": {},
    "dragon": {"atk": 30},
    "electric": {"spa": 30},
    "fighting": {"def": 30, "spa": 30, "spd": 30, "spe": 30},
    "fire": {"atk": 30, "spa": 30, "spe": 30},
    "flying": {"hp": 30, "atk": 30, "def": 30, "spa": 30, "spd": 30},
    "ghost": {"def": 30, "spd": 30},
    "grass": {"atk": 30, "spa": 30},
    "ground": {"spa": 30, "spd": 30},
    "ice": {"atk": 30, "def": 30},
    "poison": {"def": 30, "spa": 30, "spd": 30},
    "psychic": {"atk": 30, "spe": 30},
    "rock": {"def": 30, "spd": 30, "spe": 30},
    "steel": {"spd": 30},
    "water": {"atk": 30, "def": 30, "spa": 30},
}


@dataclass(frozen=True)
class BeliefWorldSamplingProfile:
    """Public-belief-derived world-count and audit metadata for root search.

    ``sample_count`` is deliberately bounded by the number of concrete public
    variant combinations. The profile never reads the real opponent team.
    """

    sample_cap: int
    sample_count: int
    combination_count: int
    uncertainty_bits: float
    uncertain_slot_count: int
    public_checksum: str

    def to_metadata(self) -> dict[str, object]:
        return {
            "root_puct_belief_world_sample_cap": self.sample_cap,
            "root_puct_belief_world_sample_count": self.sample_count,
            "root_puct_belief_world_combination_count": self.combination_count,
            "root_puct_belief_world_uncertainty_bits": self.uncertainty_bits,
            "root_puct_belief_world_uncertain_slot_count": self.uncertain_slot_count,
            "root_puct_belief_public_checksum": self.public_checksum,
        }


def belief_world_sampling_profile(
    context: PolicyContext,
    *,
    sample_cap: int = DEFAULT_BELIEF_WORLD_SAMPLE_CAP,
    set_source: Gen3RandbatSource | None = None,
    team_size: int = DEFAULT_RANDBAT_TEAM_SIZE,
) -> BeliefWorldSamplingProfile | None:
    """Derive a bounded PIMC world count from player-relative public belief.

    The pre-registered mapping is ``K = min(sample_cap, combination_count)``.
    ``combination_count`` covers both surviving revealed variants and the
    distinct-species hidden backline worlds the materializer can sample. When a
    set source is unavailable, the profile deliberately falls back to revealed
    variants only rather than inventing a hidden-team distribution.
    """

    if sample_cap <= 0:
        raise ValueError("sample_cap must be positive.")
    if team_size <= 0:
        raise ValueError("team_size must be positive.")
    metadata = context.observation.metadata
    if not isinstance(metadata, Mapping):
        return None
    view = player_belief_view_from_payload(metadata.get("belief_view"))
    if view is None:
        return None

    revealed_candidate_counts = tuple(
        _public_revealed_variant_count(
            pokemon,
            set_source=set_source,
            format_id=context.format_id,
        )
        for pokemon in view.opponent_pokemon
    )
    revealed_combination_count = math.prod(revealed_candidate_counts) if revealed_candidate_counts else 1
    hidden_combination_count, hidden_slot_count = _public_hidden_backline_combination_count(
        context=context,
        view=view,
        set_source=set_source,
        team_size=team_size,
    )
    combination_count = revealed_combination_count * hidden_combination_count
    return BeliefWorldSamplingProfile(
        sample_cap=sample_cap,
        sample_count=min(sample_cap, combination_count),
        combination_count=combination_count,
        uncertainty_bits=math.log2(combination_count),
        uncertain_slot_count=sum(count > 1 for count in revealed_candidate_counts) + hidden_slot_count,
        public_checksum=_belief_world_public_checksum(context=context, view=view),
    )


def _public_revealed_variant_count(
    pokemon: RevealedPokemonBelief,
    *,
    set_source: Gen3RandbatSource | None,
    format_id: str,
) -> int:
    """Count the same public catalog worlds that the V2 planner can sample."""

    if set_source is None:
        return max(1, len(pokemon.candidate_variants))
    return max(
        1,
        len(
            _canonical_revealed_variant_payloads(
                pokemon,
                set_source=set_source,
                format_id=format_id,
            )
        ),
    )


def gen3_randbat_belief_start_override_planner(
    set_source: Gen3RandbatSource,
    *,
    team_size: int = DEFAULT_RANDBAT_TEAM_SIZE,
    world_sample_cap: int = DEFAULT_BELIEF_WORLD_SAMPLE_CAP,
) -> StartOverridePlanner:
    """Create a root-PUCT start-override planner from player-relative public belief.

    The returned planner is hidden-info safe: it reads the acting player's observation metadata,
    which contains the player's own request-known team plus public belief about the opponent. It
    does not inspect the opponent's private observation or legal-action mask. It rederives each
    revealed mon from the current catalog and public witness facts, so stale serialized candidate
    payloads cannot make an otherwise legal world unavailable. Each sampled world is shared across
    all candidate root actions for its scenario.
    """

    if team_size <= 0:
        raise ValueError("team_size must be positive.")
    if world_sample_cap <= 0:
        raise ValueError("world_sample_cap must be positive.")

    def planner(
        context: PolicyContext,
        scenario: OpponentActionScenario,
        scenario_index: int,
        rng: random.Random,
    ) -> StartOverrideSource:
        del scenario, scenario_index
        if not set_source.supports(context.format_id):
            return None
        sampled_override, failure_reason = _gen3_randbat_belief_start_override_result(
            context=context,
            set_source=set_source,
            rng=rng,
            team_size=team_size,
            canonicalize_revealed_variants=True,
        )
        if sampled_override is None:
            reason = failure_reason or "unknown reason"

            def missing_override() -> BattleStartOverride:
                raise ValueError(f"start override planner did not produce a sampled world: {reason}")

            missing_override.start_override_id = "gen3-randbat-belief-missing"  # type: ignore[attr-defined]
            return missing_override

        def sample_override() -> BattleStartOverride:
            return sampled_override

        sample_override.start_override_id = "gen3-randbat-belief"  # type: ignore[attr-defined]
        return sample_override

    def sample_count_for_context(context: PolicyContext) -> int:
        profile = belief_world_sampling_profile(
            context,
            sample_cap=world_sample_cap,
            set_source=set_source,
            team_size=team_size,
        )
        return profile.sample_count if profile is not None else 1

    def sampling_metadata_for_context(context: PolicyContext) -> Mapping[str, object]:
        profile = belief_world_sampling_profile(
            context,
            sample_cap=world_sample_cap,
            set_source=set_source,
            team_size=team_size,
        )
        return profile.to_metadata() if profile is not None else {
            "root_puct_belief_world_sampling_profile": "missing"
        }

    planner.planner_id = "gen3-randbat-belief"  # type: ignore[attr-defined]
    planner.scenario_independent = True  # type: ignore[attr-defined]
    planner.sample_count_for_context = sample_count_for_context  # type: ignore[attr-defined]
    planner.sampling_metadata_for_context = sampling_metadata_for_context  # type: ignore[attr-defined]
    return planner


def _belief_world_public_checksum(
    *,
    context: PolicyContext,
    view: PlayerBeliefView,
) -> str:
    """Hash only the player-relative public state that determines world sampling."""

    payload = {
        "format_id": context.format_id,
        "self_slot": view.self_slot,
        "opponent_slot": view.opponent_slot,
        "opponent_pokemon": [pokemon.to_overlay_payload() for pokemon in view.opponent_pokemon],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _public_hidden_backline_combination_count(
    *,
    context: PolicyContext,
    view: PlayerBeliefView,
    set_source: Gen3RandbatSource | None,
    team_size: int,
) -> tuple[int, int]:
    """Count the public hidden-team branch space used by ``_sample_hidden_backline``.

    The sampler draws distinct species and then one set variant for each. The
    elementary-symmetric recurrence counts that weighted without-replacement
    space exactly, including public switch/move-slot constraints and ordering
    because packed-team order is observable to replay materialization.
    """

    hidden_slots = max(0, team_size - len(view.opponent_pokemon))
    if hidden_slots == 0 or set_source is None:
        return 1, 0
    used_species = {_normalize_species_id(pokemon.species) for pokemon in view.opponent_pokemon}
    team_index_constraints = _public_opponent_team_index_constraints(
        context,
        opponent_slot=view.opponent_slot,
        team_size=team_size,
    )
    if team_index_constraints is None:
        return 1, hidden_slots
    move_slot_constraints = _public_opponent_move_slot_constraints(context, view.opponent_slot)
    constrained_count = 1
    constrained_uncertain_slots = 0
    for species in sorted(team_index_constraints):
        if species in used_species:
            continue
        universe = set_source.universe_for(species)
        if universe is None:
            return 1, hidden_slots
        moves = tuple(
            move
            for _slot, move in sorted(move_slot_constraints.get(species, {}).items())
            if str(move).strip()
        )
        summary = (
            set_source.summarize(
                format_id=context.format_id,
                species=universe.species,
                revealed_moves=moves,
            )
            if moves
            else None
        )
        variants = (
            tuple(summary.candidate_variants)
            if summary is not None
            else tuple(variant.to_summary() for variant in universe.variants)
        )
        if not variants:
            return 1, hidden_slots
        constrained_count *= len(variants)
        constrained_uncertain_slots += int(len(variants) > 1)
        used_species.add(species)
        hidden_slots -= 1
    if hidden_slots < 0:
        return 1, 0
    variant_counts = tuple(
        len(universe.variants)
        for universe in set_source.universes.values()
        if universe.variants and _normalize_species_id(universe.species) not in used_species
    )
    if len(variant_counts) < hidden_slots:
        return 1, constrained_uncertain_slots + hidden_slots
    return (
        constrained_count * _ordered_distinct_variant_combination_count(variant_counts, hidden_slots),
        constrained_uncertain_slots + hidden_slots,
    )


def _ordered_distinct_variant_combination_count(
    variant_counts: Sequence[int],
    slots: int,
) -> int:
    """Return ordered distinct-species variant assignments for ``slots`` team slots."""

    elementary = [0] * (slots + 1)
    elementary[0] = 1
    for count in variant_counts:
        for index in range(slots, 0, -1):
            elementary[index] += elementary[index - 1] * count
    return elementary[slots] * math.factorial(slots)


def gen3_randbat_belief_start_override(
    *,
    context: PolicyContext,
    set_source: Gen3RandbatSource,
    rng: random.Random,
    team_size: int = DEFAULT_RANDBAT_TEAM_SIZE,
) -> BattleStartOverride | None:
    """Sample one complete custom-game start override from the acting player's belief.

    Returns ``None`` when the current observation lacks enough request-known self-team data to build
    a faithful packed team. Replay consistency checks then keep bad sampled worlds from being scored.
    """
    override, _reason = _gen3_randbat_belief_start_override_result(
        context=context,
        set_source=set_source,
        rng=rng,
        team_size=team_size,
    )
    return override


def _gen3_start_prefix(context: PolicyContext, set_source: Gen3RandbatSource, team_size: int):
    if team_size <= 0:
        raise ValueError("team_size must be positive.")
    if not set_source.supports(context.format_id):
        return None, "unsupported format"
    metadata = context.observation.metadata
    if not isinstance(metadata, Mapping):
        return None, "observation metadata is missing"
    view = player_belief_view_from_payload(metadata.get("belief_view"))
    if view is None:
        return None, "belief_view is missing or invalid"
    self_team, self_team_failure = _self_team_from_metadata_result(
        _root_self_team_payload(context, team_size=team_size) or metadata.get("self_team"),
        team_size=team_size,
        set_source=set_source,
    )
    if self_team is None:
        return None, self_team_failure or "request-known self_team is missing or inconsistent"
    team_index_constraints = _public_opponent_team_index_constraints(
        context,
        opponent_slot=view.opponent_slot,
        team_size=team_size,
    )
    if team_index_constraints is None:
        return None, "public opponent switch constraints are inconsistent"
    return (view, self_team, team_index_constraints), None


def _gen3_randbat_belief_start_override_result(
    *,
    context: PolicyContext,
    set_source: Gen3RandbatSource,
    rng: random.Random,
    team_size: int = DEFAULT_RANDBAT_TEAM_SIZE,
    witnessed_fallback: bool = False,
    canonicalize_revealed_variants: bool = False,
    set_posteriors: Any = None,
    joint_opponent_team: Any = None,
    required_hidden_species: str | None = None,
    hidden_weights: Mapping[str, Sequence[float]] | None = None,
    hidden_rules: "GeneratorTeamRules | None" = None,
    _start_fact=operator.call,
) -> tuple[BattleStartOverride | None, str | None]:
    """Return a sampled start override plus a public-data failure reason for diagnostics.

    ``set_posteriors`` (None: today's uniform draw) is set_posterior.posterior's mapping for this root, or a zero-argument
    callable returning it (evaluated once, when the first revealed opponent is drawn): each revealed opponent's variant is
    then set_posterior.draw's over the sampler's own survivors, which is today's call when their weights are equal.
    ``hidden_weights`` (None: today's uniform backline) maps each source species key to its generator weights in source
    order (set_posterior_tables.k1_prior); the random hidden backline then draws only species with positive weight and
    each member's variant in proportion to its weights (_sample_hidden_backline). ``hidden_rules`` (requires
    ``hidden_weights``; None: the species draw ignores the team rules) is generator_team_rules(): the backline's species
    are then drawn as the generator draws them, under its team rules given the team so far (_sample_capped_hidden_backline).
    """

    prefix, reason = _start_fact(_gen3_start_prefix, context, set_source, team_size)
    if prefix is None:
        return None, reason
    view, self_team, team_index_constraints = prefix
    if joint_opponent_team is not None:
        if required_hidden_species is not None:
            raise ValueError("direct hidden-species conditioning requires the independent backline sampler")
        opponent_team, opponent_team_failure = tuple(joint_opponent_team(rng)), None
    else:
        opponent_team, opponent_team_failure = _opponent_team_from_belief_result(
            view,
            set_source=set_source,
            format_id=context.format_id,
            rng=rng,
            team_size=team_size,
            move_slot_constraints=_start_fact(_public_opponent_move_slot_constraints, context, view.opponent_slot),
            team_index_constraints=team_index_constraints,
            public_context=context,
            witnessed_fallback=witnessed_fallback,
            canonicalize_revealed_variants=canonicalize_revealed_variants,
            set_posteriors=set_posteriors,
            **({} if required_hidden_species is None else {"required_hidden_species": required_hidden_species}),
            **({} if hidden_weights is None else {"hidden_weights": hidden_weights}),
            **({} if hidden_rules is None else {"hidden_rules": hidden_rules}),
        )
    if opponent_team is None:
        return None, opponent_team_failure or "opponent belief could not be materialized"
    if view.self_slot not in {"p1", "p2"} or view.opponent_slot not in {"p1", "p2"}:
        return None, "belief_view player slots are invalid"
    return (
        BattleStartOverride(
            player_teams={
                view.self_slot: _start_fact(pack_team, self_team),
                view.opponent_slot: pack_team(opponent_team),
            },
            observation_format_id=context.format_id,
        ),
        None,
    )


def _root_self_team_payload(context: PolicyContext, *, team_size: int) -> Any:
    """Return the earliest request-known self-team snapshot for root replay materialization."""

    for step in context.trajectory.steps:
        if step.player_id != context.player_id:
            continue
        metadata = step.observation.metadata
        if not isinstance(metadata, Mapping):
            continue
        rows = _as_sequence(metadata.get("self_team"))
        if len(rows) == team_size:
            return rows
    return None


def _public_opponent_move_slot_constraints(
    context: PolicyContext,
    opponent_slot: str,
) -> dict[str, dict[int, str]]:
    """Map public opponent moves back to recorded move slots for replay-prefix fidelity.

    Prefix replay must resubmit historic opponent choices by move slot. The slot index is part of the
    recorded trajectory, but the move name is taken only from the acting player's public event log.
    This avoids reading opponent-private request moves while still forcing already-revealed moves into
    the slots needed to reproduce the public history.
    """

    own_observations = _own_observations_by_decision_round(context)
    public_rounds = public_action_rounds_from_trajectory_metadata(context.trajectory)
    active_species_by_turn = {
        turn_index: species
        for turn_index, observation in own_observations.items()
        if (species := _public_opponent_active_species(observation)) is not None
    }
    constraints: dict[str, dict[int, str]] = {}
    for step in context.trajectory.steps:
        if step.player_id != opponent_slot or not 0 <= step.action_index < 4:
            continue
        species = active_species_by_turn.get(step.turn_index)
        if species is None:
            continue
        identifier = public_rounds.get(step.turn_index, None)
        public_action = identifier.actions.get(opponent_slot) if identifier is not None else None
        move = public_action.move_id if public_action is not None and public_action.kind == "move" else None
        if move is None:
            move = _public_move_after_decision_round(
                own_observations,
                opponent_slot=opponent_slot,
                self_slot=context.player_id,
                species=species,
                turn_index=step.turn_index,
            )
        if move is None:
            continue
        species_key = _normalize_species_id(species)
        slot_constraints = constraints.setdefault(species_key, {})
        existing = slot_constraints.get(step.action_index)
        if existing is not None and _normalize_id(existing) != _normalize_id(move):
            continue
        slot_constraints[step.action_index] = move
    return {
        species_key: _sanitized_move_slot_constraints(slot_constraints)
        for species_key, slot_constraints in constraints.items()
    }


def _sanitized_move_slot_constraints(slot_constraints: Mapping[int, str]) -> dict[int, str]:
    """Drop every pin for a move that was attributed to more than one slot.

    A move pinned at two slots is physically impossible; it means our public
    slot attribution is unreliable for that move (e.g. a Sleep Talk-called
    move recorded at the caller's slot). Keeping either pin would exclude
    every candidate variant (`_fixture_with_move_slot_constraints` rejects
    duplicate assignments), turning the species into a permanent sampling
    dead-end. A dropped pin merely loosens the constraint.
    """

    slots_by_move: dict[str, set[int]] = {}
    for slot, move in slot_constraints.items():
        slots_by_move.setdefault(_normalize_id(move), set()).add(slot)
    contradicted = {move for move, slots in slots_by_move.items() if len(slots) > 1}
    return {
        slot: move
        for slot, move in slot_constraints.items()
        if _normalize_id(move) not in contradicted
    }


def _public_opponent_team_index_constraints(
    context: PolicyContext,
    *,
    opponent_slot: str,
    team_size: int,
) -> dict[str, int] | None:
    """Constraints only. See `_public_opponent_team_index_walk` for the walk."""
    walk = _public_opponent_team_index_walk(
        context, opponent_slot=opponent_slot, team_size=team_size
    )
    if walk is None or walk[2] is not None:
        return None if walk is None else walk[0]
    rounds = public_action_rounds_from_trajectory_metadata(context.trajectory)
    transitions = [row for round_ in rounds.values()
                   if round_.turn_index < context.decision_round_index
                   and round_.team_transitions is not None
                   for row in round_.team_transitions if row["player_id"] == opponent_slot]
    if not transitions:
        return walk[0]  # Legacy evidence cannot invent an unindexed transition.
    names = {_normalize_species_id(row["species"]) for row in transitions}
    names.update(_normalize_species_id(species)
                 for observation in _own_observations_by_decision_round(context).values()
                 if (species := _public_opponent_active_species(observation)) is not None)
    pins = walk[0]
    unknown = sorted(names - pins.keys())
    available = [index for index in range(team_size) if index not in pins.values()]
    if team_size > DEFAULT_RANDBAT_TEAM_SIZE or len(unknown) > len(available):
        return None
    survivors = []
    # At most six public species / 720 hypotheses. Anonymous hidden slots do
    # not multiply evidence. Keep correlations until each full walk is checked.
    for positions in permutations(available, len(unknown)):
        hypothesis = {**pins, **dict(zip(unknown, positions))}
        candidate = _public_opponent_team_index_walk(
            context, opponent_slot=opponent_slot, team_size=team_size,
            party_index_by_species=hypothesis,
        )
        if (candidate is not None and candidate[2] is not None
                and all(hypothesis.get(name) == index for name, index in candidate[0].items())):
            survivors.append(candidate[0])
    if not survivors:
        return None
    return {name: index for name, index in survivors[0].items()
            if all(candidate.get(name) == index for candidate in survivors[1:])}


def _public_opponent_team_index_walk(
    context: PolicyContext,
    *,
    opponent_slot: str,
    team_size: int,
    party_index_by_species: Mapping[str, int] | None = None,
    sampled_party_species: Sequence[str] | None = None,
    failure_witness: dict[str, object] | None = None,
) -> tuple[dict[str, int], list[int], int | None] | None:
    """Map public opponent switch targets back to recorded packed-team indices.

    Replay submits historical opponent switch actions by action index. In Showdown, that action
    index decodes through the opponent's private team order, so a sampled packed team must put a
    publicly switched-in species at the same party index that the recorded action targeted. The
    switch action index comes from the replay trajectory; the target species comes only from public
    switch/drag/replace lines visible in the acting player's observations.

    `sampled_party_species` is reserved for the opt-in policy opponent's own
    hypothesized party after sampling, not for deriving belief constraints.
    It supplies original slots inside that world, so public switch/drag species
    can evolve its order without trusting another world's numeric labels.
    """

    constraints: dict[str, int] = {}
    current_order: list[int] = []
    active_position: int | None = None
    active_species: str | None = None
    turn_index: int | None = None
    evidence_source: str | None = None

    def reject(
        site: str, *, species: str | None = None,
        team_index: int | None = None, action_index: int | None = None,
    ) -> None:
        # Observational only: snapshot the contradiction before returning the
        # same None as before. Never re-walk, repair constraints, or read an
        # opposing private request to make the permutation succeed.
        if failure_witness is not None:
            failure_witness.update({
                "site": site,
                "turn_index": turn_index,
                "team_size": team_size,
                "species": _normalize_species_id(species)[:64] if species else None,
                "requested_index": team_index,
                "action_index": action_index,
                "evidence_source": evidence_source,
                "sampled_party_mode": sampled_party_species is not None,
                "active_species": (
                    _normalize_species_id(active_species)[:64] if active_species else None
                ),
                "active_position": active_position,
                "constraints": {
                    key[:64]: value for key, value in list(constraints.items())[:6]
                },
                "current_order": list(current_order[:6]),
            })
        return None

    if team_size <= 0:
        return reject("nonpositive_team_size")
    own_observations = _own_observations_by_decision_round(context)
    public_rounds = public_action_rounds_from_trajectory_metadata(context.trajectory)
    if sampled_party_species is not None:
        # This is the hypothesized OWN party of the policy opponent, never the
        # real opposing request. Original slots are known *inside this sampled
        # world*, including a newly dragged species whose slot is not public.
        # Do not use this mode when deriving constraints for belief sampling.
        sampled = [_normalize_species_id(name) for name in sampled_party_species]
        if (len(sampled) != team_size or any(not name for name in sampled)
                or len(set(sampled)) != team_size):
            return reject("invalid_sampled_party")
        constraints = {name: index for index, name in enumerate(sampled)}
    current_order = list(range(team_size))
    if own_observations:
        first_turn = min(own_observations)
        if first_turn == 0:
            turn_index = first_turn
            evidence_source = "initial_observed_active"
            active_species = _public_opponent_active_species(own_observations[first_turn])
            if active_species is not None:
                if not _assign_team_index_constraint(
                    constraints,
                    species=active_species,
                    team_index=0,
                    team_size=team_size,
                ):
                    return reject("initial_constraint_conflict", species=active_species,
                                  team_index=0)
                active_position = 0

    opponent_steps_by_turn: dict[int, list[TrajectoryStep]] = {}
    for step in context.trajectory.steps:
        if step.player_id == opponent_slot and step.turn_index < context.decision_round_index:
            opponent_steps_by_turn.setdefault(step.turn_index, []).append(step)

    # Exact captured rounds include forced replacements even when there was no
    # opposing trajectory step. A party-aware caller resolves their original
    # indices; the constraints caller enumerates public assignments if needed.
    # Observations alone may detect missing evidence, never supply a slot swap.
    observed_transition_rounds = (
        {
            turn - 1
            for turn in own_observations
            if 0 < turn <= context.decision_round_index
        }
        if party_index_by_species is not None or sampled_party_species is not None
        else set()
    )
    exact_rounds = {turn for turn, row in public_rounds.items()
                    if row.team_transitions is not None}
    for turn_index in sorted(set(opponent_steps_by_turn) | observed_transition_rounds | exact_rounds):
        if turn_index < 0 or turn_index >= context.decision_round_index:
            continue
        round_ = public_rounds.get(turn_index)
        exact_transitions = (None if round_ is None or round_.team_transitions is None else
                             [row for row in round_.team_transitions
                              if row["player_id"] == opponent_slot])
        if exact_transitions is not None:
            public_action = round_.actions.get(opponent_slot)
            switch_steps = [step for step in opponent_steps_by_turn.get(turn_index, ())
                            if is_switch_action(step.action_index)]
            if len(switch_steps) > 1:
                return reject("multiple_recorded_switches_in_round")
            indexed_species = (public_action.switched_species
                               if public_action is not None and public_action.kind == "switch"
                               else None)
            indexed_consumed = False
            for transition in exact_transitions:
                species = _normalize_species_id(transition["species"])
                evidence_source = "exact_public_transition"
                if transition["kind"] == "replace":
                    # Identity revelation is not a Showdown party-slot swap.
                    return reject("unsupported_public_replace", species=species)
                selected_switch = (not indexed_consumed and transition["kind"] == "switch"
                                   and indexed_species is not None
                                   and species == _normalize_species_id(indexed_species))
                if selected_switch:
                    indexed_consumed = True
                indexed = selected_switch and bool(switch_steps)
                original_index = constraints.get(species)
                if original_index is None and party_index_by_species is not None:
                    original_index = party_index_by_species.get(species)
                if indexed and sampled_party_species is None and active_position is not None:
                    action_index = switch_steps[0].action_index
                    targets = canonical_switch_action_map(active_position, team_size=team_size)
                    switch_slot = action_index - MOVE_ACTION_COUNT
                    if switch_slot >= len(targets):
                        return reject("invalid_recorded_switch_slot", action_index=action_index)
                    target_index = current_order[targets[switch_slot]]
                    if original_index is not None and original_index != target_index:
                        return reject("switch_constraint_conflict", species=species,
                                      team_index=target_index, action_index=action_index)
                    original_index = target_index
                if original_index is None:
                    active_species, active_position = species, None
                    continue
                if not _assign_team_index_constraint(
                    constraints, species=species, team_index=original_index, team_size=team_size,
                ):
                    return reject("replacement_constraint_conflict", species=species,
                                  team_index=original_index)
                if active_position is not None and current_order[active_position] == original_index:
                    return reject("public_transition_to_active", species=species,
                                  team_index=original_index)
                active_position = _move_constrained_species_to_active_position(
                    current_order, original_index, active_position=active_position,
                )
                active_species = species
            if indexed_species is not None and not indexed_consumed:
                return reject("recorded_switch_missing_from_public_slice", species=indexed_species)
            next_active = _public_opponent_active_species(own_observations.get(turn_index + 1))
            if (next_active is not None and (active_species is None or
                    _normalize_species_id(next_active) != _normalize_species_id(active_species))):
                active_species, active_position = next_active, None
            continue
        for step in opponent_steps_by_turn.get(turn_index, ()):
            if not (is_switch_action(step.action_index) and active_position is not None):
                continue
            switch_slot = step.action_index - MOVE_ACTION_COUNT
            try:
                switch_targets = canonical_switch_action_map(active_position, team_size=team_size)
            except ValueError:
                switch_targets = ()
            if switch_slot >= len(switch_targets):
                continue
            identifier = public_rounds.get(turn_index, None)
            public_action = identifier.actions.get(opponent_slot) if identifier is not None else None
            evidence_source = "captured_public_action" if public_action is not None else None
            switch_species = (
                public_action.switched_species
                if public_action is not None and public_action.kind == "switch"
                else None
            )
            # Without the captured selected-action identity a rolling window
            # cannot distinguish a successful voluntary switch, a later drag,
            # or a stale event. Never bind its last species to a numeric label.
            if public_action is None:
                return reject("recorded_switch_identity_unavailable", action_index=step.action_index)
            if switch_species is None:
                continue
            target_position = switch_targets[switch_slot]
            if sampled_party_species is not None:
                # Request indices belong to the recorded world; sampled worlds
                # resolve public identities in their own hypothesized party.
                initial = constraints.get(_normalize_species_id(switch_species))
                if initial is None:
                    return reject("sampled_switch_species_missing", species=switch_species,
                                  action_index=step.action_index)
                target_position = current_order.index(initial)
                if target_position == active_position:
                    return reject("sampled_switch_to_active", species=switch_species,
                                  team_index=initial, action_index=step.action_index)
            target_index = current_order[target_position]
            if not _assign_team_index_constraint(
                constraints,
                species=switch_species,
                team_index=target_index,
                team_size=team_size,
            ):
                return reject("switch_constraint_conflict", species=switch_species,
                              team_index=target_index, action_index=step.action_index)
            current_order[active_position], current_order[target_position] = (
                current_order[target_position],
                current_order[active_position],
            )
            active_species = switch_species
            active_position = 0

        next_active = _public_opponent_active_species(own_observations.get(turn_index + 1))
        if next_active is None:
            continue
        next_key = _normalize_species_id(next_active)
        # A rolling event window cannot prove the number/order of unindexed
        # switch-ins. Keep legacy action-indexed walks, but never certify an
        # extra swap merely from the final active or a stale event line.
        evidence_source = "observed_active"
        if sampled_party_species is not None and next_key not in constraints:
            return reject("sampled_observed_species_missing", species=next_active)
        if active_species is None or next_key != _normalize_species_id(active_species):
            active_species = next_active
            active_position = None
    # `current_order[p]` is the ORIGINAL team index sitting at request slot p --
    # i.e. the permutation Showdown has built up through switch-ins. Returned
    # alongside the constraints so callers that need the request ORDER (the
    # opponent action head's label space) reuse this walk instead of writing a
    # parallel one. `active_position is None` means the walk lost track and the
    # order must not be trusted.
    return constraints, current_order, active_position


def _move_constrained_species_to_active_position(
    current_order: list[int],
    initial_index: int,
    *,
    active_position: int | None,
) -> int | None:
    try:
        current_position = current_order.index(initial_index)
    except ValueError:
        return None
    if active_position is None:
        return None
    if current_position != active_position:
        current_order[active_position], current_order[current_position] = (
            current_order[current_position],
            current_order[active_position],
        )
    return 0


def _assign_team_index_constraint(
    constraints: dict[str, int],
    *,
    species: str,
    team_index: int,
    team_size: int,
) -> bool:
    if team_index < 0 or team_index >= team_size:
        return False
    species_key = _normalize_species_id(species)
    existing = constraints.get(species_key)
    if existing is not None:
        return existing == team_index
    if any(index == team_index for key, index in constraints.items() if key != species_key):
        return False
    constraints[species_key] = team_index
    return True


def _public_switch_after_decision_round(
    observations_by_turn: Mapping[int, PokeZeroObservationV0],
    *,
    opponent_slot: str,
    self_slot: str,
    turn_index: int,
) -> str | None:
    next_observation = observations_by_turn.get(turn_index + 1)
    if next_observation is None:
        return None
    for line in reversed(_recent_public_events(next_observation)):
        species = _switch_species_from_public_event_line(
            line,
            opponent_slot=opponent_slot,
            self_slot=self_slot,
        )
        if species is not None:
            return species
    return None


def _switch_species_from_public_event_line(
    line: str,
    *,
    opponent_slot: str,
    self_slot: str,
) -> str | None:
    parts = str(line).split("|")
    if len(parts) < 4 or parts[1] not in {"switch", "drag", "replace"}:
        return None
    actor = parts[2]
    if not _public_actor_matches_slot(actor, slot=opponent_slot, self_slot=self_slot):
        return None
    return _species_from_switch_details(parts[3]) or _species_from_public_actor(actor)


def _species_from_switch_details(details: str) -> str | None:
    species = str(details).split(",", 1)[0].strip()
    return species or None


def _own_observations_by_decision_round(context: PolicyContext) -> dict[int, PokeZeroObservationV0]:
    observations: dict[int, PokeZeroObservationV0] = {
        context.decision_round_index: context.observation,
    }
    for step in context.trajectory.steps:
        if step.player_id == context.player_id:
            observations.setdefault(step.turn_index, step.observation)
    return observations


def _public_opponent_active_species(observation: PokeZeroObservationV0 | None) -> str | None:
    if observation is None:
        return None
    metadata = observation.metadata
    if not isinstance(metadata, Mapping):
        return None
    active = metadata.get("opponent_active")
    if not isinstance(active, Mapping):
        return None
    return _optional_text(active.get("species"))


def _public_move_after_decision_round(
    observations_by_turn: Mapping[int, PokeZeroObservationV0],
    *,
    opponent_slot: str,
    self_slot: str,
    species: str,
    turn_index: int,
) -> str | None:
    next_observation = observations_by_turn.get(turn_index + 1)
    if next_observation is None:
        return None
    # The public-event window is rolling, so the same active mon's older move can still be present.
    # Walk backward through the next decision observation and take the newest matching move line.
    for line in reversed(_recent_public_events(next_observation)):
        move = _move_from_public_event_line(
            line,
            opponent_slot=opponent_slot,
            self_slot=self_slot,
            species=species,
        )
        if move is not None:
            return move
    return None


def _recent_public_events(observation: PokeZeroObservationV0) -> tuple[str, ...]:
    metadata = observation.metadata
    if not isinstance(metadata, Mapping):
        return ()
    return tuple(str(line) for line in _as_sequence(metadata.get("recent_public_events")))


def _move_from_public_event_line(
    line: str,
    *,
    opponent_slot: str,
    self_slot: str,
    species: str,
) -> str | None:
    parts = str(line).split("|")
    if len(parts) < 4 or parts[1] != "move":
        return None
    if _called_move_line(parts):
        return None
    actor = parts[2]
    if not _public_actor_matches_slot(actor, slot=opponent_slot, self_slot=self_slot):
        return None
    actor_species = _species_from_public_actor(actor)
    if actor_species is not None and _normalize_species_id(actor_species) != _normalize_species_id(species):
        return None
    return _optional_text(parts[3])


def _called_move_line(parts: Sequence[str]) -> bool:
    for token in parts[4:]:
        text = str(token).strip()
        if not text.startswith("[from]"):
            continue
        normalized = _normalize_id(text)
        if "lockedmove" in normalized:
            continue
        return True
    return False


def _public_actor_matches_slot(actor: str, *, slot: str, self_slot: str) -> bool:
    normalized = str(actor).strip().lower()
    if normalized.startswith(slot.lower()):
        return True
    if normalized.startswith("opponent"):
        return slot != self_slot
    if normalized.startswith("self"):
        return slot == self_slot
    return False


def _species_from_public_actor(actor: str) -> str | None:
    if ":" not in actor:
        return None
    return _optional_text(actor.split(":", 1)[1])


def player_belief_view_from_payload(payload: Any) -> PlayerBeliefView | None:
    if not isinstance(payload, Mapping):
        return None
    self_slot = _optional_slot(payload.get("self_slot"))
    opponent_slot = _optional_slot(payload.get("opponent_slot"))
    if self_slot is None or opponent_slot is None or self_slot == opponent_slot:
        return None
    return PlayerBeliefView(
        self_slot=self_slot,
        opponent_slot=opponent_slot,
        self_pokemon=tuple(
            pokemon
            for raw in _as_sequence(payload.get("self_pokemon"))
            if (pokemon := _revealed_pokemon_from_payload(raw)) is not None
        ),
        opponent_pokemon=tuple(
            pokemon
            for raw in _as_sequence(payload.get("opponent_pokemon"))
            if (pokemon := _revealed_pokemon_from_payload(raw)) is not None
        ),
    )


def _self_team_from_metadata(
    payload: Any,
    *,
    team_size: int,
    set_source: Gen3RandbatSource,
) -> tuple[FixturePokemon, ...] | None:
    """Return a reconstructible request-known team without exposing diagnostic details."""

    team, _failure = _self_team_from_metadata_result(
        payload,
        team_size=team_size,
        set_source=set_source,
    )
    return team


def _self_team_from_metadata_result(
    payload: Any,
    *,
    team_size: int,
    set_source: Gen3RandbatSource,
) -> tuple[tuple[FixturePokemon, ...] | None, str | None]:
    """Return a fixture team or a stable public failure category for Root-PUCT telemetry."""

    rows = _as_sequence(payload)
    if len(rows) != team_size:
        return None, "request-known self_team has an unexpected member count"
    team: list[FixturePokemon] = []
    for row in rows:
        if not isinstance(row, Mapping):
            return None, "request-known self_team contains an invalid member"
        species = _optional_text(row.get("species"))
        request_moves = _moves_from_payload(row.get("moves"))
        if species is None or not request_moves:
            return None, "request-known self_team member is missing species or moves"
        # Showdown uses resolved-power request IDs such as ``return102``. Custom
        # replay teams require the canonical move ID (``return``) instead.
        moves = tuple(canonical_move_id(move) for move in request_moves)
        level = _level_from_details(_optional_text(row.get("details"))) or 100
        spread = _gen3_randbat_fixture_spread(
            row,
            species=species,
            moves=moves,
            item=_optional_text(row.get("item")),
            level=level,
            set_source=set_source,
        )
        if spread is None:
            return None, "request-known self_team fixture stats cannot be reconstructed"
        team.append(
            FixturePokemon(
                species=species,
                moves=moves,
                ability=_optional_text(row.get("ability")),
                item=_optional_text(row.get("item")),
                level=level,
                gender=_gender_from_details(_optional_text(row.get("details"))),
                evs=spread["evs"],
                ivs=spread["ivs"],
            )
        )
    return tuple(team), None


def _gen3_randbat_fixture_spread(
    row: Mapping[str, Any],
    *,
    species: str,
    moves: tuple[str, ...],
    item: str | None,
    level: int,
    set_source: Gen3RandbatSource,
) -> dict[str, Mapping[str, int]] | None:
    """Mirror Showdown's Gen 3 randbat EV/IV recipe for request-known self Pokemon.

    If the request includes actual stats, fail closed unless the reconstructed spread reproduces
    them exactly. Simplified fixture rows without stats keep the default randbat spread.
    """

    evs = {stat: 85 for stat in _STAT_ORDER}
    ivs = {stat: 31 for stat in _STAT_ORDER}
    # Request payloads encode dynamic-power moves as ids such as ``return102``.
    # Normalize aliases before applying Showdown's Gen 3 stat rules.
    normalized_moves = tuple(canonical_move_id(move) for move in moves)
    hidden_power_type = _hidden_power_type(normalized_moves)
    if hidden_power_type is not None:
        for stat, value in _HIDDEN_POWER_IVS.get(hidden_power_type, {}).items():
            ivs[stat] = value

    base_stats = _base_stats_for_species(set_source, species)
    observed_stats = _stats_from_payload(row.get("stats"))
    if observed_stats and base_stats is None:
        return None

    if base_stats is not None:
        _adjust_hp_evs(
            evs=evs,
            ivs=ivs,
            base_hp=base_stats["hp"],
            level=level,
            moves=normalized_moves,
            item=item,
        )

    if _should_minimize_confusion_damage(normalized_moves, set_source.move_metadata):
        evs["atk"] = 0
        ivs["atk"] = (ivs["atk"] or 31) - 28 if hidden_power_type is not None else 0

    if base_stats is not None:
        _adjust_post_attack_hp_evs(
            evs=evs,
            ivs=ivs,
            base_hp=base_stats["hp"],
            level=level,
            moves=normalized_moves,
            item=item,
        )

    if observed_stats:
        computed = _computed_stats(base_stats, evs=evs, ivs=ivs, level=level) if base_stats is not None else None
        if computed is None or any(computed.get(stat) != value for stat, value in observed_stats.items()):
            return None
    return {"evs": evs, "ivs": ivs}


def _opponent_team_from_belief(
    view: PlayerBeliefView,
    *,
    set_source: Gen3RandbatSource,
    format_id: str,
    rng: random.Random,
    team_size: int,
    move_slot_constraints: Mapping[str, Mapping[int, str]] | None = None,
    team_index_constraints: Mapping[str, int] | None = None,
) -> tuple[FixturePokemon, ...] | None:
    team, _reason = _opponent_team_from_belief_result(
        view,
        set_source=set_source,
        format_id=format_id,
        rng=rng,
        team_size=team_size,
        move_slot_constraints=move_slot_constraints,
        team_index_constraints=team_index_constraints,
    )
    return team


def _opponent_team_from_belief_result(
    view: PlayerBeliefView,
    *,
    set_source: Gen3RandbatSource,
    format_id: str,
    rng: random.Random,
    team_size: int,
    move_slot_constraints: Mapping[str, Mapping[int, str]] | None = None,
    team_index_constraints: Mapping[str, int] | None = None,
    witnessed_fallback: bool = False,
    canonicalize_revealed_variants: bool = False,
    public_context: PolicyContext | None = None,
    set_posteriors: Any = None,
    required_hidden_species: str | None = None,
    hidden_weights: Mapping[str, Sequence[float]] | None = None,
    hidden_rules: "GeneratorTeamRules | None" = None,
) -> tuple[tuple[FixturePokemon, ...] | None, str | None]:
    team: list[FixturePokemon] = []
    used_species: set[str] = set()
    posteriors = set_posteriors() if callable(set_posteriors) else set_posteriors
    for belief in view.opponent_pokemon:
        fixture = _sample_revealed_opponent_fixture(
            belief,
            set_source=set_source,
            format_id=format_id,
            rng=rng,
            move_slot_constraints=move_slot_constraints,
            witnessed_fallback=witnessed_fallback,
            canonicalize_revealed_variants=canonicalize_revealed_variants,
            set_posterior=None if posteriors is None else _species_set_posterior(posteriors, belief),
        )
        if fixture is None:
            return None, f"opponent {belief.species} could not be sampled from public belief"
        team.append(fixture)
        used_species.add(_normalize_species_id(fixture.species))
    hidden_needed = team_size - len(team)
    if hidden_needed < 0:
        return None, "opponent belief has more revealed pokemon than team slots"
    constrained_hidden = _sample_constrained_hidden_backline(
        set_source,
        format_id=format_id,
        used_species=used_species,
        team_index_constraints=team_index_constraints or {},
        move_slot_constraints=move_slot_constraints or {},
        count_limit=hidden_needed,
        rng=rng,
        **({} if hidden_weights is None else {"weights": hidden_weights}),
    )
    if constrained_hidden is None:
        return None, "public constrained hidden opponent species could not be sampled"
    team.extend(constrained_hidden)
    hidden_needed = team_size - len(team)
    hidden = _sample_hidden_backline(
        set_source,
        used_species=used_species,
        count=hidden_needed,
        rng=rng,
        **({} if required_hidden_species is None else {"required_species": required_hidden_species}),
        **({} if hidden_weights is None else {"weights": hidden_weights}),
        **({} if hidden_rules is None else {"rules": hidden_rules}),
    )
    if hidden is None:
        return None, "random hidden opponent backline could not be sampled"
    constrained_team = _fixture_team_with_index_constraints(
        tuple(team + list(hidden)),
        team_index_constraints or {},
        team_size=team_size,
        public_context=public_context,
        opponent_slot=view.opponent_slot,
    )
    if constrained_team is None:
        return None, "sampled opponent team could not satisfy public team slot constraints"
    return constrained_team, None


def _fixture_team_with_index_constraints(
    team: tuple[FixturePokemon, ...],
    constraints: Mapping[str, int],
    *,
    team_size: int,
    public_context: PolicyContext | None = None,
    opponent_slot: str | None = None,
) -> tuple[FixturePokemon, ...] | None:
    if len(team) != team_size:
        return None
    if not constraints and public_context is None:
        return team
    slots: list[FixturePokemon | None] = [None] * team_size
    unconstrained: list[FixturePokemon] = []
    for fixture in team:
        species_key = _normalize_species_id(fixture.species)
        target_index = constraints.get(species_key)
        if target_index is None:
            unconstrained.append(fixture)
            continue
        if target_index < 0 or target_index >= team_size or slots[target_index] is not None:
            return None
        slots[target_index] = fixture
    constrained_species = {_normalize_species_id(fixture.species) for fixture in team}
    missing_constraints = set(constraints) - constrained_species
    if missing_constraints:
        return None
    free_indices = [index for index, value in enumerate(slots) if value is None]
    if len(free_indices) != len(unconstrained):
        return None
    exact_history = public_context is not None and any(
        row.team_transitions is not None and row.turn_index < public_context.decision_round_index
        for row in public_action_rounds_from_trajectory_metadata(public_context.trajectory).values()
    )
    if exact_history and team_size > DEFAULT_RANDBAT_TEAM_SIZE:
        return None  # The public six-slot assignment search is intentionally bounded.
    # Only reorder the already sampled fixtures. This is a deterministic
    # constraint fit, not a calibrated posterior over hidden original orders.
    candidates = permutations(unconstrained) if exact_history else (tuple(unconstrained),)
    for remaining in candidates:
        for index, fixture in zip(free_indices, remaining):
            slots[index] = fixture
        fitted = tuple(slot for slot in slots if slot is not None)
        if exact_history:
            party_indices = {_normalize_species_id(p.species): i for i, p in enumerate(fitted)}
            if len(party_indices) != team_size or opponent_slot not in {"p1", "p2"}:
                return None
            walk = _public_opponent_team_index_walk(
                public_context, opponent_slot=opponent_slot, team_size=team_size,
                party_index_by_species=party_indices,
            )
            if (walk is None or walk[2] is None or
                    any(party_indices.get(name) != index for name, index in walk[0].items())):
                continue
        return fitted
    return None


@dataclass(frozen=True)
class LawPosterior:
    """One revealed foe's row of the shared set-posterior law (set_posterior_law_fold rows.v1) for the world sampler.

    Under the law the sampler draws the foe's set from these float32 lane weights over the law's support, the support the
    belief tokens and the calculator read, with no evidence of its own: the opponent's recorded move-slot indices (private
    action coordinates) only arrange the drawn set's moves, and the exact public max-HP filter (which a player view never
    gives for the opponent) is not applied. ``notes`` (shared per root, not part of the identity) counts drawn sets that
    the slot constraints could not arrange (expected 0; such a set is arranged without them) and drawn sets without a
    source fixture."""

    variant_ids: tuple[str, ...]
    support: tuple[bool, ...]
    weights: tuple[float, ...]
    notes: dict | None = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        if not (len(self.variant_ids) == len(self.support) == len(self.weights)) or not any(self.support):
            raise ValueError("law posterior rows need aligned variant ids, a nonempty support and its weights")
        if any((w > 0) != bool(s) or not math.isfinite(w) for w, s in zip(self.weights, self.support)):
            raise ValueError("law weights are positive exactly on the support")

    @classmethod
    def from_row(cls, row: Mapping[str, Any], *, notes: dict | None = None) -> "LawPosterior":
        return cls(tuple(str(x) for x in row["variant_ids"]), tuple(bool(x) for x in row["support"]),
                   tuple(float(x) for x in row["weights"]), notes)

    def draw(self, rng: random.Random) -> int:
        """A source index drawn in proportion to the law's weights (one rng.random() call, source order)."""
        total = math.fsum(self.weights)
        target = rng.random() * total
        running = 0.0
        last = None
        for index, (weight, alive) in enumerate(zip(self.weights, self.support)):
            if not alive:
                continue
            last = index
            running += weight
            if target < running:
                return index
        return last


def law_unarrangeable(
    posterior: LawPosterior,
    pokemon: RevealedPokemonBelief,
    *,
    set_source: Gen3RandbatSource,
    move_slot_constraints: Mapping[int, str] | None,
) -> tuple[int, ...]:
    """The support variants the foe's move-slot constraints cannot arrange (gate Y3 counts them; expected none)."""
    if not move_slot_constraints:
        return ()
    universe = set_source.universe_for(pokemon.species)
    return tuple(index for index, (variant, alive) in enumerate(zip(universe.variants, posterior.support)) if alive
                 and _fixture_from_variant_payload(variant.to_summary(), fallback_species=pokemon.species,
                                                   set_source=set_source, move_slot_constraints=move_slot_constraints,
                                                   gender=pokemon.gender) is None)


def _law_revealed_fixture(
    pokemon: RevealedPokemonBelief,
    posterior: LawPosterior,
    *,
    set_source: Gen3RandbatSource,
    format_id: str,
    rng: random.Random,
    species_constraints: Mapping[int, str],
    sampled_gender: str | None,
    witnessed_fallback: bool,
) -> FixturePokemon | None:
    """The law route of _sample_revealed_opponent_fixture (P6): one draw from the law, then arrange."""
    from .set_posterior import SAMPLER_DISAGREEMENT

    universe = set_source.universe_for(pokemon.species) if set_source.supports(format_id) else None
    if universe is None or tuple(v.variant_id for v in universe.variants) != posterior.variant_ids:
        raise ValueError(SAMPLER_DISAGREEMENT)
    payload = universe.variants[posterior.draw(rng)].to_summary()
    fixture = _fixture_from_variant_payload(payload, fallback_species=pokemon.species, set_source=set_source,
                                            move_slot_constraints=species_constraints, gender=sampled_gender)
    if fixture is None and species_constraints:
        if posterior.notes is not None:
            posterior.notes["unarrangeable"] = posterior.notes.get("unarrangeable", 0) + 1
        fixture = _fixture_from_variant_payload(payload, fallback_species=pokemon.species, set_source=set_source,
                                                gender=sampled_gender)
    if fixture is not None:
        return fixture
    if posterior.notes is not None:
        posterior.notes["no_fixture"] = posterior.notes.get("no_fixture", 0) + 1
    return (
        _witnessed_opponent_fixture(pokemon, set_source=set_source, format_id=format_id, rng=rng,
                                    move_slot_constraints=species_constraints)
        if witnessed_fallback
        else None
    )


def _sample_revealed_opponent_fixture(
    pokemon: RevealedPokemonBelief,
    *,
    set_source: Gen3RandbatSource,
    format_id: str,
    rng: random.Random,
    move_slot_constraints: Mapping[str, Mapping[int, str]] | None = None,
    witnessed_fallback: bool = False,
    canonicalize_revealed_variants: bool = False,
    set_posterior: Any = None,
) -> FixturePokemon | None:
    sampled_gender = pokemon.gender or _sample_gender(pokemon.species, set_source=set_source, rng=rng)
    if isinstance(set_posterior, LawPosterior):
        return _law_revealed_fixture(
            pokemon,
            set_posterior,
            set_source=set_source,
            format_id=format_id,
            rng=rng,
            species_constraints=(move_slot_constraints or {}).get(_normalize_species_id(pokemon.species), {}),
            sampled_gender=sampled_gender,
            witnessed_fallback=witnessed_fallback,
        )
    if canonicalize_revealed_variants:
        # Candidate variants are serialized observation cache data and can be
        # stale or incomplete. V2 Root-PUCT revalidates them against the local
        # source and fails closed when public facts have no catalog-valid world.
        variants = _canonical_revealed_variant_payloads(
            pokemon,
            set_source=set_source,
            format_id=format_id,
        )
    else:
        variants = pokemon.candidate_variants
        if not variants:
            summary = set_source.summarize(
                format_id=format_id,
                species=pokemon.species,
                revealed_moves=pokemon.revealed_moves,
                revealed_ability=pokemon.revealed_ability,
                revealed_item=None if pokemon.item_mutated else pokemon.revealed_item,
                ruled_out_abilities=pokemon.ruled_out_abilities,
                ruled_out_items=pokemon.ruled_out_items,
            )
            variants = tuple(summary.candidate_variants) if summary is not None else ()
    species_constraints = (move_slot_constraints or {}).get(_normalize_species_id(pokemon.species), {})
    if not variants:
        return (
            _witnessed_opponent_fixture(
                pokemon,
                set_source=set_source,
                format_id=format_id,
                rng=rng,
                move_slot_constraints=species_constraints,
            )
            if witnessed_fallback
            else None
        )
    public_max_hp = _condition_max_hp(pokemon.condition)
    if public_max_hp is not None:
        hp_matched = tuple(
            variant
            for variant in variants
            if _variant_public_max_hp(
                variant,
                fallback_species=pokemon.species,
                set_source=set_source,
            )
            == public_max_hp
        )
        if not hp_matched:
            return (
                _witnessed_opponent_fixture(
                    pokemon,
                    set_source=set_source,
                    format_id=format_id,
                    rng=rng,
                    move_slot_constraints=species_constraints,
                )
                if witnessed_fallback
                else None
            )
        variants = hp_matched
    if species_constraints:
        slot_matched = tuple(
            variant
            for variant in variants
            if _fixture_from_variant_payload(
                variant,
                fallback_species=pokemon.species,
                set_source=set_source,
                move_slot_constraints=species_constraints,
                gender=sampled_gender,
            )
            is not None
        )
        if not slot_matched:
            return (
                _witnessed_opponent_fixture(
                    pokemon,
                    set_source=set_source,
                    format_id=format_id,
                    rng=rng,
                    move_slot_constraints=species_constraints,
                )
                if witnessed_fallback
                else None
            )
        variants = slot_matched
    if set_posterior is None:
        variant = variants[rng.randrange(len(variants))]
    else:
        variant = _set_posterior_variant(set_posterior, variants, pokemon, set_source=set_source, rng=rng)
    fixture = _fixture_from_variant_payload(
        variant,
        fallback_species=pokemon.species,
        set_source=set_source,
        move_slot_constraints=species_constraints,
        gender=sampled_gender,
    )
    if fixture is not None:
        return fixture
    return (
        _witnessed_opponent_fixture(
            pokemon,
            set_source=set_source,
            format_id=format_id,
            rng=rng,
            move_slot_constraints=species_constraints,
        )
        if witnessed_fallback
        else None
    )


def _species_set_posterior(posteriors: Mapping[str, Any], pokemon: RevealedPokemonBelief) -> Any:
    from .set_posterior import MISSING_SPECIES

    posterior = posteriors.get(_normalize_species_id(pokemon.species))
    if posterior is None:
        raise ValueError(MISSING_SPECIES)
    return posterior


def _set_posterior_variant(
    posterior: Any,
    variants: Sequence[Mapping[str, Any]],
    pokemon: RevealedPokemonBelief,
    *,
    set_source: Gen3RandbatSource,
    rng: random.Random,
) -> Mapping[str, Any]:
    """The survivor set_posterior.draw picks over the sampler's own survivors (source order).

    With equal weights on them this is exactly ``variants[rng.randrange(len(variants))]``, today's uniform draw; so it is
    when they hold no weight at all (set_posterior.restrict's off-model fallback, recorded by the world's diagnostics).
    """
    from .set_posterior import SAMPLER_DISAGREEMENT, draw, restrict

    universe = set_source.universe_for(pokemon.species)
    positions = {} if universe is None else {variant.variant_id: index for index, variant in enumerate(universe.variants)}
    indices = [positions.get(str(variant.get("variant_id"))) for variant in variants]
    if None in indices or indices != sorted(indices):
        raise ValueError(SAMPLER_DISAGREEMENT)
    return variants[indices.index(draw(restrict(posterior, indices), rng))]


def _canonical_revealed_variant_payloads(
    pokemon: RevealedPokemonBelief,
    *,
    set_source: Gen3RandbatSource,
    format_id: str,
) -> tuple[Mapping[str, Any], ...]:
    """Return only source-valid variants consistent with public opponent facts."""

    if not set_source.supports(format_id):
        return ()
    universe = set_source.universe_for(pokemon.species)
    if universe is None:
        return ()
    variants = universe.filter_variants(
        revealed_moves=pokemon.revealed_moves,
        revealed_ability=pokemon.revealed_ability,
        # Trick and Knock Off reveal the current item, not the RandBat
        # assignment at battle start. The mutation itself remains public.
        revealed_item=None if pokemon.item_mutated else pokemon.revealed_item,
        ruled_out_abilities=pokemon.ruled_out_abilities,
        ruled_out_items=pokemon.ruled_out_items,
    )
    return tuple(variant.to_summary() for variant in variants)


def _witnessed_opponent_fixture(
    pokemon: RevealedPokemonBelief,
    *,
    set_source: Gen3RandbatSource,
    format_id: str,
    rng: random.Random,
    move_slot_constraints: Mapping[int, str] | None = None,
) -> FixturePokemon | None:
    """Last-resort sampled world for a revealed opponent the catalog cannot explain.

    Publicly revealed moves/ability/item are FACTS witnessed in the battle: if
    catalog reconciliation fails (enumeration gaps, over-tight constraints,
    stale slot pins), refusing to sample turns the whole position into a
    permanent search dead-end even though we hold a proven partial set. Build
    the fixture from the witnessed moves and fill the remaining slots from the
    species' unfiltered movepool. Only the FILL is approximate — the witnessed
    facts are exact, and the construction stays a pure function of public
    belief (anti-leakage unchanged).
    """

    summary = set_source.summarize(
        format_id=format_id,
        species=pokemon.species,
        revealed_moves=(),
        revealed_ability=None,
        revealed_item=None,
        ruled_out_abilities=(),
    )
    pool_variants = tuple(summary.candidate_variants) if summary is not None else ()
    if not pool_variants:
        return None

    movepool: list[str] = []
    seen_pool: set[str] = set()
    level = 100
    abilities: list[str] = []
    items: list[str] = []
    for variant in pool_variants:
        raw_level = variant.get("level")
        if isinstance(raw_level, int):
            level = raw_level
        for move in _moves_from_payload(variant.get("moves")) or ():
            key = _normalize_id(move)
            if key not in seen_pool:
                seen_pool.add(key)
                movepool.append(move)
        ability = _optional_text(variant.get("ability"))
        if ability and ability not in abilities:
            abilities.append(ability)
        item = _optional_text(variant.get("item"))
        if item and item not in items:
            items.append(item)

    moves: list[str] = []
    used: set[str] = set()
    for revealed in pokemon.revealed_moves or ():
        revealed_id = _normalize_id(revealed)
        resolved = revealed
        if revealed_id.startswith("hiddenpower"):
            # A set carries at most one Hidden Power: dedup the whole family
            # here too, and resolve a generic reveal to a typed pool entry.
            if any(key.startswith("hiddenpower") for key in used):
                continue
            if revealed_id == "hiddenpower":
                typed = [move for move in movepool if _normalize_id(move).startswith("hiddenpower")]
                if typed:
                    resolved = typed[rng.randrange(len(typed))]
        key = _normalize_id(resolved)
        if key in used or len(moves) >= 4:
            continue
        used.add(key)
        moves.append(resolved)
    # A set carries at most one Hidden Power: once any typed variant is in,
    # exclude the rest of the hiddenpower family from the fill (two variants
    # would give the spread pipeline conflicting IV targets).
    has_hidden_power = any(key.startswith("hiddenpower") for key in used)
    fill = [
        move
        for move in movepool
        if _normalize_id(move) not in used
        and not (has_hidden_power and _normalize_id(move).startswith("hiddenpower"))
    ]
    while len(moves) < 4 and fill:
        chosen = fill.pop(rng.randrange(len(fill)))
        moves.append(chosen)
        if _normalize_id(chosen).startswith("hiddenpower"):
            fill = [move for move in fill if not _normalize_id(move).startswith("hiddenpower")]
    if not moves:
        return None

    payload: dict[str, Any] = {
        "species": pokemon.species,
        "level": level,
        "moves": moves,
        "item": pokemon.revealed_item or (items[rng.randrange(len(items))] if items else None),
        "ability": pokemon.revealed_ability
        or (abilities[rng.randrange(len(abilities))] if abilities else None),
    }
    gender = pokemon.gender or _sample_gender(pokemon.species, set_source=set_source, rng=rng)
    fixture = _fixture_from_variant_payload(
        payload,
        fallback_species=pokemon.species,
        set_source=set_source,
        move_slot_constraints=move_slot_constraints,
        gender=gender,
    )
    if fixture is not None:
        return fixture
    # Constraints may still be unsatisfiable (e.g. a pinned move the witness
    # set cannot hold); an unconstrained witnessed world beats no world.
    return _fixture_from_variant_payload(
        payload,
        fallback_species=pokemon.species,
        set_source=set_source,
        move_slot_constraints=None,
        gender=gender,
    )


def _condition_max_hp(condition: str | None) -> int | None:
    if not condition:
        return None
    match = re.match(r"^\s*\d+\s*/\s*(\d+)\s*(?:\s|$)", condition)
    if match is None:
        return None
    try:
        max_hp = int(match.group(1))
    except ValueError:
        return None
    # Opponent public conditions are percentages in Showdown's request/public state
    # (e.g. "70/100"). Only request-known absolute HP denominators can safely filter variants.
    if max_hp <= 100:
        return None
    return max_hp


def _variant_public_max_hp(
    payload: Mapping[str, Any],
    *,
    fallback_species: str,
    set_source: Gen3RandbatSource,
) -> int | None:
    fixture = _fixture_from_variant_payload(
        payload,
        fallback_species=fallback_species,
        set_source=set_source,
    )
    if fixture is None:
        return None
    base_stats = _base_stats_for_species(set_source, fixture.species)
    if base_stats is None:
        return None
    ivs = fixture.ivs or {}
    evs = fixture.evs or {}
    return _hp_stat(
        base_hp=base_stats["hp"],
        iv=int(ivs.get("hp", 31)),
        ev=int(evs.get("hp", 0)),
        level=fixture.level,
    )


def _sample_constrained_hidden_backline(
    set_source: Gen3RandbatSource,
    *,
    format_id: str,
    used_species: set[str],
    team_index_constraints: Mapping[str, int],
    move_slot_constraints: Mapping[str, Mapping[int, str]],
    count_limit: int,
    rng: random.Random,
    weights: Mapping[str, Sequence[float]] | None = None,
) -> tuple[FixturePokemon, ...] | None:
    """The hidden species the public team-index constraints name, each with a variant consistent with its revealed moves:
    uniform over those variants, or (``weights``: the generator prior, as _sample_weighted_hidden_backline) in proportion to
    their generator weights, never one of zero weight (None when every consistent variant has zero weight)."""
    required_species = [
        species
        for species, _index in sorted(team_index_constraints.items(), key=lambda item: (item[1], item[0]))
        if species not in used_species
    ]
    if len(required_species) > count_limit:
        return None
    fixtures: list[FixturePokemon] = []
    for species in required_species:
        universe = set_source.universe_for(species)
        if universe is None or not universe.variants:
            return None
        species_move_slot_constraints = move_slot_constraints.get(_normalize_species_id(species), {})
        revealed_moves = tuple(
            move
            for _slot, move in sorted(species_move_slot_constraints.items())
            if str(move).strip()
        )
        if revealed_moves:
            summary = set_source.summarize(
                format_id=format_id,
                species=universe.species,
                revealed_moves=revealed_moves,
            )
            variants = tuple(summary.candidate_variants) if summary is not None else ()
        else:
            variants = tuple(variant.to_summary() for variant in universe.variants)
        if not variants:
            return None
        if weights is None:
            variant = variants[rng.randrange(len(variants))]
        else:
            key = next((k for k, u in set_source.universes.items() if u is universe), None)
            row = None if key is None else _generator_row(set_source, weights, key)
            if row is None:
                return None
            position: dict[str, int] = {}
            for j, source_variant in enumerate(universe.variants):
                position.setdefault(source_variant.variant_id, j)
            mass, counted = [], set()   # each source variant's weight once, on its first candidate
            for candidate in variants:
                vid = candidate.get("variant_id")
                mass.append(row[position[vid]] if vid in position and vid not in counted else 0.0)
                counted.add(vid)
            index = _weighted_index(mass, rng)
            if index is None:
                return None
            variant = variants[index]
        fixture = _fixture_from_variant_payload(
            variant,
            fallback_species=universe.species,
            set_source=set_source,
            move_slot_constraints=species_move_slot_constraints,
            gender=_sample_gender(universe.species, set_source=set_source, rng=rng),
        )
        if fixture is None:
            return None
        used_species.add(_normalize_species_id(fixture.species))
        fixtures.append(fixture)
    return tuple(fixtures)


def _sample_hidden_backline(
    set_source: Gen3RandbatSource,
    *,
    used_species: set[str],
    count: int,
    rng: random.Random,
    required_species: str | None = None,
    weights: Mapping[str, Sequence[float]] | None = None,
    rules: "GeneratorTeamRules | None" = None,
) -> tuple[FixturePokemon, ...] | None:
    if rules is not None:
        if weights is None:
            raise ValueError("the generator's team rules draw the backline under its generator weights")
        return _sample_capped_hidden_backline(set_source, used_species=used_species, count=count, rng=rng,
                                              required_species=required_species, weights=weights, rules=rules)
    if weights is not None:
        return _sample_weighted_hidden_backline(set_source, used_species=used_species, count=count, rng=rng,
                                                required_species=required_species, weights=weights)
    candidates = [
        universe
        for universe in set_source.universes.values()
        if universe.variants and _normalize_species_id(universe.species) not in used_species
    ]
    # The original species draw is uniform without replacement. Conditional on a
    # species being present, its position is uniform and the other positions are
    # a uniform draw from the remaining pool. Its set and gender are still drawn.
    target = None
    position = None
    if required_species is not None and _normalize_species_id(required_species) not in used_species:
        target = set_source.universe_for(required_species)
        if count == 0 or target is None or target not in candidates:
            return None
        candidates.remove(target)
        position = rng.randrange(count)
    team: list[FixturePokemon] = []
    for i in range(count):
        if i == position:
            universe = target
        elif candidates:
            universe = candidates.pop(rng.randrange(len(candidates)))
        else:
            return None
        variant = universe.variants[rng.randrange(len(universe.variants))]
        used_species.add(_normalize_species_id(universe.species))
        fixture = _fixture_from_variant(variant, set_source=set_source, rng=rng)
        if fixture is None:
            return None
        team.append(fixture)
    return tuple(team)


def _generator_row(set_source: Gen3RandbatSource, weights: Mapping[str, Sequence[float]], key: str) -> tuple[float, ...] | None:
    """One source species' generator weights (source order), or None when it has none or none is positive."""
    row = weights.get(key)
    if row is None:
        return None
    row = tuple(float(w) for w in row)
    if len(row) != len(set_source.universes[key].variants) or any(not math.isfinite(w) or w < 0 for w in row):
        raise ValueError(f"generator weights for {key} must be finite, nonnegative and one per source variant")
    return row if any(w > 0 for w in row) else None


def _weighted_index(row: Sequence[float], rng: random.Random) -> int | None:
    """An index drawn in proportion to `row` (one rng.random() call; zero weights never drawn), or None if none is positive."""
    if not any(w > 0 for w in row):
        return None
    goal = rng.random() * math.fsum(row)
    running, index = 0.0, None
    for j, weight in enumerate(row):
        if weight > 0:
            index = j
            running += weight
            if goal < running:
                break
    return index


def _sample_weighted_hidden_backline(
    set_source: Gen3RandbatSource,
    *,
    used_species: set[str],
    count: int,
    rng: random.Random,
    required_species: str | None,
    weights: Mapping[str, Sequence[float]],
) -> tuple[FixturePokemon, ...] | None:
    """_sample_hidden_backline under the generator prior: the species draw is uniform without replacement over the source
    species whose generator weights are positive somewhere (never-generated species are not drawn), and each member's
    variant is drawn in proportion to its weights (one rng.random() call, source order), so a variant of zero weight (never
    generated, or a duplicate of an earlier entry) is never drawn. A required species follows the same rule."""
    def positive(key: str) -> tuple[float, ...] | None:
        return _generator_row(set_source, weights, key)
    candidates = [
        (key, universe, row)
        for key, universe in set_source.universes.items()
        if universe.variants and _normalize_species_id(universe.species) not in used_species
        for row in (positive(key),) if row is not None
    ]
    target = None
    position = None
    if required_species is not None and _normalize_species_id(required_species) not in used_species:
        universe = set_source.universe_for(required_species)
        target = next((entry for entry in candidates if entry[1] is universe), None)
        if count == 0 or target is None:
            return None
        candidates.remove(target)
        position = rng.randrange(count)
    team: list[FixturePokemon] = []
    for i in range(count):
        if i == position:
            _key, universe, row = target
        elif candidates:
            _key, universe, row = candidates.pop(rng.randrange(len(candidates)))
        else:
            return None
        variant = universe.variants[_weighted_index(row, rng)]
        used_species.add(_normalize_species_id(universe.species))
        fixture = _fixture_from_variant(variant, set_source=set_source, rng=rng)
        if fixture is None:
            return None
        team.append(fixture)
    return tuple(team)


def _weighted_variant(universe: Any, row: Sequence[float], rng: random.Random) -> Any:
    """A variant in proportion to its weights (a row with a positive weight): one rng.random() call, source order (zero
    weights never drawn)."""
    return universe.variants[_weighted_index(row, rng)]


TEAM_MODEL_PATH = Path(__file__).with_name("data") / "gen3_team_model.json"


@dataclass(frozen=True, eq=False)
class GeneratorTeamRules:
    """The pinned gen3 randomTeam's species draw and team rules: data/gen3_team_model.json, exported from the pinned
    Showdown by scripts/export_gen3_team_model.cjs (the joint generator's model; sha256-checked).

    The generator draws a base species token without replacement (``tokens`` per base: Deoxys has two for its four
    forms), then one of the base's forms uniformly, and skips the draw when the team already holds the base (Species
    Clause), when it would make a third member of a type, a fourth weak to a type, a second doubly weak to a type, or a
    second level-100 member, or when it forms one of the generator's incompatible pairs. Skipped tokens are discarded and
    the rules only tighten as the team grows, so each member is a base in proportion to its tokens among the bases the
    rules admit given the team so far (admitted). (The cross-team Wobbuffet rule is not modeled: the first team's last
    member does not set the battle flag, so it depends on both teams' generation order.)"""

    bases: tuple[Mapping[str, Any], ...]
    form_base: Mapping[str, int]
    sha256: str
    # Per base: bit masks over the model's types (types, weak, double_weak) and over the bases (incompatible, both
    # directions), its level-100 flag and its tokens.
    masks: tuple[tuple[int, int, int, int, bool, int], ...] = field(repr=False, compare=False, default=())
    cache: dict = field(repr=False, compare=False, default_factory=dict)

    def present(self, species: Sequence[str]) -> int:
        """The bit mask of the bases of ``species`` (normalized species ids, every one a modeled form)."""
        mask = 0
        for key in species:
            base = self.form_base.get(key)
            if base is None:
                raise ValueError(f"{key} is not a species of the pinned gen3 team model")
            mask |= 1 << base
        return mask

    def admitted(self, present: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The bases the rules admit next for a team holding the bases in ``present`` (model order), with their
        cumulative tokens. Cached per team: every world of a root starts from the same revealed team."""
        hit = self.cache.get(present)
        if hit is not None:
            return hit
        counts: list[Counter[int]] = [Counter(), Counter(), Counter()]
        level100, blocked, rest = 0, present, present
        while rest:
            low = rest & -rest
            rest ^= low
            types, weak, double_weak, incompatible, is100, _tokens = self.masks[low.bit_length() - 1]
            for counter, bits in zip(counts, (types, weak, double_weak)):
                while bits:
                    bit = bits & -bits
                    counter[bit] += 1
                    bits ^= bit
            level100 += is100
            blocked |= incompatible
        saturated = [sum(bit for bit, n in counter.items() if n >= limit) for counter, limit in zip(counts, (2, 3, 1))]
        bases: list[int] = []
        cumulative: list[int] = []
        total = 0
        for index, (types, weak, double_weak, _incompatible, is100, tokens) in enumerate(self.masks):
            if (blocked >> index & 1 or types & saturated[0] or weak & saturated[1] or double_weak & saturated[2]
                    or (is100 and level100)):
                continue
            total += tokens
            bases.append(index)
            cumulative.append(total)
        if len(self.cache) >= 1 << 12:    # about 3 KB per team; the revealed teams of recent roots are what repeat
            self.cache.clear()
        result = self.cache[present] = (tuple(bases), tuple(cumulative))
        return result


@lru_cache(maxsize=None)
def generator_team_rules(path: str | None = None) -> GeneratorTeamRules:
    """The pinned team model (TEAM_MODEL_PATH unless ``path``), its sha256 checked, once per process."""
    payload = json.loads(Path(path or TEAM_MODEL_PATH).read_text())
    digest = payload.pop("sha256")
    if digest != hashlib.sha256(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest():
        raise ValueError("gen3 team model sha256 mismatch")
    if payload.get("schema") != "gen3-joint-team-model-v1" or payload.get("slots") != 6:
        raise ValueError("unsupported gen3 team model")
    bases = tuple(payload["bases"])
    form_base: dict[str, int] = {}
    for index, base in enumerate(bases):
        if type(base.get("tokens")) is not int or base["tokens"] < 1 or not base.get("forms"):
            raise ValueError(f"invalid team model base {base.get('name')!r}")
        for form in base["forms"]:
            if form in form_base:
                raise ValueError(f"form {form} belongs to two bases")
            form_base[form] = index
    names = {base["name"]: index for index, base in enumerate(bases)}
    if any(other not in names for base in bases for other in base["incompatible"]):
        raise ValueError("incompatible pair names an unknown base")
    type_bit = {name: 1 << i for i, name in enumerate(payload["types"])}
    incompatible = [0] * len(bases)
    for index, base in enumerate(bases):
        for other in base["incompatible"]:
            incompatible[index] |= 1 << names[other]
            incompatible[names[other]] |= 1 << index

    def bits(values: Sequence[str]) -> int:
        return sum(type_bit[t] for t in set(values))
    masks = tuple((bits(base["types"]), bits(base["weak"]), bits(base["double_weak"]), incompatible[index],
                   bool(base["level100"]), base["tokens"]) for index, base in enumerate(bases))
    return GeneratorTeamRules(bases, form_base, digest, masks)


_DRAWABLE_FORMS: dict[tuple[int, int, str], tuple[Any, Any, tuple]] = {}


def _drawable_forms(set_source: Gen3RandbatSource, weights: Mapping[str, Sequence[float]], rules: GeneratorTeamRules):
    """Per team-model base, its forms with positive generator weight as (key, universe, weights), once per source and
    weights object (both held by the cache, so their identities stay valid)."""
    key = (id(set_source), id(weights), rules.sha256)
    cached = _DRAWABLE_FORMS.get(key)
    if cached is not None and cached[0] is set_source and cached[1] is weights:
        return cached[2]
    forms = []
    for base in rules.bases:
        drawable = []
        for form in base["forms"]:
            universe = set_source.universes.get(form)
            row = None if universe is None or not universe.variants else _generator_row(set_source, weights, form)
            if row is not None:
                drawable.append((form, universe, row))
        forms.append(tuple(drawable))
    forms = tuple(forms)
    if len(_DRAWABLE_FORMS) > 64:
        _DRAWABLE_FORMS.clear()
    _DRAWABLE_FORMS[key] = (set_source, weights, forms)
    return forms


def _sample_capped_hidden_backline(
    set_source: Gen3RandbatSource,
    *,
    used_species: set[str],
    count: int,
    rng: random.Random,
    required_species: str | None,
    weights: Mapping[str, Sequence[float]],
    rules: GeneratorTeamRules,
) -> tuple[FixturePokemon, ...] | None:
    """_sample_weighted_hidden_backline with the species drawn as the generator draws them (GeneratorTeamRules), one member
    at a time given the team so far (the revealed and publicly constrained members, ``used_species``, then the members
    already drawn): a base in proportion to its tokens among the bases the rules admit (one rng.random() call, model
    order), one of its forms uniformly (rng.randrange when it has more than one), and the variant in proportion to its
    generator weights (one rng.random() call). Only forms with positive generator weight are drawn; a base with none is
    never drawn. A required species is placed first, at a uniform position (rng.randrange(count)), when the rules admit
    it given the revealed team (else None: no world of this root holds it), and the others are drawn given it. None when
    the rules admit no base for a slot."""
    present = rules.present(sorted(used_species))
    forms = _drawable_forms(set_source, weights, rules)
    target = None
    position = None
    if required_species is not None and _normalize_species_id(required_species) not in used_species:
        key = _normalize_species_id(required_species)
        index = rules.form_base.get(key)
        entry = None if index is None else next((f for f in forms[index] if f[0] == key), None)
        if count == 0 or entry is None or index not in rules.admitted(present)[0]:
            return None
        present |= 1 << index
        target = entry
        position = rng.randrange(count)
    team: list[FixturePokemon] = []
    for i in range(count):
        if i == position:
            _key, universe, row = target
        else:
            bases, cumulative = rules.admitted(present)
            if not all(forms[index] for index in bases):   # a base without a drawable form is never drawn
                running, kept = 0, []
                for index in bases:
                    if forms[index]:
                        running += rules.masks[index][5]
                        kept.append((index, running))
                bases, cumulative = tuple(index for index, _ in kept), tuple(total for _, total in kept)
            if not bases:
                return None
            chosen = bases[bisect_right(cumulative, rng.random() * cumulative[-1])]
            present |= 1 << chosen
            options = forms[chosen]
            _key, universe, row = options[rng.randrange(len(options))] if len(options) > 1 else options[0]
        variant = _weighted_variant(universe, row, rng)
        used_species.add(_normalize_species_id(universe.species))
        fixture = _fixture_from_variant(variant, set_source=set_source, rng=rng)
        if fixture is None:
            return None
        team.append(fixture)
    return tuple(team)


def _hidden_power_type(normalized_moves: Sequence[str]) -> str | None:
    for move in normalized_moves:
        if move.startswith("hiddenpower") and len(move) > len("hiddenpower"):
            return move[len("hiddenpower") :]
    return None


def _base_stats_for_species(
    set_source: Gen3RandbatSource,
    species: str,
) -> dict[str, int] | None:
    raw = set_source.species_metadata.get(_normalize_species_id(species))
    if not isinstance(raw, Mapping):
        return None
    base_stats = raw.get("baseStats")
    if not isinstance(base_stats, Mapping):
        return None
    stats: dict[str, int] = {}
    for stat in _STAT_ORDER:
        value = base_stats.get(stat)
        if not isinstance(value, int):
            return None
        stats[stat] = value
    return stats


def _sample_gender(
    species: str,
    *,
    set_source: Gen3RandbatSource,
    rng: random.Random,
) -> str:
    metadata = set_source.species_metadata.get(_normalize_species_id(species), {})
    if not isinstance(metadata, Mapping):
        return "N"
    fixed = str(metadata.get("gender") or "").upper()
    if fixed in {"M", "F", "N"}:
        return fixed
    # Gen 3 random battles pass only a species-fixed gender into the set.
    # Showdown's Pokemon constructor uniformly samples M/F when that field is
    # absent; species gender ratios are not consulted on this path.
    return "M" if rng.randrange(2) == 0 else "F"


def _stats_from_payload(payload: Any) -> dict[str, int] | None:
    if not isinstance(payload, Mapping):
        return None
    stats: dict[str, int] = {}
    for stat in _STAT_ORDER:
        value = payload.get(stat)
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            stats[stat] = value
    return stats or None


def _adjust_hp_evs(
    *,
    evs: dict[str, int],
    ivs: Mapping[str, int],
    base_hp: int,
    level: int,
    moves: Sequence[str],
    item: str | None,
) -> None:
    while evs["hp"] > 1:
        hp = _hp_stat(base_hp=base_hp, iv=ivs["hp"], ev=evs["hp"], level=level)
        if "substitute" in moves and any(move in moves for move in ("flail", "reversal")):
            if hp % 4 > 0:
                break
        elif "substitute" in moves and _normalize_id(item or "") in _PINCH_BERRIES:
            if hp % 4 == 0:
                break
        elif "bellydrum" in moves:
            if hp % 2 > 0:
                break
        else:
            break
        evs["hp"] -= 4


def _adjust_post_attack_hp_evs(
    *,
    evs: dict[str, int],
    ivs: Mapping[str, int],
    base_hp: int,
    level: int,
    moves: Sequence[str],
    item: str | None,
) -> None:
    hp = _hp_stat(base_hp=base_hp, iv=ivs["hp"], ev=evs["hp"], level=level)
    if "substitute" in moves and any(move in moves for move in ("endeavor", "flail", "reversal")):
        if hp % 4 == 0:
            evs["hp"] -= 4
    elif "substitute" in moves and _normalize_id(item or "") in _PINCH_BERRIES:
        while evs["hp"] > 1 and hp % 4 > 0:
            evs["hp"] -= 4
            hp = _hp_stat(base_hp=base_hp, iv=ivs["hp"], ev=evs["hp"], level=level)


def _should_minimize_confusion_damage(
    normalized_moves: Sequence[str],
    move_metadata: Mapping[str, Mapping[str, Any]],
) -> bool:
    if "transform" in normalized_moves:
        return False
    for move in normalized_moves:
        metadata = move_metadata.get(_normalize_id(move), {})
        # Showdown's random-team counter treats Seismic Toss/Night Shade/etc. as fixed-damage
        # moves, not physical attacks, when deciding whether to minimize confusion damage.
        if metadata.get("damage") or metadata.get("damageCallback"):
            continue
        if _gen3_move_category(move, move_metadata) == "Physical":
            return False
    return True


def _gen3_move_category(
    move: str,
    move_metadata: Mapping[str, Mapping[str, Any]],
) -> str:
    metadata = move_metadata.get(_normalize_id(move), {})
    if str(metadata.get("category") or "") == "Status":
        return "Status"
    normalized_move = _normalize_id(move)
    if normalized_move.startswith("hiddenpower") and len(normalized_move) > len("hiddenpower"):
        raw_type = normalized_move[len("hiddenpower") :]
        move_type = raw_type[:1].upper() + raw_type[1:]
    else:
        move_type = str(metadata.get("type") or "")
    if move_type in {"Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel"}:
        return "Physical"
    if move_type in {"Fire", "Water", "Grass", "Electric", "Psychic", "Ice", "Dragon", "Dark"}:
        return "Special"
    return str(metadata.get("category") or "Status")


def _computed_stats(
    base_stats: Mapping[str, int],
    *,
    evs: Mapping[str, int],
    ivs: Mapping[str, int],
    level: int,
) -> dict[str, int]:
    stats = {
        "hp": _hp_stat(base_hp=base_stats["hp"], iv=ivs["hp"], ev=evs["hp"], level=level),
    }
    for stat in ("atk", "def", "spa", "spd", "spe"):
        stats[stat] = _battle_stat(
            base=base_stats[stat],
            iv=ivs[stat],
            ev=evs[stat],
            level=level,
        )
    return stats


def _hp_stat(*, base_hp: int, iv: int, ev: int, level: int) -> int:
    # Shedinja's HP is always one in battle, regardless of its displayed base HP,
    # level, IVs, or EVs. This helper is also used to validate request stats and
    # filter public opponent HP, so the exception must apply at both call sites.
    if base_hp == 1:
        return 1
    return ((2 * base_hp + iv + ev // 4 + 100) * level) // 100 + 10


def _battle_stat(*, base: int, iv: int, ev: int, level: int) -> int:
    return ((2 * base + iv + ev // 4) * level) // 100 + 5


def _fixture_from_determinized(pokemon: Any, *, set_source: Gen3RandbatSource) -> FixturePokemon | None:
    moves = tuple(str(move) for move in getattr(pokemon, "moves", ()) if str(move))
    species = _optional_text(getattr(pokemon, "species", None))
    if species is None or not moves:
        return None
    level = int(getattr(pokemon, "level", None) or 100)
    item = _optional_text(getattr(pokemon, "item", None))
    spread = _gen3_randbat_fixture_spread(
        {},
        species=species,
        moves=moves,
        item=item,
        level=level,
        set_source=set_source,
    )
    if spread is None:
        return None
    return FixturePokemon(
        species=species,
        moves=moves,
        ability=_optional_text(getattr(pokemon, "ability", None)),
        item=item,
        level=level,
        gender=_optional_text(getattr(pokemon, "gender", None)),
        evs=spread["evs"],
        ivs=spread["ivs"],
    )


def _fixture_from_variant_payload(
    payload: Mapping[str, Any],
    *,
    fallback_species: str,
    set_source: Gen3RandbatSource,
    move_slot_constraints: Mapping[int, str] | None = None,
    gender: str | None = None,
) -> FixturePokemon | None:
    moves = _moves_from_payload(payload.get("moves"))
    if not moves:
        return None
    # Randbat summary payloads intentionally omit species, so fallback_species preserves public
    # cosmetic formes such as Unown-Z while stats/source lookup canonicalizes to base Unown.
    species = _optional_text(payload.get("species")) or fallback_species
    level = payload.get("level")
    resolved_level = int(level) if isinstance(level, int) else 100
    item = _optional_text(payload.get("item"))
    spread = _gen3_randbat_fixture_spread(
        {},
        species=species,
        moves=moves,
        item=item,
        level=resolved_level,
        set_source=set_source,
    )
    if spread is None:
        return None
    fixture = FixturePokemon(
        species=species,
        moves=moves,
        ability=_optional_text(payload.get("ability")),
        item=item,
        level=resolved_level,
        gender=gender,
        evs=spread["evs"],
        ivs=spread["ivs"],
    )
    if move_slot_constraints:
        fixture = _fixture_with_move_slot_constraints(fixture, move_slot_constraints)
    return fixture


def _fixture_with_move_slot_constraints(
    fixture: FixturePokemon,
    move_slot_constraints: Mapping[int, str],
) -> FixturePokemon | None:
    moves = list(fixture.moves)
    if not moves:
        return None
    assigned: list[str | None] = [None] * len(moves)
    used: set[str] = set()
    for slot, move in sorted(move_slot_constraints.items()):
        if slot < 0 or slot >= len(assigned):
            return None
        actual_move = _fixture_move_for_public_constraint(moves, move)
        if actual_move is None:
            return None
        normalized = _normalize_id(actual_move)
        if normalized in used:
            return None
        assigned[slot] = actual_move
        used.add(normalized)
    remaining = [move for move in moves if _normalize_id(move) not in used]
    for index, value in enumerate(assigned):
        if value is None:
            assigned[index] = remaining.pop(0)
    return replace(fixture, moves=tuple(move for move in assigned if move is not None))


def _fixture_move_for_public_constraint(moves: Sequence[str], public_move: str) -> str | None:
    public_id = _normalize_id(public_move)
    # Some request/public labels include the Gen 3 Hidden Power base power, e.g. Hidden Power Ice 70.
    if public_id.endswith("70"):
        public_id = public_id[:-2]
    for move in moves:
        move_id = _normalize_id(move)
        if move_id == public_id:
            return move
        if public_id == "hiddenpower" and move_id.startswith("hiddenpower"):
            return move
    return None


def _fixture_from_variant(
    variant: Gen3RandbatVariant,
    *,
    set_source: Gen3RandbatSource,
    rng: random.Random,
) -> FixturePokemon | None:
    spread = _gen3_randbat_fixture_spread(
        {},
        species=variant.species,
        moves=variant.moves,
        item=variant.item,
        level=variant.level,
        set_source=set_source,
    )
    if spread is None:
        return None
    return FixturePokemon(
        species=variant.species,
        moves=variant.moves,
        ability=variant.ability,
        item=variant.item,
        level=variant.level,
        gender=_sample_gender(variant.species, set_source=set_source, rng=rng),
        evs=spread["evs"],
        ivs=spread["ivs"],
    )


def _revealed_pokemon_from_payload(payload: Any) -> RevealedPokemonBelief | None:
    if not isinstance(payload, Mapping):
        return None
    showdown_slot = _optional_text(payload.get("showdown_slot"))
    species = _optional_text(payload.get("species"))
    if showdown_slot is None or species is None:
        return None
    return RevealedPokemonBelief(
        showdown_slot=showdown_slot,
        species=species,
        condition=_optional_text(payload.get("condition")),
        status=_optional_text(payload.get("status")),
        active=bool(payload.get("active")),
        gender=_optional_text(payload.get("gender")),
        revealed_moves=_moves_from_payload(payload.get("revealed_moves")),
        revealed_ability=_optional_text(payload.get("revealed_ability")),
        revealed_item=_optional_text(payload.get("revealed_item")),
        ruled_out_abilities=_moves_from_payload(payload.get("ruled_out_abilities")),
        ruled_out_items=_moves_from_payload(payload.get("ruled_out_items")),
        item_mutated=bool(payload.get("item_mutated")),
        item_removed=bool(payload.get("item_removed")),
        current_public_item=_optional_text(payload.get("current_public_item")),
        candidate_set_count=_optional_int(payload.get("candidate_set_count")),
        uncertainty=_optional_float(payload.get("uncertainty"), default=1.0),
        possible_abilities=_moves_from_payload(payload.get("possible_abilities")),
        possible_items=_moves_from_payload(payload.get("possible_items")),
        possible_moves=_moves_from_payload(payload.get("possible_moves")),
        candidate_variants=tuple(
            dict(variant)
            for variant in _as_sequence(payload.get("candidate_variants"))
            if isinstance(variant, Mapping)
        ),
        source_metadata=dict(payload["source_metadata"])
        if isinstance(payload.get("source_metadata"), Mapping)
        else None,
        evidence=tuple(
            BeliefEvidence(
                kind=str(item.get("kind") or ""),
                detail=str(item.get("detail") or ""),
                source_line=_optional_text(item.get("source_line")),
            )
            for item in _as_sequence(payload.get("evidence"))
            if isinstance(item, Mapping)
        ),
        transformed=bool(payload.get("transformed")),
        transform_species=_optional_text(payload.get("transform_species")),
    )


def _as_sequence(value: Any) -> tuple[Any, ...]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(value)
    return ()


def _moves_from_payload(value: Any) -> tuple[str, ...]:
    return tuple(str(item).strip() for item in _as_sequence(value) if str(item).strip())


def _optional_slot(value: Any) -> str | None:
    text = _optional_text(value)
    return text if text in {"p1", "p2"} else None


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _optional_float(value: Any, *, default: float) -> float:
    return float(value) if isinstance(value, (int, float)) else default


def _level_from_details(details: str | None) -> int | None:
    if not details:
        return None
    for part in details.split(","):
        token = part.strip()
        if token.startswith("L") and token[1:].isdigit():
            return int(token[1:])
    return None


def _gender_from_details(details: str | None) -> str | None:
    if not details:
        return None
    for part in details.split(","):
        token = part.strip().upper()
        if token in {"M", "F", "N"}:
            return token
    return None


def _normalize_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _normalize_species_id(value: str) -> str:
    return canonical_gen3_randbat_species_id(value)
