"""Focused contract tests for the small MCTS-vs-MCTS game runner."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pokezero.mcts_eval.head_to_head import (
    HeadToHeadGame,
    HeadToHeadError,
    MctsPolicySpec,
    PolicyTelemetry,
    PublicOnlyMctsPolicy,
    complete_pair,
    load_pair,
    play_mirrored_pair,
    public_only_context,
    summarize_complete_pairs,
    write_game_immutable,
)
from pokezero.mcts_eval.scoring import bootstrap_mean
from pokezero.policy import PolicyContext
from pokezero.engine_search import BRANCH_PRIOR_FALLBACK_REASON_VALUES, EngineMctsConfig


REPO_ROOT = Path(__file__).resolve().parents[1]


def _runner_module():
    spec = importlib.util.spec_from_file_location(
        "mcts_mcts_h2h_test", REPO_ROOT / "scripts" / "mcts_mcts_h2h.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class _Stats:
    decisions: int = 0
    searched_decisions: int = 0
    fallback_decisions: int = 0
    model_evals: int = 0
    total_iterations: int = 0
    worlds_constructed: int = 0
    worlds_searched: int = 0
    opponent_prior_arm_decisions: int = 0
    decision_wall_seconds: float = 0.0


class _Policy:
    def __init__(self, policy_id: str) -> None:
        self.policy_id = policy_id
        self.stats = _Stats()
        self.received_context = None

    def select_action(self, observation, *, rng):  # pragma: no cover - protocol spare path
        return SimpleNamespace(action_index=0)

    def select_action_with_context(self, context, *, rng):
        self.received_context = context
        return SimpleNamespace(action_index=0)


class _IsolatedPolicy(_Policy):
    """Test double for a policy whose decisions came from another source tree."""

    is_source_isolated = True


class OpponentOrderTelemetryTest(unittest.TestCase):
    def test_capture_completes_sparse_counter_reason_ledger(self) -> None:
        policy = _Policy("candidate")
        policy.stats.prior_fallbacks = 2
        policy.stats.root_prior_fallbacks = 0
        policy.stats.branch_prior_fallbacks = 2
        # EngineMctsStats stores a Counter, whose zero-valued reasons are absent
        # from the live mapping.  Transport must materialize those known zeros
        # before applying its exact durable-ledger schema.
        policy.stats.branch_prior_fallback_reasons = Counter({"unmapped_action": 2})

        telemetry = PolicyTelemetry.capture(policy)

        self.assertEqual(
            telemetry.branch_prior_fallback_reasons,
            {
                reason: 2 if reason == "unmapped_action" else 0
                for reason in BRANCH_PRIOR_FALLBACK_REASON_VALUES
            },
        )

    def test_capture_keeps_unknown_counter_reason_fail_closed(self) -> None:
        policy = _Policy("candidate")
        policy.stats.prior_fallbacks = 1
        policy.stats.root_prior_fallbacks = 0
        policy.stats.branch_prior_fallbacks = 1
        policy.stats.branch_prior_fallback_reasons = Counter({"unknown_native_reason": 1})

        with self.assertRaisesRegex(ValueError, "complete native reason vocabulary"):
            PolicyTelemetry.capture(policy)

    def test_branch_reason_deltas_are_preserved_and_must_be_conserved(self) -> None:
        reasons = {reason: 0 for reason in BRANCH_PRIOR_FALLBACK_REASON_VALUES}
        before = PolicyTelemetry(branch_prior_fallback_reasons=reasons)
        reasons["unmapped_action"] = 2
        after = PolicyTelemetry(
            prior_fallbacks=2,
            branch_prior_fallbacks=2,
            branch_prior_fallback_reasons=reasons,
        )
        self.assertEqual(
            after.delta(before).branch_prior_fallback_reasons,
            {**{reason: 0 for reason in BRANCH_PRIOR_FALLBACK_REASON_VALUES}, "unmapped_action": 2},
        )
        with self.assertRaisesRegex(ValueError, "must sum"):
            PolicyTelemetry(
                prior_fallbacks=1,
                branch_prior_fallbacks=1,
                branch_prior_fallback_reasons=reasons,
            )

    def test_order_status_deltas_are_preserved_and_must_be_monotonic(self) -> None:
        before = PolicyTelemetry(opponent_request_order_statuses={"resolved": 2})
        after = PolicyTelemetry(
            opponent_request_order_statuses={
                "resolved": 3,
                "lost_active_permutation": 1,
            }
        )
        self.assertEqual(
            after.delta(before).opponent_request_order_statuses,
            {"resolved": 1, "lost_active_permutation": 1},
        )
        with self.assertRaisesRegex(HeadToHeadError, "status telemetry regressed"):
            before.delta(after)

    def test_root_omission_status_deltas_are_preserved_and_must_be_monotonic(self) -> None:
        before = PolicyTelemetry(
            opponent_request_order_statuses={"lost_active_permutation": 2},
            opponent_request_order_root_omission_statuses={
                "lost_active_permutation": 1
            },
        )
        after = PolicyTelemetry(
            opponent_request_order_statuses={"lost_active_permutation": 3},
            opponent_request_order_root_omission_statuses={
                "lost_active_permutation": 2
            },
        )
        self.assertEqual(
            after.delta(before).opponent_request_order_root_omission_statuses,
            {"lost_active_permutation": 1},
        )

    def test_rollout_leaf_partition_survives_capture_and_delta(self) -> None:
        policy = _Policy("candidate")
        policy.stats.rollout_leaf_modes = Counter({"rollout": 4})
        policy.stats.rollout_leaf_worlds = 4
        policy.stats.rollout_leaves_priced = 160
        policy.stats.rollouts_run = 128
        policy.stats.rollout_plies = 4096
        policy.stats.rollout_terminal_hits = 120
        policy.stats.rollout_cap_hits = 8
        policy.stats.rollout_dead_ends = 0
        policy.stats.rollout_encode_skipped = 12

        telemetry = PolicyTelemetry.capture(policy)

        self.assertEqual(telemetry.rollout_leaf_modes, {"rollout": 4})
        self.assertEqual(telemetry.rollout_terminal_hits, 120)
        self.assertEqual(telemetry.rollout_cap_hits, 8)
        self.assertEqual(telemetry.delta(PolicyTelemetry()).rollouts_run, 128)

    def test_rollout_leaf_work_without_mode_witness_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "without a rollout leaf mode witness"):
            PolicyTelemetry(rollouts_run=1)

    def test_capture_refuses_lossy_rollout_counter_types(self) -> None:
        policy = _Policy("candidate")
        policy.stats.rollout_leaf_modes = Counter({"rollout": 1})
        policy.stats.rollout_leaf_worlds = 1
        policy.stats.rollout_leaves_priced = 1
        policy.stats.rollout_plies = 1
        policy.stats.rollout_terminal_hits = 1
        policy.stats.rollout_cap_hits = 0
        policy.stats.rollout_dead_ends = 0
        policy.stats.rollout_encode_skipped = 0

        for malformed in (1.5, True):
            policy.stats.rollouts_run = malformed
            with self.assertRaisesRegex(ValueError, "non-negative integers"):
                PolicyTelemetry.capture(policy)

    def test_capture_preserves_monotonic_engine_phase_timers(self) -> None:
        policy = _Policy("candidate")
        policy.stats.decision_wall_seconds = 8.0
        policy.stats.search_wall_seconds = 7.5
        policy.stats.model_wall_seconds = 2.0
        policy.stats.tree_wall_seconds = 4.0
        policy.stats.encode_wall_seconds = 1.0
        policy.stats.fold_clone_wall_seconds = 0.5
        policy.stats.render_wall_seconds = 0.4
        policy.stats.fold_advance_wall_seconds = 0.3
        policy.stats.tensor_wall_seconds = 0.2
        policy.stats.action_map_wall_seconds = 0.1
        policy.stats.row_input_wall_seconds = 0.05
        policy.stats.products_wall_seconds = 0.04
        policy.stats.row_write_wall_seconds = 0.03

        telemetry = PolicyTelemetry.capture(policy)

        self.assertEqual(telemetry.search_wall_seconds, 7.5)
        self.assertEqual(telemetry.model_wall_seconds, 2.0)
        self.assertEqual(telemetry.tree_wall_seconds, 4.0)
        self.assertEqual(telemetry.delta(PolicyTelemetry()).fold_clone_wall_seconds, 0.5)
        with self.assertRaisesRegex(ValueError, "wall-time telemetry"):
            PolicyTelemetry(model_wall_seconds=float("nan"))


class IsolatedRunnerCliTest(unittest.TestCase):
    def test_default_response_deadline_covers_observed_search_tail_budget(self) -> None:
        module = _runner_module()
        args = module.build_parser().parse_args(
            [
                "--checkpoint", "/checkpoint.pt",
                "--showdown-root", "/showdown",
                "--manifest", "/manifest.json",
                "--out-dir", "/out",
            ]
        )

        self.assertEqual(args.isolated_worker_timeout_seconds, 180.0)


@dataclass(frozen=True)
class _PilotConfig:
    search_sims: int = 256
    search_batch: int = 16


@dataclass(frozen=True)
class _OpponentPriorConfig:
    model_priors: bool = True
    use_opponent_priors: bool = True
    allow_lost_active_permutation_opponent_root_fallback: bool = False
    allow_lost_active_permutation_opponent_prior_omission: bool = False
    override_telemetry: bool = True
    search_sims: int = 256
    search_batch: int = 16


def _world_parallelism_config(**overrides):
    """Use the real engine dataclass so new knobs cannot escape this test."""

    values = {
        "worlds": 4,
        "search_time_ms": 100,
        "threads": 1,
        "strict_fallbacks": True,
        "leaf_eval": "model",
        "model_device": "cpu",
        "checkpoint_path": "/checkpoint.pt",
        "model_path": "/model.ts",
        "tables_path": "/tables.json",
        "search_sims": 256,
        "search_batch": 16,
        "search_depth": 2,
        "model_priors": False,
        "use_opponent_priors": False,
        "early_stop": False,
        "model_decision_time_ms": 1_000,
        "model_native_batch_guard_ms": 64,
        "model_world_workers": 2,
        "depth_min": None,
        "worlds_min": None,
    }
    values.update(overrides)
    return EngineMctsConfig(**values)


def _spec(config_id: str, **overrides) -> MctsPolicySpec:
    values = {
        "config_id": config_id,
        "policy_id": config_id,
        "source_commit": "a" * 40,
        "source_tree_sha256": "f" * 64,
        "engine_fingerprint": "b" * 16,
        "checkpoint_sha256": "c" * 64,
        "showdown_source_sha256": "d" * 64,
        "config": {"leaf_eval": "model", "search_sims": 32, "search_batch": 1},
    }
    values.update(overrides)
    return MctsPolicySpec(**values)


def _context() -> PolicyContext:
    p1_observation = SimpleNamespace(legal_action_mask=(True, False), private="p1")
    p2_observation = SimpleNamespace(legal_action_mask=(False, True), private="p2")
    trajectory = SimpleNamespace(
        battle_id="battle",
        format_id="gen3randombattle",
        seed=17,
        terminal=None,
        metadata={
            "private": "must not reach search",
            "public_resolved_action_rounds": [{"turn_index": 0, "actions": {}}],
        },
        steps=(
            SimpleNamespace(player_id="p1", turn_index=0, action_index=0, observation=p1_observation),
            SimpleNamespace(player_id="p2", turn_index=0, action_index=1, observation=p2_observation),
        ),
    )
    return PolicyContext(
        player_id="p1",
        decision_round_index=1,
        battle_id="battle",
        format_id="gen3randombattle",
        seed=17,
        observation=p1_observation,
        requested_players=("p1", "p2"),
        trajectory=trajectory,
        requested_legal_action_masks={"p1": (True, False), "p2": (False, True)},
        requested_observations={"p1": p1_observation, "p2": p2_observation},
        public_materialization_state=object(),
    )


class PublicContextTest(unittest.TestCase):
    def test_opponent_request_and_historic_observation_are_removed(self) -> None:
        sanitized = public_only_context(_context())

        self.assertEqual(set(sanitized.requested_observations), {"p1"})
        self.assertEqual(set(sanitized.requested_legal_action_masks), {"p1"})
        self.assertEqual(sanitized.trajectory.steps[0].observation.private, "p1")
        self.assertIsNone(sanitized.trajectory.steps[1].observation)
        self.assertNotIn("private", sanitized.trajectory.metadata)
        self.assertIn("public_resolved_action_rounds", sanitized.trajectory.metadata)

    def test_wrapper_forwards_only_the_sanitized_context(self) -> None:
        underlying = _Policy("candidate")
        PublicOnlyMctsPolicy(underlying).select_action_with_context(_context(), rng=None)

        self.assertIsNotNone(underlying.received_context)
        self.assertEqual(set(underlying.received_context.requested_observations), {"p1"})
        self.assertIsNone(underlying.received_context.trajectory.steps[1].observation)

    def test_wrapper_retains_preselection_rng_state_outside_public_context(self) -> None:
        rng = random.Random(17)
        expected = rng.getstate()
        wrapped = PublicOnlyMctsPolicy(_Policy("candidate"), capture_decision_rng_state=True)

        wrapped.select_action_with_context(_context(), rng=rng)

        self.assertEqual(wrapped.latest_decision_rng_state, expected)
        default_wrapped = PublicOnlyMctsPolicy(_Policy("default"))
        default_wrapped.select_action_with_context(_context(), rng=random.Random(17))
        self.assertIsNone(default_wrapped.latest_decision_rng_state)


class _Driver:
    def __init__(self, candidate_seat: str, candidate: PublicOnlyMctsPolicy, incumbent: PublicOnlyMctsPolicy, *, fallback: bool = False) -> None:
        self.candidate_seat = candidate_seat
        self.candidate = candidate
        self.incumbent = incumbent
        self.fallback = fallback

    def run(self, *, seed: int, battle_id: str):
        for policy in (self.candidate, self.incumbent):
            policy.stats.decisions += 2
            policy.stats.searched_decisions += 2
            policy.stats.model_evals += 8
            policy.stats.total_iterations += 16
            policy.stats.worlds_constructed += 4
            policy.stats.worlds_searched += 4
            policy.stats.decision_wall_seconds += 0.02
        if self.fallback:
            self.incumbent.stats.fallback_decisions += 1
        other = "p2" if self.candidate_seat == "p1" else "p1"
        winner = self.candidate_seat if self.candidate_seat == "p1" else other
        trajectory = SimpleNamespace(
            steps=(
                SimpleNamespace(
                    player_id=self.candidate_seat,
                    action_index=3,
                    metadata={"policy_elapsed_seconds": 0.01},
                ),
                SimpleNamespace(player_id=other, action_index=4, metadata={"policy_elapsed_seconds": 0.02}),
            )
        )
        return SimpleNamespace(
            terminal=SimpleNamespace(winner=winner, capped=False, turn_count=9),
            trajectory=trajectory,
        )


def _pair(*, fallback: bool = False):
    candidate = _spec("candidate")
    incumbent = _spec("incumbent", policy_id="incumbent")
    return play_mirrored_pair(
        seed=101,
        candidate=candidate,
        incumbent=incumbent,
        candidate_factory=lambda: _Policy("candidate"),
        incumbent_factory=lambda: _Policy("incumbent"),
        driver_factory=lambda _seed, seat, c, i: _Driver(seat, c, i, fallback=fallback),
    )


class MirroredPairTest(unittest.TestCase):
    def test_summary_honors_declared_bootstrap_confidence(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", policy_id="incumbent")
        with patch(
            "pokezero.mcts_eval.head_to_head.bootstrap_mean", wraps=bootstrap_mean
        ) as observed:
            summarize_complete_pairs(
                _pair(),
                seeds=[101],
                candidate=candidate,
                incumbent=incumbent,
                bootstrap_resamples=20,
                bootstrap_seed=7,
                bootstrap_confidence_level=0.80,
            )
        self.assertEqual(observed.call_args.kwargs["confidence_level"], 0.80)

    def test_both_candidate_seats_are_required_and_score_as_one_pair(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", policy_id="incumbent")
        games = _pair()

        self.assertEqual([game.candidate_seat for game in games], ["p1", "p2"])
        self.assertEqual([game.result.outcome for game in games], ["win", "loss"])
        summary = summarize_complete_pairs(
            games,
            seeds=[101],
            candidate=candidate,
            incumbent=incumbent,
            bootstrap_resamples=20,
            bootstrap_seed=7,
        )
        self.assertEqual(summary["pair_scores"], [0.5])
        self.assertEqual(summary["candidate_score"]["point"], 0.5)
        self.assertEqual(summary["candidate_model_evals"], 16)
        self.assertEqual(summary["candidate_worlds_constructed"], 8)
        self.assertEqual(summary["candidate_worlds_searched"], 8)
        self.assertEqual(summary["incumbent_worlds_constructed"], 8)
        self.assertEqual(summary["incumbent_worlds_searched"], 8)
        self.assertEqual(summary["candidate_opponent_prior_arm_decisions"], 0)
        self.assertEqual(summary["incumbent_opponent_prior_arm_decisions"], 0)
        self.assertEqual(summary["candidate_decision_walls_s"], [0.01, 0.01])
        self.assertEqual(summary["incumbent_decision_walls_s"], [0.02, 0.02])
        self.assertEqual(
            summary["candidate_decision_wall_summary"],
            {
                "count": 2,
                "total_s": 0.02,
                "min_s": 0.01,
                "p50_s": 0.01,
                "p95_s": 0.01,
                "max_s": 0.01,
            },
        )
        self.assertEqual(
            summary["incumbent_decision_wall_summary"],
            {
                "count": 2,
                "total_s": 0.04,
                "min_s": 0.02,
                "p50_s": 0.02,
                "p95_s": 0.02,
                "max_s": 0.02,
            },
        )

    def test_summary_preserves_applied_opponent_prior_counts_for_both_arms(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", policy_id="incumbent")
        games = [
            replace(
                game,
                candidate_telemetry=replace(
                    game.candidate_telemetry, opponent_prior_arm_decisions=5
                ),
                incumbent_telemetry=replace(
                    game.incumbent_telemetry, opponent_prior_arm_decisions=2
                ),
            )
            for game in _pair()
        ]

        summary = summarize_complete_pairs(
            games,
            seeds=[101],
            candidate=candidate,
            incumbent=incumbent,
            bootstrap_resamples=20,
            bootstrap_seed=7,
        )

        self.assertEqual(summary["candidate_opponent_prior_arm_decisions"], 10)
        self.assertEqual(summary["incumbent_opponent_prior_arm_decisions"], 4)

    def test_summary_preserves_root_omission_evidence_for_both_arms(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", policy_id="incumbent")
        games = [
            replace(
                game,
                candidate_telemetry=replace(
                    game.candidate_telemetry,
                    opponent_request_order_statuses={"lost_active_permutation": 1},
                    opponent_request_order_root_omission_statuses={
                        "lost_active_permutation": 1
                    },
                ),
            )
            for game in _pair()
        ]
        summary = summarize_complete_pairs(
            games,
            seeds=[101],
            candidate=candidate,
            incumbent=incumbent,
            bootstrap_resamples=20,
            bootstrap_seed=7,
        )
        self.assertEqual(
            summary["candidate_opponent_request_order_root_omission_statuses"],
            {"lost_active_permutation": 2},
        )
        self.assertEqual(
            summary["incumbent_opponent_request_order_root_omission_statuses"],
            {},
        )

    def test_any_mcts_fallback_invalidates_the_game(self) -> None:
        with self.assertRaisesRegex(HeadToHeadError, "fallback"):
            _pair(fallback=True)

    def test_two_source_identities_are_refused_in_process(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", source_commit="z" * 40)
        with self.assertRaisesRegex(HeadToHeadError, "isolated-build"):
            play_mirrored_pair(
                seed=101,
                candidate=candidate,
                incumbent=incumbent,
                candidate_factory=lambda: _Policy("candidate"),
                incumbent_factory=lambda: _Policy("incumbent"),
                driver_factory=lambda _seed, seat, c, i: _Driver(seat, c, i),
            )

    def test_two_showdown_source_identities_are_refused_in_process(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", showdown_source_sha256="e" * 64)
        with self.assertRaisesRegex(HeadToHeadError, "Showdown source"):
            play_mirrored_pair(
                seed=101,
                candidate=candidate,
                incumbent=incumbent,
                candidate_factory=lambda: _Policy("candidate"),
                incumbent_factory=lambda: _Policy("incumbent"),
                driver_factory=lambda _seed, seat, c, i: _Driver(seat, c, i),
            )

    def test_source_different_builds_require_and_accept_a_marked_isolated_session(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec(
            "incumbent",
            policy_id="incumbent",
            source_commit="z" * 40,
            source_tree_sha256="e" * 64,
            engine_fingerprint="f" * 16,
        )

        def session_factory(_seed, seat):
            candidate_policy = PublicOnlyMctsPolicy(_IsolatedPolicy("candidate"))
            incumbent_policy = PublicOnlyMctsPolicy(_IsolatedPolicy("incumbent"))
            return _Driver(seat, candidate_policy, incumbent_policy), candidate_policy, incumbent_policy

        games = play_mirrored_pair(
            seed=101,
            candidate=candidate,
            incumbent=incumbent,
            candidate_factory=lambda: self.fail("session factory must be used"),
            incumbent_factory=lambda: self.fail("session factory must be used"),
            driver_factory=lambda *_args: self.fail("session factory must be used"),
            session_factory=session_factory,
            execution_mode="isolated_build",
        )

        self.assertEqual([game.candidate_seat for game in games], ["p1", "p2"])

    def test_isolated_build_refuses_a_session_when_only_one_policy_is_isolated(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", source_commit="z" * 40)

        def session_factory(_seed, seat):
            candidate_policy = PublicOnlyMctsPolicy(_IsolatedPolicy("candidate"))
            incumbent_policy = PublicOnlyMctsPolicy(_Policy("incumbent"))
            return _Driver(seat, candidate_policy, incumbent_policy), candidate_policy, incumbent_policy

        with self.assertRaisesRegex(HeadToHeadError, "must source-isolate both"):
            play_mirrored_pair(
                seed=101,
                candidate=candidate,
                incumbent=incumbent,
                candidate_factory=lambda: self.fail("session factory must be used"),
                incumbent_factory=lambda: self.fail("session factory must be used"),
                driver_factory=lambda *_args: self.fail("session factory must be used"),
                session_factory=session_factory,
                execution_mode="isolated_build",
            )

    def test_isolated_build_still_requires_one_checkpoint_and_simulator(self) -> None:
        candidate = _spec("candidate")
        source_different = {"source_commit": "z" * 40}
        for override, expected in (
            ({**source_different, "checkpoint_sha256": "x" * 64}, "frozen checkpoint"),
            ({**source_different, "showdown_source_sha256": "x" * 64}, "frozen simulator"),
        ):
            incumbent = _spec("incumbent", **override)
            with self.assertRaisesRegex(HeadToHeadError, expected):
                play_mirrored_pair(
                    seed=101,
                    candidate=candidate,
                    incumbent=incumbent,
                    candidate_factory=lambda: self.fail("not reached"),
                    incumbent_factory=lambda: self.fail("not reached"),
                    driver_factory=lambda *_args: self.fail("not reached"),
                    session_factory=lambda *_args: self.fail("not reached"),
                    execution_mode="isolated_build",
                )


class DurableGameTest(unittest.TestCase):
    def test_partial_pair_is_durable_but_never_scoreable(self) -> None:
        candidate = _spec("candidate")
        incumbent = _spec("incumbent", policy_id="incumbent")
        games = _pair()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_game_immutable(root, games[0])
            self.assertTrue(path.is_file())
            loaded = load_pair(root, seed=101, candidate=candidate, incumbent=incumbent)
            self.assertEqual(set(loaded), {"p1"})
            with self.assertRaisesRegex(HeadToHeadError, "incomplete mirrored pair"):
                complete_pair(
                    list(loaded.values()), seed=101, candidate=candidate, incumbent=incumbent
                )
            write_game_immutable(root, games[1])
            self.assertEqual(
                [game.candidate_seat for game in complete_pair(
                    list(load_pair(root, seed=101, candidate=candidate, incumbent=incumbent).values()),
                    seed=101,
                    candidate=candidate,
                    incumbent=incumbent,
                )],
                ["p1", "p2"],
            )

    def test_existing_game_is_never_replaced(self) -> None:
        game = _pair()[0]
        with tempfile.TemporaryDirectory() as directory:
            write_game_immutable(directory, game)
            changed = replace(
                game,
                result=replace(game.result, outcome="loss"),
                terminal_winner="p2",
            )
            with self.assertRaisesRegex(HeadToHeadError, "refusing to replace"):
                write_game_immutable(directory, changed)

    def test_resumed_record_revalidates_terminal_outcome_and_fallbacks(self) -> None:
        # A record is only eligible for reuse if its candidate-scored result can
        # be recomputed from its terminal facts and it proves no fallback work.
        game = _pair()[1]
        bad_outcome = game.to_payload()
        bad_outcome["result"]["outcome"] = "win"
        with self.assertRaisesRegex(HeadToHeadError, "outcome"):
            HeadToHeadGame.from_payload(bad_outcome)

        bad_fallback = game.to_payload()
        bad_fallback["candidate_telemetry"]["fallback_decisions"] = 1
        with self.assertRaisesRegex(HeadToHeadError, "fallback"):
            HeadToHeadGame.from_payload(bad_fallback)


class OpponentPriorApplicabilityContractTest(unittest.TestCase):
    def _inputs(self):
        module = _runner_module()
        manifest = {
            "opponent_prior_applicability": dict(
                module.OPPONENT_PRIOR_APPLICABILITY_CONTRACT
            )
        }
        candidate = {
            "source_commit": "a" * 40,
            "source_tree_sha256": "b" * 64,
            "engine_fingerprint": "c" * 64,
            "config_id": "opponent-priors-on",
        }
        incumbent = {**candidate, "config_id": "opponent-priors-off"}
        return module, manifest, candidate, incumbent

    def test_contract_requires_the_source_isolated_one_setting_contrast(self) -> None:
        module, manifest, candidate, incumbent = self._inputs()
        contract = module._opponent_prior_applicability_contract(
            manifest,
            candidate_raw=candidate,
            incumbent_raw=incumbent,
            candidate_config=_OpponentPriorConfig(),
            incumbent_config=replace(_OpponentPriorConfig(), use_opponent_priors=False),
            execution_mode="isolated_build",
        )
        self.assertEqual(contract, module.OPPONENT_PRIOR_APPLICABILITY_CONTRACT)

        with self.assertRaisesRegex(HeadToHeadError, "source-isolated"):
            module._opponent_prior_applicability_contract(
                manifest,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_OpponentPriorConfig(),
                incumbent_config=replace(_OpponentPriorConfig(), use_opponent_priors=False),
                execution_mode="in_process",
            )

        with self.assertRaisesRegex(HeadToHeadError, "only use_opponent_priors"):
            module._opponent_prior_applicability_contract(
                manifest,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_OpponentPriorConfig(),
                incumbent_config=replace(
                    _OpponentPriorConfig(), use_opponent_priors=False, search_sims=128
                ),
                execution_mode="isolated_build",
            )

    def test_contract_refuses_identity_or_prior_configuration_drift(self) -> None:
        module, manifest, candidate, incumbent = self._inputs()
        incumbent["source_tree_sha256"] = "d" * 64
        with self.assertRaisesRegex(HeadToHeadError, "same verified source identity"):
            module._opponent_prior_applicability_contract(
                manifest,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_OpponentPriorConfig(),
                incumbent_config=replace(_OpponentPriorConfig(), use_opponent_priors=False),
                execution_mode="isolated_build",
            )

        incumbent["source_tree_sha256"] = candidate["source_tree_sha256"]
        with self.assertRaisesRegex(HeadToHeadError, "model priors on"):
            module._opponent_prior_applicability_contract(
                manifest,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=replace(_OpponentPriorConfig(), model_priors=False),
                incumbent_config=replace(
                    _OpponentPriorConfig(),
                    model_priors=False,
                    use_opponent_priors=False,
                ),
                execution_mode="isolated_build",
            )

        with self.assertRaisesRegex(HeadToHeadError, "override_telemetry=true"):
            module._opponent_prior_applicability_contract(
                manifest,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=replace(_OpponentPriorConfig(), override_telemetry=False),
                incumbent_config=replace(
                    _OpponentPriorConfig(),
                    use_opponent_priors=False,
                    override_telemetry=False,
                ),
                execution_mode="isolated_build",
            )

        incumbent["config_id"] = candidate["config_id"]
        with self.assertRaisesRegex(HeadToHeadError, "distinct candidate and incumbent config_id"):
            module._opponent_prior_applicability_contract(
                manifest,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_OpponentPriorConfig(),
                incumbent_config=replace(_OpponentPriorConfig(), use_opponent_priors=False),
                execution_mode="isolated_build",
            )

    def test_readout_makes_zero_or_unexpected_incumbent_use_terminal_nonpass(self) -> None:
        module, manifest, candidate, incumbent = self._inputs()
        contract = module._opponent_prior_applicability_contract(
            manifest,
            candidate_raw=candidate,
            incumbent_raw=incumbent,
            candidate_config=_OpponentPriorConfig(),
            incumbent_config=replace(_OpponentPriorConfig(), use_opponent_priors=False),
            execution_mode="isolated_build",
        )

        passed = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 7,
                "incumbent_opponent_prior_arm_decisions": 0,
                "candidate_root_prior_fallbacks": 0,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {"resolved": 7},
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {},
                "incumbent_opponent_request_order_root_fallback_statuses": {},
            },
        )
        self.assertEqual(passed["status"], "PASS")
        self.assertEqual(passed["marker"], "OPPONENT_PRIOR_APPLICABILITY_PASS")

        zero = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 0,
                "incumbent_opponent_prior_arm_decisions": 0,
                "candidate_root_prior_fallbacks": 0,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {},
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {},
                "incumbent_opponent_request_order_root_fallback_statuses": {},
            },
        )
        self.assertEqual(zero["status"], "NONPASS")
        self.assertFalse(zero["checks"]["candidate_applied_model_priced_opponent_arm"])

        drift = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 7,
                "incumbent_opponent_prior_arm_decisions": 1,
                "candidate_root_prior_fallbacks": 0,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {"resolved": 7},
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {},
                "incumbent_opponent_request_order_root_fallback_statuses": {},
            },
        )
        self.assertEqual(drift["status"], "NONPASS")
        self.assertFalse(drift["checks"]["incumbent_remained_flag_off"])

        root_fallback = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 7,
                "incumbent_opponent_prior_arm_decisions": 0,
                "candidate_root_prior_fallbacks": 1,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {"lost_active_permutation": 1},
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {"lost_active_permutation": 1},
                "incumbent_opponent_request_order_root_fallback_statuses": {},
            },
        )
        self.assertEqual(root_fallback["status"], "NONPASS")
        self.assertFalse(root_fallback["checks"]["live_root_priors_remained_clean"])
        self.assertEqual(
            root_fallback["candidate_opponent_request_order_root_fallback_statuses"],
            {"lost_active_permutation": 1},
        )

        with self.assertRaisesRegex(HeadToHeadError, "unclassified candidate root fallbacks"):
            module._opponent_prior_applicability_readout(
                contract=contract,
                summary={
                    "candidate_opponent_prior_arm_decisions": 7,
                    "incumbent_opponent_prior_arm_decisions": 0,
                    "candidate_root_prior_fallbacks": 1,
                    "incumbent_root_prior_fallbacks": 0,
                    "candidate_opponent_request_order_statuses": {"resolved": 7},
                    "incumbent_opponent_request_order_statuses": {},
                    "candidate_opponent_request_order_root_fallback_statuses": {},
                    "incumbent_opponent_request_order_root_fallback_statuses": {},
                },
            )

    def test_selective_contract_only_accepts_lost_active_permutation_root_omissions(self) -> None:
        module, manifest, candidate, incumbent = self._inputs()
        manifest["opponent_prior_applicability"] = dict(
            module.OPPONENT_PRIOR_SELECTIVE_APPLICABILITY_CONTRACT
        )
        contract = module._opponent_prior_applicability_contract(
            manifest,
            candidate_raw=candidate,
            incumbent_raw=incumbent,
            candidate_config=replace(
                _OpponentPriorConfig(),
                allow_lost_active_permutation_opponent_root_fallback=True,
                allow_lost_active_permutation_opponent_prior_omission=True,
            ),
            incumbent_config=replace(_OpponentPriorConfig(), use_opponent_priors=False),
            execution_mode="isolated_build",
        )
        passed = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 7,
                "incumbent_opponent_prior_arm_decisions": 0,
                "candidate_root_prior_fallbacks": 0,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {
                    "lost_active_permutation": 2,
                    "resolved": 5,
                },
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {},
                "incumbent_opponent_request_order_root_fallback_statuses": {},
                "candidate_opponent_request_order_root_omission_statuses": {
                    "lost_active_permutation": 2,
                },
                "incumbent_opponent_request_order_root_omission_statuses": {},
            },
        )
        self.assertEqual(passed["status"], "PASS")
        self.assertEqual(
            passed["marker"], "OPPONENT_PRIOR_SELECTIVE_APPLICABILITY_PASS"
        )
        self.assertTrue(
            passed["checks"]["candidate_root_fallbacks_only_allowed_status"]
        )

        missing_omission_witness = {
            "candidate_opponent_prior_arm_decisions": 7,
            "incumbent_opponent_prior_arm_decisions": 0,
            "candidate_root_prior_fallbacks": 0,
            "incumbent_root_prior_fallbacks": 0,
            "candidate_opponent_request_order_statuses": {
                "lost_active_permutation": 1,
            },
            "incumbent_opponent_request_order_statuses": {},
            "candidate_opponent_request_order_root_fallback_statuses": {},
            "incumbent_opponent_request_order_root_fallback_statuses": {},
            "incumbent_opponent_request_order_root_omission_statuses": {},
        }
        with self.assertRaisesRegex(HeadToHeadError, "root_omission_statuses"):
            module._opponent_prior_applicability_readout(
                contract=contract,
                summary=missing_omission_witness,
            )

        rejected = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 7,
                "incumbent_opponent_prior_arm_decisions": 0,
                "candidate_root_prior_fallbacks": 0,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {
                    "public_order_walk_error": 1,
                },
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {},
                "candidate_opponent_request_order_root_omission_statuses": {
                    "public_order_walk_error": 1,
                },
                "incumbent_opponent_request_order_root_fallback_statuses": {},
                "incumbent_opponent_request_order_root_omission_statuses": {},
            },
        )
        self.assertEqual(rejected["status"], "NONPASS")
        self.assertFalse(
            rejected["checks"]["candidate_root_fallbacks_only_allowed_status"]
        )

        root_fallback = module._opponent_prior_applicability_readout(
            contract=contract,
            summary={
                "candidate_opponent_prior_arm_decisions": 7,
                "incumbent_opponent_prior_arm_decisions": 0,
                "candidate_root_prior_fallbacks": 1,
                "incumbent_root_prior_fallbacks": 0,
                "candidate_opponent_request_order_statuses": {
                    "lost_active_permutation": 1,
                    "resolved": 6,
                },
                "incumbent_opponent_request_order_statuses": {},
                "candidate_opponent_request_order_root_fallback_statuses": {
                    "lost_active_permutation": 1,
                },
                "candidate_opponent_request_order_root_omission_statuses": {},
                "incumbent_opponent_request_order_root_fallback_statuses": {},
                "incumbent_opponent_request_order_root_omission_statuses": {},
            },
        )
        self.assertEqual(root_fallback["status"], "PASS")
        self.assertTrue(
            root_fallback["checks"]["candidate_root_fallbacks_only_allowed_status"]
        )


class OpponentPriorStrengthPilotReadoutTest(unittest.TestCase):
    def _contract(self):
        module = _runner_module()
        seeds = tuple(range(2026092401, 2026092409))
        bootstrap = {"resamples": 10_000, "seed": 20260924, "confidence_level": 0.80}
        manifest = {
            "trial_protocol": {
                "readout_contract": {
                    "schema_version": module.OPPONENT_PRIOR_STRENGTH_PILOT_READOUT_SCHEMA_VERSION,
                    "bootstrap": dict(bootstrap),
                    "candidate_allowed_opponent_request_order_statuses": ["resolved"],
                    "candidate_observed_source_order_statuses_at_least": 1,
                    "candidate_opponent_prior_arm_decisions_at_least": 1,
                    "candidate_score_reference": 0.5,
                    "delta_definition": "mean_paired_candidate_score_minus_0.5",
                    "incumbent_allowed_opponent_request_order_statuses": ["resolved"],
                    "incumbent_opponent_prior_arm_decisions_at_most": 0,
                    "interval_lower_strictly_above": 0.0,
                    "minimum_effect_delta": 0.05,
                    "terminal_decisions": list(module.OPPONENT_PRIOR_STRENGTH_PILOT_DECISIONS),
                }
            }
        }
        return module, module._opponent_prior_strength_pilot_contract(
            manifest,
            seeds=seeds,
            bootstrap=bootstrap,
            applicability_contract=module.OPPONENT_PRIOR_APPLICABILITY_CONTRACT,
        )

    @staticmethod
    def _applicability(*, status="PASS", candidate_statuses=None, candidate_arms=8):
        return {
            "status": status,
            "candidate_opponent_prior_arm_decisions": candidate_arms,
            "incumbent_opponent_prior_arm_decisions": 0,
            "candidate_opponent_request_order_statuses": (
                {"resolved": 24} if candidate_statuses is None else candidate_statuses
            ),
            "incumbent_opponent_request_order_statuses": {},
        }

    def test_contract_binds_the_registered_roster_and_matching_bootstrap(self) -> None:
        module, contract = self._contract()
        self.assertEqual(contract["registered_seeds"], list(range(2026092401, 2026092409)))
        self.assertEqual(contract["bootstrap"], {
            "resamples": 10_000,
            "seed": 20260924,
            "confidence_level": 0.80,
        })

        with self.assertRaisesRegex(HeadToHeadError, "matching applicability"):
            module._opponent_prior_strength_pilot_contract(
                {"trial_protocol": {"readout_contract": contract}},
                seeds=tuple(contract["registered_seeds"]),
                bootstrap=contract["bootstrap"],
                applicability_contract=None,
            )

        declared_contract = {
            key: value for key, value in contract.items() if key != "registered_seeds"
        }
        drifted = {
            "trial_protocol": {
                "readout_contract": {
                    **declared_contract,
                    "bootstrap": {**contract["bootstrap"], "seed": 1},
                }
            }
        }
        with self.assertRaisesRegex(HeadToHeadError, "exactly match manifest.bootstrap"):
            module._opponent_prior_strength_pilot_contract(
                drifted,
                seeds=tuple(contract["registered_seeds"]),
                bootstrap=contract["bootstrap"],
                applicability_contract=module.OPPONENT_PRIOR_APPLICABILITY_CONTRACT,
            )

    def test_thin_positive_signal_writes_no_extension_not_a_false_promotion(self) -> None:
        module, contract = self._contract()
        readout = module._opponent_prior_strength_pilot_readout(
            contract=contract,
            summary={"pair_scores": [0.5] * 7 + [1.0]},
            applicability_readout=self._applicability(),
        )

        self.assertEqual(readout["candidate_score_delta_from_neutral"], {
            "point": 0.0625,
            "low": 0.0,
            "high": 0.125,
        })
        self.assertEqual(readout["status"], "NONPASS")
        self.assertEqual(readout["decision"], "NO_EXTENSION")
        self.assertFalse(readout["promotion_checks"]["interval_lower_strictly_above_reference"])
        self.assertEqual(
            readout["marker"], "OPPONENT_PRIOR_STRENGTH_PILOT_NO_EXTENSION"
        )

    def test_decisive_clean_signal_is_only_eligible_for_separate_confirmation(self) -> None:
        module, contract = self._contract()
        readout = module._opponent_prior_strength_pilot_readout(
            contract=contract,
            summary={"pair_scores": [1.0] * 8},
            applicability_readout=self._applicability(),
        )

        self.assertEqual(readout["status"], "PASS")
        self.assertEqual(
            readout["decision"], "ELIGIBLE_FOR_SEPARATE_CONFIRMATION_REGISTRATION"
        )
        self.assertTrue(all(readout["promotion_checks"].values()))

    def test_non_resolved_source_order_never_qualifies(self) -> None:
        module, contract = self._contract()
        readout = module._opponent_prior_strength_pilot_readout(
            contract=contract,
            summary={"pair_scores": [1.0] * 8},
            applicability_readout=self._applicability(
                candidate_statuses={"lost_active_permutation": 1}
            ),
        )

        self.assertEqual(readout["decision"], "NO_EXTENSION")
        self.assertFalse(readout["promotion_checks"]["candidate_source_order_statuses_allowed"])


class WorldParallelismPilotContractTest(unittest.TestCase):
    def test_deadline_qualification_roots_default_to_the_configured_experiment_root(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "experiment"
            inside = {"root": str(parent / "candidate"), "manifest_sha256": "0" * 64, "pass_sha256": "1" * 64}
            outside = {**inside, "root": str(Path(directory) / "elsewhere" / "candidate")}

            def validate(payload):
                return module._validated_deadline_qualification(
                    payload, role="candidate", expected_workers=2, expected_provenance={}
                )

            with patch.dict(os.environ, {"POKEZERO_EXPERIMENT_OUT": ""}):
                with self.assertRaisesRegex(RuntimeError, "POKEZERO_EXPERIMENT_OUT"):
                    validate(inside)
            with patch.dict(os.environ, {"POKEZERO_EXPERIMENT_OUT": str(parent)}):
                with self.assertRaisesRegex(HeadToHeadError, "must be below"):
                    validate(outside)
                # Inside the configured root, validation moves on to the evidence files.
                with self.assertRaisesRegex(HeadToHeadError, "cannot read candidate deadline qualification evidence"):
                    validate(inside)

    @staticmethod
    def _runtime_context():
        observation = {
            "schema_version": "pokezero.observation.v4",
            "token_count": 23,
            "categorical_feature_count": 41,
            "numeric_feature_count": 132,
            "transition_token_count": 0,
            "feature_masks": {"exact_state": True},
            "category_vocab_sha256": "d" * 64,
        }
        return {
            "checkpoint_contract": {
                "checkpoint_sha256": "e" * 64,
                "observation_contract_sha256": "f" * 64,
                "observation_contract": observation,
                "model_device": "cpu",
                "showdown_source_sha256": "a" * 64,
                "exporter_revision": "pokezero.mcts-eval.exporter.v5",
            },
            "showdown_source": {"content_sha256": "a" * 64, "git_clean": True},
            "engine_fingerprint": "c" * 64,
        }

    def _inputs(self):
        module = _runner_module()
        manifest = {
            "world_parallelism_pilot": {
                "schema_version": module.MODEL_WORLD_PARALLELISM_PILOT_SCHEMA_VERSION,
                "stage": "pilot",
                "failure_retry_policy": module.MODEL_WORLD_PARALLELISM_PILOT_FAILURE_RETRY_POLICY,
                "minimum_effect_delta": module.MODEL_WORLD_PARALLELISM_PILOT_MINIMUM_EFFECT_DELTA,
                "terminal_decisions": list(module.MODEL_WORLD_PARALLELISM_PILOT_DECISIONS),
                "deadline_qualifications": {
                    "candidate": {
                        "root": "/fixture/experiment/r16",
                        "manifest_sha256": "a" * 64,
                        "pass_sha256": "b" * 64,
                    },
                    "incumbent": {
                        "root": "/fixture/experiment/r17",
                        "manifest_sha256": "c" * 64,
                        "pass_sha256": "d" * 64,
                    },
                },
            }
        }
        identity = {
            "source_commit": "a" * 40,
            "source_tree_sha256": "b" * 64,
            "engine_fingerprint": "c" * 64,
        }
        candidate = {**identity, "config_id": "world-workers-2"}
        incumbent = {**identity, "config_id": "world-workers-1"}
        bootstrap = {"resamples": 10_000, "seed": 2026091501, "confidence_level": 0.80}
        seeds = tuple(range(2026091501, 2026091509))
        return module, manifest, seeds, bootstrap, candidate, incumbent

    @staticmethod
    def _qualification(role: str, workers: int):
        return {
            "root": f"/fixture/experiment/{role}",
            "manifest_sha256": role[0] * 64,
            "pass_sha256": role[-1] * 64,
            "requirements": {
                "expected_decisions": 16,
                "model_world_workers": workers,
                "native_batch_guard_ms": 64,
                "requested_ms": 1_000,
                "sims_per_world": 256,
                "worlds": 4,
            },
            "completed_iterations_total": 2_384 if workers == 2 else 1_196,
            "worlds_searched_total": 32 if workers == 2 else 16,
        }

    def test_contract_requires_exact_same_clock_one_knob_contrast(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._inputs()
        with patch.object(
            module,
            "_validated_deadline_qualification",
            side_effect=[self._qualification("candidate", 2), self._qualification("incumbent", 1)],
        ) as qualified:
            contract = module._world_parallelism_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(),
                incumbent_config=_world_parallelism_config(model_world_workers=1),
                execution_mode="in_process",
                **self._runtime_context(),
            )

        self.assertEqual(contract["pilot_seeds"], list(seeds))
        self.assertEqual(
            contract["deadline_qualifications"]["candidate"]["completed_iterations_total"],
            2_384,
        )
        self.assertEqual(qualified.call_count, 2)

        with self.assertRaisesRegex(HeadToHeadError, "only model_world_workers"):
            module._world_parallelism_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(),
                incumbent_config=_world_parallelism_config(
                    model_world_workers=1,
                    search_batch=8,
                ),
                execution_mode="in_process",
                **self._runtime_context(),
            )
        with self.assertRaisesRegex(HeadToHeadError, "current in-process source"):
            module._world_parallelism_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(),
                incumbent_config=_world_parallelism_config(model_world_workers=1),
                execution_mode="isolated_build",
                **self._runtime_context(),
            )

        # The arms can agree with each other on a changed PUCT constant, yet
        # R16/R17 would then no longer be evidence for their clock/mechanics.
        # Use the real config dataclass so this remains true as it grows.
        with self.assertRaisesRegex(
            HeadToHeadError, "exact qualified soft-clock configuration"
        ):
            module._world_parallelism_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(c_puct=1.1),
                incumbent_config=_world_parallelism_config(
                    model_world_workers=1,
                    c_puct=1.1,
                ),
                execution_mode="in_process",
                **self._runtime_context(),
            )

    def test_readout_requires_effect_clean_roots_and_completed_search(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._inputs()
        with patch.object(
            module,
            "_validated_deadline_qualification",
            side_effect=[self._qualification("candidate", 2), self._qualification("incumbent", 1)],
        ):
            contract = module._world_parallelism_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(),
                incumbent_config=_world_parallelism_config(model_world_workers=1),
                execution_mode="in_process",
                **self._runtime_context(),
            )
        games = [
            SimpleNamespace(
                candidate_telemetry=SimpleNamespace(
                    total_iterations=10,
                    worlds_searched=2,
                    root_prior_fallbacks=0,
                ),
                incumbent_telemetry=SimpleNamespace(
                    total_iterations=5,
                    worlds_searched=1,
                    root_prior_fallbacks=0,
                ),
            )
            for _ in range(16)
        ]
        readout = module._world_parallelism_pilot_readout(
            contract=contract,
            summary={
                "pair_scores": [1.0] * len(seeds),
                "candidate_decision_wall_summary": {"count": 16, "p95": 1.1},
                "incumbent_decision_wall_summary": {"count": 16, "p95": 1.0},
            },
            games=games,
        )
        self.assertEqual(
            readout["decision"], "ELIGIBLE_FOR_SEPARATE_CONFIRMATION_REGISTRATION"
        )
        self.assertTrue(readout["promotion_checks"]["both_arms_completed_model_search"])

        games[0].candidate_telemetry.root_prior_fallbacks = 1
        null_readout = module._world_parallelism_pilot_readout(
            contract=contract,
            summary={"pair_scores": [1.0] * len(seeds)},
            games=games,
        )
        self.assertEqual(null_readout["decision"], "NO_EXTENSION")
        self.assertFalse(null_readout["promotion_checks"]["zero_root_prior_fallbacks"])

    def test_registered_world_parallelism_pilot_requires_durable_launcher(self) -> None:
        module, manifest, *_ = self._inputs()
        self.assertTrue(module._replacement_study_requires_durable_launcher(manifest))

    def test_deadline_totals_use_the_validator_normalized_decision_shape(self) -> None:
        module = _runner_module()
        summary = {
            "decisions": [
                {
                    "worlds_searched": 2,
                    "native_invocations": [
                        {"completed_iterations": 59},
                        {"completed_iterations": 52},
                    ],
                },
                {
                    "worlds_searched": 1,
                    "native_invocations": [{"completed_iterations": 60}],
                },
            ]
        }
        self.assertEqual(
            module._validated_deadline_totals(summary, role="candidate"), (171, 3)
        )

        with self.assertRaisesRegex(HeadToHeadError, "recomputed decision 0 is malformed"):
            module._validated_deadline_totals(
                {"decisions": [{"worlds_searched": 2}]}, role="candidate"
            )

    def test_on_disk_qualification_with_different_checkpoint_is_refused_before_games(self) -> None:
        """A real historical PASS cannot authorize a different live model.

        This deliberately uses on-disk MANIFEST/PASS bytes rather than mocking
        the qualification reader: the failure must happen after immutable
        receipt binding and before an absent decision directory could be read
        as a resume opportunity.
        """

        module = _runner_module()
        runtime = self._runtime_context()
        expected = module._world_parallelism_qualification_provenance(**runtime)
        expected["search_config"] = {
            **expected["search_config"],
            "model_world_workers": 2,
        }
        requirements = {
            **module.MODEL_WORLD_PARALLELISM_PILOT_DEADLINE_REQUIREMENTS,
            "model_world_workers": 2,
        }
        with tempfile.TemporaryDirectory() as directory:
            evidence_parent = Path(directory) / "experiment"
            root = evidence_parent / "candidate"
            root.mkdir(parents=True)
            qualification_checkpoint = dict(runtime["checkpoint_contract"])
            qualification_checkpoint["checkpoint_sha256"] = "0" * 64
            manifest = {
                "requirements": requirements,
                "checkpoint": qualification_checkpoint,
                "showdown_source": runtime["showdown_source"],
                "active_source": {
                    "commit": "1" * 40,
                    "execution_tree_sha256": "2" * 64,
                    "tree_status": "clean_git_checkout",
                },
                "source_receipt": {
                    "schema_version": "pokezero.mcts-deadline-source-receipt.v1",
                    "complete": True,
                    "source_commit": "1" * 40,
                    "execution_tree_sha256": "2" * 64,
                    "engine_fingerprint": runtime["engine_fingerprint"],
                },
                "deadline_mechanics": {
                    "engine_build_fingerprint": {
                        "fingerprint": runtime["engine_fingerprint"]
                    },
                    "engine_search_sha256": expected["engine_search_sha256"],
                },
                "search_config": expected["search_config"],
            }
            terminal = {
                "state": "PASS",
                "marker": "DEADLINE_QUALIFICATION_PASS",
                "manifest": manifest,
            }
            manifest_path = root / "MANIFEST.json"
            pass_path = root / "PASS.json"
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            pass_path.write_text(
                json.dumps(terminal, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            raw = {
                "root": str(root),
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "pass_sha256": hashlib.sha256(pass_path.read_bytes()).hexdigest(),
            }
            with self.assertRaisesRegex(HeadToHeadError, "checkpoint checkpoint_sha256 differs"):
                module._validated_deadline_qualification(
                    raw,
                    role="candidate",
                    expected_workers=2,
                    expected_provenance=expected,
                    evidence_parent=evidence_parent,
                )


class BackupRepairPilotContractTest(unittest.TestCase):
    def test_bootstrap_contract_keeps_the_validated_mapping_for_downstream_gates(self) -> None:
        module = _runner_module()
        manifest = {"bootstrap": {"resamples": 10_000, "seed": 20260910, "confidence_level": 0.80}}
        bootstrap, resamples, seed, confidence = module._bootstrap_contract(manifest)
        self.assertEqual(bootstrap, manifest["bootstrap"])
        self.assertEqual((resamples, seed, confidence), (10_000, 20260910, 0.80))

    def test_bootstrap_settings_include_the_declared_confidence(self) -> None:
        module = _runner_module()
        self.assertEqual(
            module._bootstrap_settings(
                {"bootstrap": {"resamples": 10_000, "seed": 20260910, "confidence_level": 0.80}}
            ),
            (10_000, 20260910, 0.80),
        )
        with self.assertRaisesRegex(HeadToHeadError, "confidence level"):
            module._bootstrap_settings(
                {"bootstrap": {"resamples": 10_000, "seed": 20260910, "confidence_level": 1.0}}
            )

    def _contract_inputs(self):
        module = _runner_module()
        pilot_seeds = tuple(range(2026091201, 2026091213))
        confirmation_seeds = list(range(2026091301, 2026091351))
        manifest = {
            "study": {
                "schema_version": module.BACKUP_REPAIR_PILOT_SCHEMA_VERSION,
                "stage": "pilot",
                "minimum_effect_delta": 0.05,
                "reserved_confirmation_seeds": confirmation_seeds,
                "replaces_nonbankable_study": module.BACKUP_REPAIR_SUPERSEDED_STUDY,
                "failure_retry_policy": module.BACKUP_REPAIR_FAILURE_RETRY_POLICY,
                "runtime_compatibility": module.BACKUP_REPAIR_RUNTIME_COMPATIBILITY,
            }
        }
        bootstrap = {"resamples": 10_000, "seed": 20260908, "confidence_level": 0.80}
        candidate = {
            "source_commit": module.BACKUP_REPAIR_CANDIDATE_RUNTIME_COMMIT,
            "config_id": "corrected-backups",
        }
        incumbent = {
            "source_commit": module.BACKUP_REPAIR_INCUMBENT_RUNTIME_COMMIT,
            "config_id": "pre-repair-backups",
        }
        return module, manifest, pilot_seeds, bootstrap, candidate, incumbent

    def test_contract_freezes_the_exact_contrast_and_reserved_roster(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._contract_inputs()

        contract = module._backup_repair_pilot_contract(
            manifest,
            seeds=seeds,
            bootstrap=bootstrap,
            candidate_raw=candidate,
            incumbent_raw=incumbent,
            candidate_config=_PilotConfig(),
            incumbent_config=_PilotConfig(),
        )

        self.assertEqual(contract["pilot_seeds"], list(seeds))
        self.assertEqual(contract["reserved_confirmation_seeds"], manifest["study"]["reserved_confirmation_seeds"])
        self.assertEqual(contract["confidence_level"], 0.80)
        self.assertEqual(
            contract["replaces_nonbankable_study"], module.BACKUP_REPAIR_SUPERSEDED_STUDY
        )
        self.assertEqual(
            contract["failure_retry_policy"], module.BACKUP_REPAIR_FAILURE_RETRY_POLICY
        )
        self.assertEqual(contract["candidate_runtime_commit"], candidate["source_commit"])
        self.assertEqual(contract["runtime_compatibility"], module.BACKUP_REPAIR_RUNTIME_COMPATIBILITY)

    def test_contract_refuses_configuration_or_roster_drift(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._contract_inputs()
        with self.assertRaisesRegex(HeadToHeadError, "identical EngineMctsConfig"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(search_sims=512),
            )

        manifest["study"]["reserved_confirmation_seeds"][0] = seeds[0]
        with self.assertRaisesRegex(HeadToHeadError, "overlap"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

    def test_contract_refuses_superseded_rosters_or_failure_policy_drift(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._contract_inputs()
        manifest["study"]["schema_version"] = "pokezero.mcts-h2h-backup-repair-pilot.v1"
        with self.assertRaisesRegex(HeadToHeadError, "registered backup-repair"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

        manifest["study"]["schema_version"] = module.BACKUP_REPAIR_PILOT_SCHEMA_VERSION
        manifest["study"]["failure_retry_policy"] = {
            **module.BACKUP_REPAIR_FAILURE_RETRY_POLICY,
            "nonzero_runner_exit": "retry",
        }
        with self.assertRaisesRegex(HeadToHeadError, "failure/retry"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

        manifest["study"]["failure_retry_policy"] = module.BACKUP_REPAIR_FAILURE_RETRY_POLICY
        reused = (*seeds[:-1], module.BACKUP_REPAIR_SUPERSEDED_PILOT_SEEDS[0])
        with self.assertRaisesRegex(HeadToHeadError, "non-bankable study"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=reused,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

        manifest["study"]["runtime_compatibility"] = {}
        with self.assertRaisesRegex(HeadToHeadError, "runtime compatibility delta"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

    def test_contract_refuses_any_unreviewed_runtime_source_revision(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._contract_inputs()
        candidate["source_commit"] = "a" * 40
        with self.assertRaisesRegex(HeadToHeadError, "exact reviewed corrected-backup runtime"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

        candidate["source_commit"] = module.BACKUP_REPAIR_CANDIDATE_RUNTIME_COMMIT
        incumbent["source_commit"] = "b" * 40
        with self.assertRaisesRegex(HeadToHeadError, "exact reviewed predecessor runtime"):
            module._backup_repair_pilot_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_PilotConfig(),
                incumbent_config=_PilotConfig(),
            )

    def test_readout_uses_the_predeclared_delta_and_scopes_prior_fallbacks(self) -> None:
        module, manifest, seeds, bootstrap, candidate, incumbent = self._contract_inputs()
        contract = module._backup_repair_pilot_contract(
            manifest,
            seeds=seeds,
            bootstrap=bootstrap,
            candidate_raw=candidate,
            incumbent_raw=incumbent,
            candidate_config=_PilotConfig(),
            incumbent_config=_PilotConfig(),
        )
        games = [
            SimpleNamespace(
                candidate_telemetry=SimpleNamespace(
                    fallback_decisions=0,
                    prior_fallbacks=0,
                    root_prior_fallbacks=0,
                    branch_prior_fallbacks=0,
                ),
                incumbent_telemetry=SimpleNamespace(
                    fallback_decisions=0,
                    prior_fallbacks=0,
                    root_prior_fallbacks=0,
                    branch_prior_fallbacks=0,
                ),
            )
            for _ in range(24)
        ]
        readout = module._backup_repair_pilot_readout(
            contract=contract,
            summary={"pair_scores": [1.0] * len(seeds)},
            games=games,
        )
        self.assertEqual(readout["candidate_score_delta_from_neutral"], {
            "point": 0.5,
            "low": 0.5,
            "high": 0.5,
        })
        self.assertEqual(readout["decision"], "ELIGIBLE_FOR_RESERVED_CONFIRMATION")

        # A simulated future node can lack an authoritative request after a
        # simulated replacement. Keep that refusal visible without treating it
        # as a failure of the live root action.
        games[0].candidate_telemetry.prior_fallbacks = 1
        games[0].candidate_telemetry.branch_prior_fallbacks = 1
        branch_readout = module._backup_repair_pilot_readout(
            contract=contract,
            summary={"pair_scores": [1.0] * len(seeds)},
            games=games,
        )
        self.assertEqual(branch_readout["decision"], "ELIGIBLE_FOR_RESERVED_CONFIRMATION")
        self.assertEqual(
            branch_readout["fallback_counts"]["candidate_branch_prior_fallbacks"], 1
        )

        games[0].candidate_telemetry.prior_fallbacks = 2
        games[0].candidate_telemetry.root_prior_fallbacks = 1
        fallback_readout = module._backup_repair_pilot_readout(
            contract=contract,
            summary={"pair_scores": [1.0] * len(seeds)},
            games=games,
        )
        self.assertEqual(fallback_readout["decision"], "INCONCLUSIVE_OR_NOT_PROMOTED")
        self.assertFalse(
            fallback_readout["promotion_checks"]["no_decision_or_root_prior_fallbacks"]
        )

    def test_replacement_cli_refuses_direct_or_terminalled_roots_before_work(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out_dir = root / "out"
            out_dir.mkdir()
            manifest = root / "manifest.json"
            manifest.write_text(
                "{"
                f"\"schema_version\":\"{module.MANIFEST_SCHEMA_VERSION}\","
                f"\"study\":{{\"schema_version\":\"{module.BACKUP_REPAIR_PILOT_SCHEMA_VERSION}\"}}"
                "}\n",
                encoding="utf-8",
            )
            argv = [
                "--checkpoint",
                str(root / "unread-checkpoint.pt"),
                "--showdown-root",
                str(root / "unread-showdown"),
                "--manifest",
                str(manifest),
                "--out-dir",
                str(out_dir),
            ]
            with patch.object(module, "_source_provenance", side_effect=AssertionError):
                with self.assertRaisesRegex(HeadToHeadError, "durable-launcher attempt id"):
                    module.main(argv)

            (out_dir / module.RUNNER_TERMINAL_NAME).write_text("not read\n", encoding="utf-8")
            with patch.object(module, "_source_provenance", side_effect=AssertionError):
                with self.assertRaisesRegex(HeadToHeadError, "terminal handoff"):
                    module.main(argv)

    def test_replacement_requires_a_matching_immutable_launcher_receipt(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "out"
            attempt_id = "attempt-a"
            receipt = out_dir / "launcher-attempts" / f"{attempt_id}.json"
            receipt.parent.mkdir(parents=True)
            runner_script = Path(module.__file__).resolve()
            module._write_immutable_json(
                receipt,
                {
                    "schema_version": module.DURABLE_LAUNCHER_ATTEMPT_SCHEMA_VERSION,
                    "attempt_id": attempt_id,
                    "runner_script": str(runner_script),
                    "runner_script_sha256": module._sha256_file(runner_script),
                    "writer_lock": str(out_dir / "runner-writer.lock"),
                },
            )
            environment = {
                module.DURABLE_LAUNCHER_ATTEMPT_ID_ENV: attempt_id,
                module.DURABLE_LAUNCHER_OUT_DIR_ENV: str(out_dir),
                module.DURABLE_LAUNCHER_ATTEMPT_RECEIPT_ENV: str(receipt),
            }
            with patch.dict(os.environ, environment, clear=False):
                with self.assertRaisesRegex(HeadToHeadError, "writer-lock fd"):
                    module._require_durable_launcher_handoff(out_dir)

            lock_path = out_dir / "runner-writer.lock"
            lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                environment[module.DURABLE_LAUNCHER_WRITER_LOCK_FD_ENV] = str(lock_fd)
                with patch.dict(os.environ, environment, clear=False):
                    module._require_durable_launcher_handoff(out_dir)
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

            with patch.dict(
                os.environ,
                {**environment, module.DURABLE_LAUNCHER_ATTEMPT_ID_ENV: "wrong"},
                clear=False,
            ):
                with self.assertRaisesRegex(HeadToHeadError, "receipt does not match"):
                    module._require_durable_launcher_handoff(out_dir)


class BootstrapConfidenceTest(unittest.TestCase):
    def test_confidence_level_controls_percentile_width_and_rejects_invalid_values(self) -> None:
        values = [0.0, 0.5, 1.0]
        draws = [[0, 0, 0], [0, 1, 2], [2, 2, 2]]
        narrow = bootstrap_mean(values, draws, confidence_level=0.50)
        wide = bootstrap_mean(values, draws, confidence_level=0.95)
        self.assertGreaterEqual(narrow.low, wide.low)
        self.assertLessEqual(narrow.high, wide.high)
        with self.assertRaisesRegex(ValueError, "strictly between"):
            bootstrap_mean(values, draws, confidence_level=1.0)


class SourceReceiptTest(unittest.TestCase):
    def test_durable_output_cannot_dirty_the_executing_source_tree(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(module, "REPO_ROOT", root):
                with self.assertRaisesRegex(HeadToHeadError, "outside the PokeZero source"):
                    module._durable_output_root(root / "evidence")
                self.assertEqual(
                    module._durable_output_root(root.parent / "durable-evidence"),
                    (root.parent / "durable-evidence").resolve(),
                )

    def test_image_receipt_covers_the_executed_battle_bridge(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src" / "pokezero").mkdir(parents=True)
            scripts = root / "scripts"
            scripts.mkdir()
            (root / "src" / "pokezero" / "runtime.py").write_text(
                "VALUE = 1\n", encoding="utf-8"
            )
            bridge = scripts / "battle_bridge.mjs"
            bridge.write_text("export const bridge = 1;\n", encoding="utf-8")
            (scripts / "battle_bridge_boundary_requests.mjs").write_text(
                "export const requests = 1;\n", encoding="utf-8"
            )
            with (
                patch.object(module, "REPO_ROOT", root),
                patch.dict(os.environ, {"POKEZERO_COMMIT": "a" * 40}, clear=False),
            ):
                first = module._source_provenance()
                bridge.write_text("export const bridge = 2;\n", encoding="utf-8")
                changed = module._source_provenance()

        self.assertEqual(first["tree_status"], "explicit_hash_without_git_python_and_bridge")
        self.assertNotEqual(first["tree_sha256"], changed["tree_sha256"])

    def test_isolated_worker_receipt_must_bind_the_exact_clean_incumbent(self) -> None:
        module = _runner_module()
        incumbent = _spec(
            "incumbent",
            policy_id="incumbent",
            config={
                "leaf_eval": "model",
                "search_sims": 32,
                "search_batch": 1,
                "model_decision_time_ms": None,
                "model_native_batch_guard_ms": 0,
            },
        )
        receipt = {
            "policy": incumbent.to_payload(),
            "commit": incumbent.source_commit,
            "tree_sha256": incumbent.source_tree_sha256,
            "tree_status": "clean_tracked_checkout",
            "engine_fingerprint": incumbent.engine_fingerprint,
            "worker_bootstrap_sha256": "a" * 64,
            "reset_protocol": "policy_method_or_fresh_source_policy.v1",
            "config_compatibility": {
                "protocol": "disabled-diagnostic-omission.v1",
                "omitted_disabled_fields": [
                    "model_decision_time_ms", "model_native_batch_guard_ms",
                ],
            },
        }
        self.assertEqual(
            module._validate_isolated_receipt(
                receipt, policy=incumbent, role="incumbent", bootstrap_sha256="a" * 64
            )["commit"],
            incumbent.source_commit,
        )
        receipt["tree_status"] = "dirty"
        with self.assertRaisesRegex(HeadToHeadError, "clean source checkout"):
            module._validate_isolated_receipt(
                receipt, policy=incumbent, role="incumbent", bootstrap_sha256="a" * 64
            )
        receipt["tree_status"] = "clean_tracked_checkout"
        receipt.pop("reset_protocol")
        with self.assertRaisesRegex(HeadToHeadError, "source-safe reset protocol"):
            module._validate_isolated_receipt(
                receipt, policy=incumbent, role="incumbent", bootstrap_sha256="a" * 64
            )

    def test_isolated_worker_receipt_refuses_behavior_bearing_compatibility_omission(self) -> None:
        module = _runner_module()
        incumbent = _spec(
            "incumbent",
            policy_id="incumbent",
            config={
                "leaf_eval": "model",
                "search_sims": 32,
                "search_batch": 1,
                "root_selector_shadow": True,
            },
        )
        receipt = {
            "policy": incumbent.to_payload(),
            "commit": incumbent.source_commit,
            "tree_sha256": incumbent.source_tree_sha256,
            "tree_status": "clean_tracked_checkout",
            "engine_fingerprint": incumbent.engine_fingerprint,
            "worker_bootstrap_sha256": "a" * 64,
            "reset_protocol": "policy_method_or_fresh_source_policy.v1",
            "config_compatibility": {
                "protocol": "disabled-diagnostic-omission.v1",
                "omitted_disabled_fields": ["root_selector_shadow"],
            },
        }

        with self.assertRaisesRegex(HeadToHeadError, "not explicitly disabled"):
            module._validate_isolated_receipt(
                receipt, policy=incumbent, role="incumbent", bootstrap_sha256="a" * 64
            )

        missing_field_policy = _spec("incumbent", policy_id="incumbent")
        receipt["policy"] = missing_field_policy.to_payload()
        receipt["config_compatibility"] = {
            "protocol": "disabled-diagnostic-omission.v1",
            "omitted_disabled_fields": ["root_selector_shadow"],
        }
        with self.assertRaisesRegex(HeadToHeadError, "not explicitly disabled"):
            module._validate_isolated_receipt(
                receipt,
                policy=missing_field_policy,
                role="incumbent",
                bootstrap_sha256="a" * 64,
            )

        guarded_policy = _spec(
            "incumbent",
            policy_id="incumbent",
            config={
                "leaf_eval": "model",
                "search_sims": 32,
                "search_batch": 1,
                "model_native_batch_guard_ms": 1,
            },
        )
        receipt["policy"] = guarded_policy.to_payload()
        receipt["config_compatibility"] = {
            "protocol": "disabled-diagnostic-omission.v1",
            "omitted_disabled_fields": ["model_native_batch_guard_ms"],
        }
        with self.assertRaisesRegex(HeadToHeadError, "not explicitly disabled"):
            module._validate_isolated_receipt(
                receipt,
                policy=guarded_policy,
                role="incumbent",
                bootstrap_sha256="a" * 64,
            )

    def test_isolated_worker_stderr_keeps_prior_attempts_and_gives_a_retry_a_fresh_path(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            out_root = Path(directory)
            first = module._isolated_worker_stderr_path(
                out_root,
                attempt_id="a" * 32,
                seed=19,
                candidate_seat="p1",
                role="candidate",
            )
            retry = module._isolated_worker_stderr_path(
                out_root,
                attempt_id="b" * 32,
                seed=19,
                candidate_seat="p1",
                role="candidate",
            )
            first.parent.mkdir(parents=True)
            first.write_text("interrupted child stderr\n", encoding="utf-8")

            self.assertNotEqual(first, retry)
            self.assertTrue(first.is_file())
            self.assertEqual(
                retry.relative_to(out_root).as_posix(),
                "worker-stderr/attempt-" + "b" * 32 + "/seed-19-p1-candidate.log",
            )

    def test_isolated_worker_error_path_is_attempt_scoped_and_create_only(self) -> None:
        module = _runner_module()
        with tempfile.TemporaryDirectory() as directory:
            path = module._isolated_worker_error_path(
                Path(directory),
                attempt_id="c" * 32,
                seed=19,
                candidate_seat="p2",
                role="incumbent",
            )
        self.assertEqual(
            path.relative_to(directory).as_posix(),
            "worker-errors/attempt-" + "c" * 32 + "/seed-19-p2-incumbent.json",
        )


class OwnPolicyPriorStudyContractTest(unittest.TestCase):
    @staticmethod
    def _identity():
        return {
            "source_commit": "a" * 40,
            "source_tree_sha256": "b" * 64,
            "engine_fingerprint": "c" * 64,
        }

    def _inputs(self, *, stage="preflight"):
        module = _runner_module()
        manifest = {
            "max_decision_rounds": 250,
            "own_policy_prior_study": {
                "schema_version": module.OWN_POLICY_PRIOR_STUDY_SCHEMA_VERSION,
                "stage": stage,
                "failure_retry_policy": module.OWN_POLICY_PRIOR_STUDY_FAILURE_RETRY_POLICY,
                "minimum_effect_delta": 0.05,
                "max_p95_decision_wall_seconds": 1.20,
                "max_guided_to_uniform_mean_wall_ratio": 1.05,
                "terminal_decisions": list(module.OWN_POLICY_PRIOR_STUDY_DECISIONS),
            },
        }
        identity = self._identity()
        candidate = {**identity, "config_id": "guided-priors"}
        incumbent = {**identity, "config_id": "uniform-priors"}
        count = 4 if stage == "preflight" else 200 if stage == "strength_shard" else 400
        if stage == "strength_shard":
            manifest["own_policy_prior_study"].update(
                {"shard_index": 0, "full_roster_sha256": "d" * 64}
            )
        return (
            module,
            manifest,
            tuple(range(2026091501, 2026091501 + count)),
            {"resamples": 10_000, "seed": 20260915, "confidence_level": 0.95},
            candidate,
            incumbent,
        )

    def _contract(self, *, stage="preflight"):
        module, manifest, seeds, bootstrap, candidate, incumbent = self._inputs(stage=stage)
        contract = module._own_policy_prior_study_contract(
            manifest,
            seeds=seeds,
            bootstrap=bootstrap,
            candidate_raw=candidate,
            incumbent_raw=incumbent,
            candidate_config=_world_parallelism_config(
                model_world_workers=1, model_priors=True, override_telemetry=True
            ),
            incumbent_config=_world_parallelism_config(
                model_world_workers=1, model_priors=False, override_telemetry=True
            ),
            execution_mode="isolated_build",
        )
        return module, contract, seeds

    @staticmethod
    def _summary(scores):
        return {
            "pair_scores": list(scores),
            "candidate_score": {"point": sum(scores) / len(scores), "low": 0.51, "high": 0.60},
            "candidate_root_prior_fallbacks": 0,
            "incumbent_root_prior_fallbacks": 0,
            "candidate_iterations": 100,
            "incumbent_iterations": 100,
            "candidate_worlds_searched": 16,
            "incumbent_worlds_searched": 16,
            "candidate_override_measured_decisions": 16,
            "incumbent_override_measured_decisions": 0,
            "candidate_model_override_decisions": 4,
            "incumbent_model_override_decisions": 0,
            "candidate_decision_wall_summary": {
                "count": 16, "total_s": 16.0, "p95_s": 1.1,
            },
            "incumbent_decision_wall_summary": {
                "count": 16, "total_s": 16.0, "p95_s": 1.0,
            },
        }

    @staticmethod
    def _games(seeds, *, capped=False):
        return [
            SimpleNamespace(
                seed=seed,
                terminal_capped=capped,
                result=SimpleNamespace(outcome="cap" if capped else "win"),
            )
            for seed in seeds
            for _seat in ("p1", "p2")
        ]

    def test_contract_binds_the_only_model_prior_difference_and_registered_roster(self) -> None:
        module, contract, seeds = self._contract()
        self.assertEqual(contract["registered_seeds"], list(seeds))
        self.assertEqual(contract["stage"], "preflight")

        module, manifest, seeds, bootstrap, candidate, incumbent = self._inputs()
        with self.assertRaisesRegex(HeadToHeadError, "only model_priors"):
            module._own_policy_prior_study_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(
                    model_world_workers=1, model_priors=True, override_telemetry=True
                ),
                incumbent_config=_world_parallelism_config(
                    model_world_workers=1,
                    model_priors=False,
                    search_batch=8,
                    override_telemetry=True,
                ),
                execution_mode="isolated_build",
            )
        with self.assertRaisesRegex(HeadToHeadError, "source-isolated"):
            module._own_policy_prior_study_contract(
                manifest,
                seeds=seeds,
                bootstrap=bootstrap,
                candidate_raw=candidate,
                incumbent_raw=incumbent,
                candidate_config=_world_parallelism_config(
                    model_world_workers=1, model_priors=True, override_telemetry=True
                ),
                incumbent_config=_world_parallelism_config(
                    model_world_workers=1, model_priors=False, override_telemetry=True
                ),
                execution_mode="in_process",
            )

    def test_preflight_requires_clean_search_and_timing(self) -> None:
        module, contract, seeds = self._contract()
        readout = module._own_policy_prior_study_readout(
            contract=contract,
            summary=self._summary([1.0] * len(seeds)),
            games=self._games(seeds),
        )
        self.assertEqual(readout["decision"], "PREFLIGHT_PASS")
        self.assertTrue(all(readout["validity_checks"].values()))

        rejected_summary = self._summary([1.0] * len(seeds))
        rejected_summary["candidate_decision_wall_summary"] = {
            "count": 16, "total_s": 18.0, "p95_s": 1.3,
        }
        rejected = module._own_policy_prior_study_readout(
            contract=contract, summary=rejected_summary, games=self._games(seeds)
        )
        self.assertEqual(rejected["decision"], "PREFLIGHT_NONPASS")
        self.assertFalse(rejected["validity_checks"]["timing_eligible"])

        no_model_witness = self._summary([1.0] * len(seeds))
        no_model_witness["candidate_override_measured_decisions"] = 0
        unproven = module._own_policy_prior_study_readout(
            contract=contract, summary=no_model_witness, games=self._games(seeds)
        )
        self.assertEqual(unproven["decision"], "PREFLIGHT_NONPASS")
        self.assertFalse(unproven["validity_checks"]["guided_arm_has_model_action_witness"])

    def test_strength_readout_distinguishes_positive_harm_and_cap_sensitive_results(self) -> None:
        module, contract, seeds = self._contract(stage="strength")
        positive_summary = self._summary([1.0] * len(seeds))
        positive_summary["candidate_score"] = {"point": 0.60, "low": 0.51, "high": 0.70}
        positive = module._own_policy_prior_study_readout(
            contract=contract, summary=positive_summary, games=self._games(seeds)
        )
        self.assertEqual(positive["decision"], "USE_GUIDED_MCTS_AS_RESEARCH_BASELINE")

        harmful_summary = self._summary([0.0] * len(seeds))
        harmful_summary["candidate_score"] = {"point": 0.40, "low": 0.30, "high": 0.49}
        harmful = module._own_policy_prior_study_readout(
            contract=contract, summary=harmful_summary, games=self._games(seeds)
        )
        self.assertEqual(harmful["decision"], "GUIDANCE_HARMED_THIS_CONFIGURATION")

        cap_sensitive = module._own_policy_prior_study_readout(
            contract=contract, summary=positive_summary, games=self._games(seeds, capped=True)
        )
        self.assertEqual(cap_sensitive["decision"], "INCONCLUSIVE")
        self.assertIsNotNone(cap_sensitive["cap_sensitivity_delta_from_neutral"])

    def test_strength_shard_is_validated_but_does_not_claim_strength(self) -> None:
        module, contract, seeds = self._contract(stage="strength_shard")
        readout = module._own_policy_prior_study_readout(
            contract=contract, summary=self._summary([1.0] * len(seeds)), games=self._games(seeds)
        )
        self.assertEqual(readout["decision"], "SHARD_COMPLETE")
        self.assertEqual(contract["shard_index"], 0)


if __name__ == "__main__":
    unittest.main()
