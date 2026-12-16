from collections.abc import Mapping
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import queue
import random
import shutil
from types import SimpleNamespace
import unittest
from unittest import mock
from typing import Any

import pokezero.local_showdown as local_showdown_module
from pokezero.local_showdown import (
    DEFAULT_SHOWDOWN_ROOT,
    LocalShowdownConfig,
    LocalShowdownError,
    LocalShowdownEnv,
    LocalShowdownSnapshot,
    _drain_stderr,
    _drain_stdout,
    _public_materialization_payload,
    _start_players_payload,
    requested_players_from_requests,
    showdown_seed_from_int,
)
from pokezero.mcts_diagnostics import (
    root_puct_direct_materialization_rejection_category,
    sanitize_root_puct_direct_materialization_rejection_categories,
)
from pokezero.observation import ObservationFeatureMasks
from pokezero.env import BattleStartOverride
from pokezero.policy import RandomLegalPolicy
from pokezero.rollout import RolloutConfig, RolloutDriver
from pokezero.search import (
    prepare_direct_materialization_prefix,
    puct_branch_search,
    release_prepared_replay_prefix,
)
from pokezero.showdown import (
    DEFAULT_OBSERVATION_FEATURE_MASKS,
    V2_1_REPLAY_OBSERVATION_SPEC,
    normalize_for_player,
    parse_showdown_replay,
    showdown_choice_for_action,
)
from pokezero.showdown_fixture import DEFAULT_GEN3_CUSTOM_FORMAT, FixturePokemon, pack_team
from pokezero.trajectory import BattleTrajectory


def _active_hp_from_snapshot(snapshot: LocalShowdownSnapshot, player: str) -> int:
    battle = snapshot.bridge_snapshot["battle"]
    side_index = 0 if player == "p1" else 1
    hp = battle["sides"][side_index]["pokemon"][0]["hp"]
    assert isinstance(hp, int)
    return hp


def _active_substitute_from_snapshot(
    snapshot: LocalShowdownSnapshot, player: str
) -> Mapping[str, Any] | None:
    """The materialized Substitute volatile state, straight out of the bridge snapshot."""

    battle = snapshot.bridge_snapshot["battle"]
    side_index = 0 if player == "p1" else 1
    volatiles = battle["sides"][side_index]["pokemon"][0].get("volatiles") or {}
    substitute = volatiles.get("substitute")
    assert substitute is None or isinstance(substitute, Mapping)
    return substitute


def _active_maxhp_from_snapshot(snapshot: LocalShowdownSnapshot, player: str) -> int:
    battle = snapshot.bridge_snapshot["battle"]
    side_index = 0 if player == "p1" else 1
    maxhp = battle["sides"][side_index]["pokemon"][0]["maxhp"]
    assert isinstance(maxhp, int)
    return maxhp


def _without_substitute_volatile(materialization: Any, *, player: str) -> Any:
    """Drop only the Substitute VOLATILE, leaving its provenance behind.

    The mirror image of `_with_substitute_provenance`: it makes the payload's two halves
    disagree in the other direction, which is the half a volatile-side guard cannot see.
    """

    replay = materialization.replay
    remaining = tuple(v for v in replay.volatiles[player] if v != "substitute")
    return replace(
        materialization,
        replay=replace(
            replay, volatiles={**dict(replay.volatiles), player: remaining}
        ),
    )


def _with_substitute_volatile(materialization: Any, *, player: str) -> Any:
    """Add the Substitute VOLATILE without changing anything else.

    Needed to reach guards that fire on the sampled world rather than on the provenance:
    a Substitute must be publicly up before the resolver ever sizes one.
    """

    replay = materialization.replay
    existing = tuple(replay.volatiles.get(player, ()))
    if "substitute" in existing:
        return materialization
    return replace(
        materialization,
        replay=replace(
            replay,
            volatiles={**dict(replay.volatiles), player: existing + ("substitute",)},
        ),
    )


def _with_substitute_provenance(
    materialization: Any,
    *,
    player: str,
    state: str | None,
    depletion: int | None = None,
    min_depletion: int = 0,
) -> Any:
    """Rewrite only the Substitute provenance triple on a real captured state.

    The provenance combinations that matter (`exact`, `unknown`, and every malformed
    pairing) need a specific public damage chronology to arise naturally, which would make
    each of these a fragile multi-turn battle script pinned to a damage roll. Everything
    else in the payload stays exactly as the parser produced it.
    """

    other = "p2" if player == "p1" else "p1"
    replay = materialization.replay
    return replace(
        materialization,
        replay=replace(
            replay,
            substitute_health_state={
                player: state,
                other: replay.substitute_health_state.get(other, "absent"),
            }
            if state is not None
            else {other: replay.substitute_health_state.get(other, "absent")},
            substitute_depletion={
                player: depletion,
                other: replay.substitute_depletion.get(other),
            },
            substitute_min_depletion={
                player: min_depletion,
                other: replay.substitute_min_depletion.get(other, 0),
            },
        ),
    )


def _with_substitute_origin(materialization: Any, *, player: str, origin: str | None) -> Any:
    """Rewrite only the creator identity, retaining all existing public state."""

    replay = materialization.replay
    other = "p2" if player == "p1" else "p1"
    return replace(
        materialization,
        replay=replace(
            replay,
            substitute_origin_species={
                player: origin,
                other: replay.substitute_origin_species.get(other),
            },
        ),
    )


def _active_item_state_from_snapshot(snapshot: LocalShowdownSnapshot, player: str) -> tuple[str, str]:
    battle = snapshot.bridge_snapshot["battle"]
    side_index = 0 if player == "p1" else 1
    pokemon = battle["sides"][side_index]["pokemon"][0]
    current_item = pokemon["item"]
    assigned_item = pokemon["set"]["item"]
    assert isinstance(current_item, str)
    assert isinstance(assigned_item, str)
    return current_item, assigned_item


def request_payload(
    side: str,
    *,
    wait: bool = False,
    force_switch: bool = False,
    trapped: bool = False,
    maybe_trapped: bool = False,
    disabled_moves: bool = False,
) -> dict:
    moves = [
        {"move": "Tackle", "id": "tackle", "disabled": disabled_moves},
        {"move": "Protect", "id": "protect", "disabled": disabled_moves},
    ]
    active = {"moves": moves}
    if trapped:
        active["trapped"] = True
    if maybe_trapped:
        active["maybeTrapped"] = True
    payload = {
        "active": [active],
        "side": {
            "name": f"PokeZero {side}",
            "id": side,
            "pokemon": [
                {
                    "ident": f"{side}: Charizard",
                    "details": "Charizard, L80, M",
                    "condition": "250/250",
                    "active": True,
                },
                {
                    "ident": f"{side}: Snorlax",
                    "details": "Snorlax, L80, M",
                    "condition": "350/350",
                    "active": False,
                },
            ],
        },
    }
    if wait:
        payload = {"wait": True, "side": payload["side"]}
    if force_switch:
        payload = {"forceSwitch": [True], "side": payload["side"]}
    return payload


def replay_lines_with_request(request: dict) -> list[str]:
    side = request["side"]["id"]
    opponent = "p2" if side == "p1" else "p1"
    return [
        "|player|p1|PokeZero p1|",
        "|player|p2|PokeZero p2|",
        f"|switch|{side}a: Charizard|Charizard, L80, M|250/250",
        f"|switch|{opponent}a: Blastoise|Blastoise, L80, M|250/250",
        f"|request|{json.dumps(request, separators=(',', ':'))}",
    ]


def integration_config() -> LocalShowdownConfig | None:
    root = Path(os.environ.get("POKEZERO_SHOWDOWN_ROOT") or DEFAULT_SHOWDOWN_ROOT)
    if not (root / "dist" / "sim" / "index.js").exists():
        return None
    if shutil.which("node") is None:
        return None
    # Pinned to v2.1: these are env-mechanics batteries (custom-game injection,
    # snapshot/restore, reseed) written pre-flip; under the v2.2 default their off-pool
    # fixture species would pollute the shared (cached) turn-merged vocabulary's OOV
    # ledger, which the turn-merged tests and the doc extractor assert stays clean.
    return LocalShowdownConfig(
        showdown_root=root,
        read_timeout_seconds=10.0,
        observation_spec=V2_1_REPLAY_OBSERVATION_SPEC,
    )


def _without_timestamp_lines(lines: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(line for line in lines if not line.startswith("|t:|"))


def _without_timestamp_or_reseed_lines(lines: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        line
        for line in lines
        if not line.startswith("|t:|") and "Reseeded to" not in line
    )


class LocalShowdownRequestTest(unittest.TestCase):
    def test_showdown_seed_from_int_is_four_part_deterministic_seed(self) -> None:
        seed = showdown_seed_from_int(123)

        self.assertEqual(seed, showdown_seed_from_int(123))
        self.assertNotEqual(seed, showdown_seed_from_int(124))
        parts = seed.split(",")
        self.assertEqual(len(parts), 4)
        self.assertTrue(all(0 <= int(part) <= 65535 for part in parts))

    def test_start_players_payload_injects_only_overridden_packed_teams(self) -> None:
        payload = _start_players_payload(
            BattleStartOverride(player_teams={"p1": "Charizard||||Tackle|||||||", "p2": "Xatu||||Psychic|||||||"})
        )

        self.assertEqual(payload["p1"], {"name": "PokeZero p1", "team": "Charizard||||Tackle|||||||"})
        self.assertEqual(payload["p2"], {"name": "PokeZero p2", "team": "Xatu||||Psychic|||||||"})

    def test_battle_start_override_rejects_unknown_missing_empty_and_non_customgame_teams(self) -> None:
        with self.assertRaisesRegex(ValueError, "p1 or p2"):
            BattleStartOverride(player_teams={"p1": "Charizard||||Tackle|||||||", "p3": "Xatu||||Psychic|||||||"})
        with self.assertRaisesRegex(ValueError, "complete p1 and p2"):
            BattleStartOverride(player_teams={"p2": "Xatu||||Psychic|||||||"})
        with self.assertRaisesRegex(ValueError, "non-empty"):
            BattleStartOverride(player_teams={"p1": "Charizard||||Tackle|||||||", "p2": ""})
        with self.assertRaisesRegex(ValueError, "gen3customgame"):
            BattleStartOverride(
                player_teams={"p1": "Charizard||||Tackle|||||||", "p2": "Xatu||||Psychic|||||||"},
                format_id="gen3randombattle",
            )

    def test_requested_players_from_normal_and_force_switch_requests(self) -> None:
        requests = {
            "p1": request_payload("p1"),
            "p2": request_payload("p2", force_switch=True),
        }

        self.assertEqual(requested_players_from_requests(requests), ("p1", "p2"))

    def test_requested_players_ignores_wait_and_team_preview(self) -> None:
        requests = {
            "p1": request_payload("p1", wait=True),
            "p2": {"teamPreview": True, "side": {"id": "p2"}},
        }

        self.assertEqual(requested_players_from_requests(requests), ())

    def test_choice_translation_allows_moves_and_switches_for_normal_turn(self) -> None:
        replay = parse_showdown_replay(replay_lines_with_request(request_payload("p1")))
        state = normalize_for_player(replay, player_id="p1", configured_showdown_slot="p1", simulator_revision=None)

        self.assertEqual(showdown_choice_for_action(state, 0), "move 1")
        self.assertEqual(showdown_choice_for_action(state, 4), "switch 2")

    def test_choice_translation_blocks_trapped_switches(self) -> None:
        replay = parse_showdown_replay(replay_lines_with_request(request_payload("p1", trapped=True)))
        state = normalize_for_player(replay, player_id="p1", configured_showdown_slot="p1", simulator_revision=None)

        self.assertTrue(state.legal_action_mask[0])
        self.assertFalse(state.legal_action_mask[4])
        with self.assertRaisesRegex(ValueError, "not legal"):
            showdown_choice_for_action(state, 4)

    def test_choice_translation_reports_force_switch_request_kind_for_illegal_move(self) -> None:
        replay = parse_showdown_replay(replay_lines_with_request(request_payload("p1", force_switch=True)))
        state = normalize_for_player(replay, player_id="p1", configured_showdown_slot="p1", simulator_revision=None)

        self.assertEqual(state.request_kind, "force_switch")
        with self.assertRaisesRegex(
            ValueError,
            r"action_index 0 is not legal for the current request \(request_kind=force_switch\)\.",
        ):
            showdown_choice_for_action(state, 0)

    def test_choice_translation_blocks_maybe_trapped_switches(self) -> None:
        replay = parse_showdown_replay(replay_lines_with_request(request_payload("p1", maybe_trapped=True)))
        state = normalize_for_player(replay, player_id="p1", configured_showdown_slot="p1", simulator_revision=None)

        self.assertFalse(state.legal_action_mask[4])

    def test_choice_translation_rejects_all_disabled_moves(self) -> None:
        replay = parse_showdown_replay(replay_lines_with_request(request_payload("p1", disabled_moves=True)))
        state = normalize_for_player(replay, player_id="p1", configured_showdown_slot="p1", simulator_revision=None)

        self.assertFalse(state.legal_action_mask[0])
        self.assertFalse(state.legal_action_mask[1])
        with self.assertRaisesRegex(ValueError, "not legal"):
            showdown_choice_for_action(state, 0)

    def test_boundary_reader_ignores_choice_ack_and_stale_requests_until_ready(self) -> None:
        env = LocalShowdownEnv(LocalShowdownConfig(read_timeout_seconds=1.0))
        env._latest_requests = {
            "p1": request_payload("p1"),
            "p2": request_payload("p2"),
        }
        events = iter(
            [
                {"type": "choice_ack", "player": "p1", "choice": "move 1"},
                None,
                {"type": "ready", "requested": ["p1", "p2"]},
            ]
        )
        calls = []

        def read_event(*, timeout: float):
            calls.append(timeout)
            return next(events)

        env._read_event = read_event  # type: ignore[method-assign]

        env._read_until_boundary()

        self.assertEqual(len(calls), 3)

    def test_drain_threads_tolerate_closed_streams(self) -> None:
        stdout_stream = io.StringIO("first\n")
        stderr_stream = io.StringIO("warning\n")
        output_queue: queue.Queue[str | None] = queue.Queue()
        stdout_stream.close()
        stderr_stream.close()

        _drain_stdout(stdout_stream, output_queue)
        stderr_lines: list[str] = []
        _drain_stderr(stderr_stream, stderr_lines)

        self.assertIsNone(output_queue.get_nowait())
        self.assertEqual(stderr_lines, [])

    @staticmethod
    def _winner_slot_env(players: Mapping[str, str]) -> LocalShowdownEnv:
        env = object.__new__(LocalShowdownEnv)
        env._parser = SimpleNamespace(players=dict(players))
        env._sync_incremental_state = lambda: None  # type: ignore[method-assign]
        return env

    def test_winner_slot_resolves_distinct_usernames(self) -> None:
        # Reachable-path control: the default self-play username map resolves each
        # |win| to the right seat and never trips the defensive asserts.
        env = self._winner_slot_env({"p1": "PokeZero p1", "p2": "PokeZero p2"})
        self.assertEqual(env._winner_slot("PokeZero p2"), "p2")
        self.assertEqual(env._winner_slot("PokeZero p1"), "p1")

    def test_winner_slot_asserts_on_unmapped_winner_name(self) -> None:
        # An unmapped winner name would otherwise silently return None ->
        # downgrade a real win to a 0/0 draw target. It must fail loudly instead.
        env = self._winner_slot_env({"p1": "PokeZero p1", "p2": "PokeZero p2"})
        with self.assertRaisesRegex(AssertionError, "did not resolve to a player slot"):
            env._winner_slot("Nobody")

    def test_winner_slot_asserts_on_duplicate_usernames(self) -> None:
        # Two seats sharing a username would first-match every win to one slot —
        # the catastrophic silent mis-attribution the distinctness assert guards.
        env = self._winner_slot_env({"p1": "Twin", "p2": "Twin"})
        with self.assertRaisesRegex(AssertionError, "must be distinct"):
            env._winner_slot("Twin")


class BranchObservationTimingTest(unittest.TestCase):
    def test_state_normalization_substages_have_exact_timing_boundaries(self) -> None:
        from _showdown_root import APRIL_SHOWDOWN_REVISION

        env = object.__new__(LocalShowdownEnv)
        replay = object()
        state = object()
        belief_engine = object()
        env._parser = mock.Mock()
        env.config = SimpleNamespace(
            observation_spec=V2_1_REPLAY_OBSERVATION_SPEC,
            feature_masks=DEFAULT_OBSERVATION_FEATURE_MASKS,
        )
        env._observation_format_id = "gen3randombattle"
        env._belief_engine = belief_engine
        env._simulator_revision = APRIL_SHOWDOWN_REVISION
        env._root_puct_branch_observation_incremental_sync_seconds = 0.0
        env._root_puct_branch_observation_incremental_sync_count = 0
        env._root_puct_branch_observation_replay_snapshot_seconds = 0.0
        env._root_puct_branch_observation_replay_snapshot_count = 0
        env._root_puct_branch_observation_player_state_normalization_seconds = 0.0
        env._root_puct_branch_observation_player_state_normalization_count = 0
        env._root_puct_branch_observation_state_annotation_seconds = 0.0
        env._root_puct_branch_observation_state_annotation_count = 0

        def timed_sync() -> None:
            local_showdown_module.time.perf_counter()

        def timed_snapshot() -> object:
            local_showdown_module.time.perf_counter()
            return replay

        def timed_normalize(*args: object, **kwargs: object) -> object:
            local_showdown_module.time.perf_counter()
            return state

        def timed_tracker(_: str) -> None:
            local_showdown_module.time.perf_counter()
            return None

        env._sync_incremental_state = timed_sync  # type: ignore[method-assign]
        env._parser.snapshot.side_effect = timed_snapshot
        env._tier2_tracker_for = timed_tracker  # type: ignore[method-assign]
        env._investment_tracker_for = timed_tracker  # type: ignore[method-assign]

        with (
            mock.patch(
                "pokezero.local_showdown.time.perf_counter", side_effect=range(13)
            ),
            mock.patch("pokezero.local_showdown.normalize_for_player", side_effect=timed_normalize) as normalizer,
        ):
            self.assertIs(env._state_for_player("p1", root_puct_branch_observation=True), state)

        normalizer.assert_called_once_with(
            replay,
            player_id="p1",
            configured_showdown_slot="p1",
            format_id="gen3randombattle",
            belief_engine=belief_engine,
            include_turn_merged=False,
            simulator_revision=APRIL_SHOWDOWN_REVISION,
            switch_legality="execution",
        )
        self.assertEqual(env._root_puct_branch_observation_incremental_sync_seconds, 2.0)
        self.assertEqual(env._root_puct_branch_observation_replay_snapshot_seconds, 2.0)
        self.assertEqual(env._root_puct_branch_observation_player_state_normalization_seconds, 2.0)
        self.assertEqual(env._root_puct_branch_observation_state_annotation_seconds, 3.0)
        self.assertEqual(env._root_puct_branch_observation_incremental_sync_count, 1)
        self.assertEqual(env._root_puct_branch_observation_replay_snapshot_count, 1)
        self.assertEqual(env._root_puct_branch_observation_player_state_normalization_count, 1)
        self.assertEqual(env._root_puct_branch_observation_state_annotation_count, 1)


@unittest.skipIf(integration_config() is None, "requires node and built Pokemon Showdown checkout")
class LocalShowdownIntegrationTest(unittest.TestCase):
    def test_scenario_materialization_latches_active_hp_pp_and_can_step(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),
                        FixturePokemon(species="Rattata", ability="Run Away", moves=("Tackle", "Quick Attack")),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),
                        FixturePokemon(species="Pidgey", ability="Keen Eye", moves=("Gust", "Tackle")),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=71, start_override=start_override)
            initial = env.snapshot().bridge_snapshot["battle"]
            state = {"sides": {}}
            for side_index, side_id in enumerate(("p1", "p2")):
                rows = initial["sides"][side_index]["pokemon"]
                state["sides"][side_id] = {
                    "activeSlot": 1 if side_id == "p1" else 0,
                    "pokemon": [
                        {
                            "slot": slot,
                            "hp": pokemon["maxhp"] - (slot + 7),
                            "moves": [
                                {"id": move["id"], "pp": max(0, move["pp"] - slot - 1)}
                                for move in pokemon["moveSlots"]
                            ],
                        }
                        for slot, pokemon in enumerate(rows)
                    ],
                }

            event = env.materialize_scenario_state(scenario_state=state)
            self.assertEqual(event["state"]["sides"]["p1"]["pokemon"][0]["species"], "Rattata")
            self.assertEqual(event["state"]["sides"]["p1"]["pokemon"][0]["hp"], state["sides"]["p1"]["pokemon"][1]["hp"])
            self.assertEqual(
                event["state"]["sides"]["p1"]["pokemon"][0]["moves"][0]["pp"],
                state["sides"]["p1"]["pokemon"][1]["moves"][0]["pp"],
            )
            p1_state = env._state_for_player("p1")
            self.assertEqual(p1_state.self_active.species, "Rattata")
            self.assertEqual(
                p1_state.self_active.condition,
                f"{state['sides']['p1']['pokemon'][1]['hp']}/{initial['sides'][0]['pokemon'][1]['maxhp']}",
            )
            self.assertEqual(len(p1_state.opponent_team), 2)
            revealed_opponent = {pokemon.species: pokemon for pokemon in p1_state.opponent_team}
            self.assertEqual(set(revealed_opponent["Squirtle"].moves), {"watergun", "tackle"})
            self.assertEqual(revealed_opponent["Squirtle"].ability, "torrent")
            squirtle_belief = p1_state.belief_view.opponent_by_species()["squirtle"]
            self.assertEqual(
                dict(squirtle_belief.move_uses),
                {
                    move["id"]: initial["sides"][1]["pokemon"][0]["moveSlots"][index]["maxpp"] - move["pp"]
                    for index, move in enumerate(state["sides"]["p2"]["pokemon"][0]["moves"])
                },
            )
            self.assertFalse(p1_state.recent_events)
            self.assertEqual(env.requested_players(), ("p1", "p2"))

            post = env.snapshot().bridge_snapshot["battle"]
            self.assertEqual(post["sides"][0]["pokemon"][0]["hp"], state["sides"]["p1"]["pokemon"][1]["hp"])
            self.assertEqual(
                post["sides"][0]["pokemon"][0]["moveSlots"][0]["pp"],
                state["sides"]["p1"]["pokemon"][1]["moves"][0]["pp"],
            )
            result = env.step({"p1": 0, "p2": 0})
            self.assertIsNone(result.terminal)

    def test_scenario_materialization_rejects_invalid_hp_without_mutating_battle(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team((FixturePokemon(species="Charmander", moves=("Ember", "Tackle")),)),
                "p2": pack_team((FixturePokemon(species="Squirtle", moves=("Water Gun", "Tackle")),)),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=73, start_override=start_override)
            before = env.snapshot().bridge_snapshot["battle"]
            max_hp = before["sides"][0]["pokemon"][0]["maxhp"]
            state = {
                "sides": {
                    "p1": {
                        "activeSlot": 0,
                        "pokemon": [{"slot": 0, "hp": max_hp + 1, "moves": [{"id": "ember", "pp": 24}, {"id": "tackle", "pp": 56}]}],
                    },
                    "p2": {
                        "activeSlot": 0,
                        "pokemon": [{"slot": 0, "hp": before["sides"][1]["pokemon"][0]["maxhp"], "moves": [{"id": "watergun", "pp": 40}, {"id": "tackle", "pp": 56}]}],
                    },
                }
            }
            with self.assertRaisesRegex(LocalShowdownError, "invalid HP"):
                env.materialize_scenario_state(scenario_state=state)
            after = env.snapshot().bridge_snapshot["battle"]
            self.assertEqual(after["sides"][0]["pokemon"][0]["hp"], before["sides"][0]["pokemon"][0]["hp"])

    def test_scenario_materialization_restores_conditions_and_steps(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=79, start_override=start_override)
            before = env.snapshot().bridge_snapshot["battle"]
            p1 = before["sides"][0]["pokemon"][0]
            p2 = before["sides"][1]["pokemon"][0]
            state = {
                "turn": 12,
                "field": {"weather": "sandstorm", "turnsRemaining": 2, "permanent": False},
                "sides": {
                    "p1": {
                        "activeSlot": 0,
                        "sideConditions": {"spikes": 2, "reflect": 3},
                        "activeVolatiles": [
                            {"id": "substitute", "hp": p1["maxhp"] // 4},
                            {"id": "focusenergy"},
                        ],
                        "pokemon": [
                            {
                                "slot": 0,
                                "hp": p1["maxhp"],
                                "status": {
                                    "id": "par",
                                    "sleepTurnsRemaining": None,
                                    "toxicStage": None,
                                },
                                "moves": [{"id": move["id"], "pp": move["pp"]} for move in p1["moveSlots"]],
                            }
                        ],
                    },
                    "p2": {
                        "activeSlot": 0,
                        "sideConditions": {"lightscreen": 2},
                        "activeVolatiles": [
                            {"id": "confusion", "turnsRemaining": 2, "turnsElapsed": 1},
                            {"id": "leechseed"},
                        ],
                        "pokemon": [
                            {
                                "slot": 0,
                                "hp": p2["maxhp"],
                                "status": {
                                    "id": "tox",
                                    "sleepTurnsRemaining": None,
                                    "toxicStage": 3,
                                },
                                "moves": [{"id": move["id"], "pp": move["pp"]} for move in p2["moveSlots"]],
                            }
                        ],
                    },
                },
            }

            event = env.materialize_scenario_state(scenario_state=state)
            bridge = env.snapshot().bridge_snapshot["battle"]
            p1_state = env._state_for_player("p1")

            self.assertEqual(event["state"]["field"]["weather"], "sandstorm")
            self.assertEqual(bridge["field"]["weather"], "sandstorm")
            self.assertEqual(bridge["field"]["weatherState"]["duration"], 2)
            self.assertEqual(bridge["sides"][0]["sideConditions"]["spikes"]["layers"], 2)
            self.assertEqual(bridge["sides"][0]["sideConditions"]["reflect"]["duration"], 3)
            self.assertEqual(bridge["sides"][0]["pokemon"][0]["status"], "par")
            self.assertEqual(bridge["sides"][1]["pokemon"][0]["statusState"]["stage"], 3)
            self.assertEqual(bridge["sides"][0]["pokemon"][0]["volatiles"]["substitute"]["hp"], p1["maxhp"] // 4)
            self.assertEqual(bridge["sides"][1]["pokemon"][0]["volatiles"]["confusion"]["time"], 2)
            self.assertEqual(p1_state.weather, "sandstorm")
            self.assertEqual(p1_state.self_side_condition_counts["spikes"], 2)
            self.assertEqual(p1_state.self_timed_condition_turns["reflect"], 3)
            # Scenario toxicStage is Showdown's current count; the ordinary request-boundary
            # observation names the next residual multiplier.
            self.assertEqual(p1_state.opponent_toxic_stage, 4)
            self.assertTrue(env._parser.snapshot().toxic_stage_known["p2"])
            self.assertEqual(p1_state.opponent_confusion_elapsed, 1)
            self.assertIn("substitute", p1_state.self_active_volatiles)
            self.assertIn("leechseed", p1_state.opponent_active_volatiles)

            result = env.step({"p1": 1, "p2": 1})
            self.assertIsNone(result.terminal)

    def test_exact_100_hp_scenario_round_trips_toxic_stage_four(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                # Base HP 10, level 60, IV 31, EV 0 => exactly 100 max HP.
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Diglett",
                            ability="Arena Trap",
                            moves=("Protect",),
                            level=60,
                        ),
                    )
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Magikarp", ability="Swift Swim", moves=("Splash",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=83, start_override=start_override)
            before = env.snapshot().bridge_snapshot["battle"]
            p1 = before["sides"][0]["pokemon"][0]
            p2 = before["sides"][1]["pokemon"][0]
            self.assertEqual(p1["maxhp"], 100)
            state = {
                "turn": 9,
                "field": {"weather": "", "turnsRemaining": 0, "permanent": False},
                "sides": {
                    "p1": {
                        "activeSlot": 0,
                        "sideConditions": {},
                        "activeVolatiles": [],
                        "pokemon": [
                            {
                                "slot": 0,
                                "hp": 100,
                                "status": {
                                    "id": "tox",
                                    "sleepTurnsRemaining": None,
                                    "toxicStage": 4,
                                },
                                "moves": [
                                    {"id": move["id"], "pp": move["pp"]}
                                    for move in p1["moveSlots"]
                                ],
                            }
                        ],
                    },
                    "p2": {
                        "activeSlot": 0,
                        "sideConditions": {},
                        "activeVolatiles": [],
                        "pokemon": [
                            {
                                "slot": 0,
                                "hp": p2["maxhp"],
                                "status": {
                                    "id": "",
                                    "sleepTurnsRemaining": None,
                                    "toxicStage": None,
                                },
                                "moves": [
                                    {"id": move["id"], "pp": move["pp"]}
                                    for move in p2["moveSlots"]
                                ],
                            }
                        ],
                    },
                },
            }

            env.materialize_scenario_state(scenario_state=state)
            bridge = env.snapshot().bridge_snapshot["battle"]
            replay = env._parser.snapshot()
            materialization = env.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)

            self.assertEqual(bridge["sides"][0]["pokemon"][0]["statusState"]["stage"], 4)
            self.assertEqual(replay.toxic_stage["p1"], 5)
            self.assertTrue(replay.toxic_stage_known["p1"])
            self.assertEqual(payload["sides"]["p1"]["toxicStage"], 4)

            env.step({"p1": 0, "p2": 0})
            after = env.snapshot().bridge_snapshot["battle"]
            next_replay = env._parser.snapshot()
            next_payload = _public_materialization_payload(
                env.public_materialization_state("p1")
            )

            self.assertEqual(after["sides"][0]["pokemon"][0]["hp"], 70)
            self.assertEqual(after["sides"][0]["pokemon"][0]["statusState"]["stage"], 5)
            self.assertEqual(next_replay.toxic_stage["p1"], 6)
            self.assertEqual(next_payload["sides"]["p1"]["toxicStage"], 5)

            # Showdown caps Toxic at stage 15. The parser keeps an internal 16 sentinel at an
            # ordinary request; world materialization converts it to the engine's pre-tick 14.
            state["sides"]["p1"]["pokemon"][0]["status"]["toxicStage"] = 15
            env.materialize_scenario_state(scenario_state=state)
            capped_replay = env._parser.snapshot()
            capped_payload = _public_materialization_payload(
                env.public_materialization_state("p1")
            )
            self.assertEqual(capped_replay.toxic_stage["p1"], 16)
            self.assertEqual(capped_payload["sides"]["p1"]["toxicStage"], 14)

    def test_reset_with_start_override_runs_custom_game_with_injected_teams(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    # Withdraw stays private: p2 never selects it before p1 snapshots the public
                    # branch point below.
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Withdraw")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=7, start_override=start_override)
            self.assertEqual(env.requested_players(), ("p1", "p2"))
            env.step({"p1": 0, "p2": 0})
            lines = env.protocol_lines

        self.assertTrue(any(line.startswith("|switch|p1a: Charmander|") for line in lines))
        self.assertTrue(any(line.startswith("|switch|p2a: Squirtle|") for line in lines))
        self.assertIn("|move|p1a: Charmander|Ember|p2a: Squirtle", lines)
        self.assertIn("|move|p2a: Squirtle|Water Gun|p1a: Charmander", lines)
        self.assertFalse(any(line.startswith("|error|") for line in lines))

    def test_public_materialization_constructs_a_fresh_sampled_branch_point(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Charmander",
                            ability="Blaze",
                            moves=("Ember", "Tackle"),
                            gender="M",
                        ),
                    )
                ),
                "p2": pack_team(
                    # Withdraw is never selected in the source battle, so it
                    # must remain absent from p1's public materialization.
                    (
                        FixturePokemon(
                            species="Squirtle",
                            ability="Torrent",
                            moves=("Water Gun", "Withdraw"),
                            gender="F",
                        ),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")

            # P-1: the live hidden-information battle must never send a Node
            # snapshot across the bridge. Audit the wire seam itself so this
            # remains true even if a later refactor bypasses request-event
            # helpers while extracting public state.
            source_commands: list[Mapping[str, Any]] = []
            original_send_command = source._send_command

            def record_source_command(payload: Mapping[str, Any]) -> None:
                source_commands.append(dict(payload))
                original_send_command(payload)

            with mock.patch.object(source, "_send_command", side_effect=record_source_command):
                materialization = source.public_materialization_state("p1")

            self.assertEqual(materialization.replay.requests, {})
            self.assertEqual(materialization.self_request["side"]["id"], "p1")
            self.assertFalse(hasattr(materialization, "bridge_snapshot"))
            self.assertEqual(
                source_commands,
                [],
                "public materialization must remain a bridge-free capture of the live battle",
            )
            materialization_payload = _public_materialization_payload(materialization)
            self.assertIn(", M", materialization_payload["sides"]["p1"]["pokemon"][0]["details"])
            self.assertIn(", F", materialization_payload["sides"]["p2"]["pokemon"][0]["details"])
            public_payload = json.dumps(materialization_payload, sort_keys=True)
            self.assertNotIn("withdraw", public_payload.lower())

            exact_replay = replace(
                materialization.replay,
                volatiles={**materialization.replay.volatiles, "p2": ("substitute",)},
                substitute_health_state={
                    **materialization.replay.substitute_health_state,
                    "p2": "exact",
                },
                substitute_depletion={
                    **materialization.replay.substitute_depletion,
                    "p2": 50,
                },
            )
            exact_payload = _public_materialization_payload(
                replace(materialization, replay=exact_replay)
            )
            self.assertEqual(exact_payload["sides"]["p2"]["substituteHealthState"], "exact")
            self.assertEqual(exact_payload["sides"]["p2"]["substituteDepletion"], 50)
            self.assertNotIn("substituteHealth", exact_payload["sides"]["p2"])

            # A separate belief-sampled search world may retain a bridge
            # snapshot. This test invokes it only after direct materialization;
            # the companion live-environment test covers the start-override
            # permission gate that rejects snapshots for ordinary live games.
            search_commands: list[Mapping[str, Any]] = []
            original_search_send_command = search_env._send_command

            def record_search_command(payload: Mapping[str, Any]) -> None:
                search_commands.append(dict(payload))
                original_search_send_command(payload)

            with mock.patch.object(search_env, "_send_command", side_effect=record_search_command):
                search_env.materialize_public_world(
                    state=materialization,
                    start_override=start_override,
                    seed=7,
                )
                snapshot = search_env.snapshot_for_search()
                search_env.restore_search_snapshot(snapshot)
                self.assertTrue(search_env.release_search_snapshot(snapshot))
                actual = search_env.observe("p1")
                branch = search_env.step({"p1": 1, "p2": 1})

            self.assertIn("snapshot_search", {command.get("type") for command in search_commands})

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(branch.requested_players, ("p1", "p2"))

    def test_public_materialization_preserves_benched_opponent_rest_after_sleep_talk(self) -> None:
        """Pin the archived C16 seed through the real opponent public-row path.

        At this boundary p1's Entei has used Rest, one Sleep Talk turn, then switched out
        asleep. p2 therefore sees it only through ``public_revealed["p1"]``. Before this
        repair the parser had retired the Rest provenance at Sleep Talk, so this exact row
        reached world construction as generic sleep despite remaining publicly observable.
        """

        config = integration_config()
        assert config is not None
        seed = 2_000_281
        rng = random.Random(seed ^ 0x5EED)
        with LocalShowdownEnv(config) as env:
            env.reset(seed=seed, format_id="gen3randombattle")
            # Step 93 is Entei's Sleep Talk; step 94 switches it to the bench. The action
            # sampler matches the archived transition-differential harness exactly.
            for _ in range(94):
                actions = {}
                for player in env.requested_players():
                    legal = [index for index, allowed in enumerate(env.legal_actions(player)) if allowed]
                    self.assertTrue(legal)
                    actions[player] = rng.choice(legal)
                env.step(actions)

            materialization = env.public_materialization_state("p2")
            public_entei = next(
                pokemon
                for pokemon in materialization.replay.public_revealed["p1"]
                if pokemon.species == "Entei"
            )
            payload = _public_materialization_payload(materialization)

        # The SELF side of a p2-seated payload must carry request-known moves.
        # `_request_materialization_rows` keys `self_move_states` by
        # `_request_pokemon_identity(raw_row)`, so an identity/key mismatch would leave
        # these rows empty even with a fully populated `self_move_states` -- and empty
        # rows mean `known_pp` is empty in `engine_world._move_specs`, which means p2's
        # own team gets built with FULL PP silently. That is the one hop between the
        # builder and the consumer that neither of this campaign's seat tests covered.
        self_rows = payload["sides"]["p2"]["pokemon"]
        self.assertTrue(self_rows, payload["sides"]["p2"])
        self.assertTrue(
            any(row.get("moves") for row in self_rows),
            f"p2-seated payload carries NO request-known moves on its own side: {self_rows}",
        )

        self.assertEqual(public_entei.condition.split()[-1], "slp")
        self.assertFalse(public_entei.active)
        row = next(
            row for row in payload["sides"]["p1"]["pokemon"] if row.get("species") == "Entei"
        )
        self.assertFalse(row["active"])
        # Preserve the raw public attempt and its one-unit skippedTime refund separately.
        # The constructed world then applies the sampled ability's decrement multiplier.
        self.assertEqual(row["restSleepAttempts"], 1)
        self.assertEqual(row["restSleepSkippedTime"], 1)

    def test_public_materialization_preserves_a_switched_active_pokemon(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),
                        FixturePokemon(species="Charmeleon", ability="Blaze", moves=("Ember", "Tackle")),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),
                        FixturePokemon(species="Wartortle", ability="Torrent", moves=("Water Gun", "Tackle")),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 4, "p2": 0})  # p1 switches to Charmeleon.
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            branch = search_env.step({"p1": 0, "p2": 0})

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(branch.requested_players, ("p1", "p2"))

    def test_public_materialization_preserves_pending_wish(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Jirachi", ability="Serene Grace", moves=("Wish", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Tackle",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=29, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Jirachi uses Wish.
            materialization = source.public_materialization_state("p1")
            expected = source.step({"p1": 1, "p2": 0})

            self.assertEqual(materialization.replay.wish_set_turns, {"p1": 1})

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=29,
            )
            actual = search_env.step({"p1": 1, "p2": 0})

        self.assertEqual(
            actual.observations["p1"].metadata["self_team"][0]["condition"],
            expected.observations["p1"].metadata["self_team"][0]["condition"],
        )

    def test_public_materialization_preserves_leech_seed_residual(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Bulbasaur", ability="Overgrow", moves=("Leech Seed", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Splash", "Tackle")),)
                ),
            }
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=39, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Bulbasaur seeds Squirtle.
            materialization = source.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)
            self.assertEqual(materialization.replay.leech_seed_source_sides, {"p2": "p1"})
            self.assertEqual(payload["leechSeedSourceSides"], {"p2": "p1"})

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=39,
            )
            # Materialization starts a fresh simulator, so align post-boundary randomness before
            # comparing the next damage-plus-residual transition.
            source.reseed_simulator_rng(919)
            search_env.reseed_simulator_rng(919)
            source.step({"p1": 1, "p2": 0})
            search_env.step({"p1": 1, "p2": 0})
            source_hp = _active_hp_from_snapshot(source.snapshot(), "p2")
            search_hp = _active_hp_from_snapshot(search_env.snapshot(), "p2")

        self.assertEqual(search_hp, source_hp)

    def test_public_materialization_omits_expired_full_hp_wish(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Jirachi", ability="Serene Grace", moves=("Wish", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Splash",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source:
            source.reset_with_start_override(seed=31, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Jirachi uses Wish while at full HP.
            source.step({"p1": 1, "p2": 0})  # The landing does not emit a heal event.
            materialization = source.public_materialization_state("p1")

        # The protocol fold intentionally preserves the set turn for observation history, but
        # direct construction must not recreate a Wish that has already expired.
        self.assertEqual(materialization.replay.wish_set_turns, {"p1": 1})
        self.assertEqual(_public_materialization_payload(materialization)["wishSetTurns"], {})

    def test_public_materialization_preserves_wish_through_double_force_switch(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Jirachi", ability="Serene Grace", moves=("Wish", "Tackle")),
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Tackle",)),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(species="Snorlax", ability="Immunity", moves=("Explosion",)),
                        FixturePokemon(species="Magikarp", ability="Swift Swim", moves=("Splash",)),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=35, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Wish is set before Snorlax's Explosion.
            materialization = source.public_materialization_state("p1")

            self.assertTrue(materialization.self_request["forceSwitch"][0])
            self.assertTrue(source._latest_requests["p2"]["forceSwitch"][0])
            self.assertEqual(_public_materialization_payload(materialization)["wishSetTurns"], {"p1": 1})
            expected_boundary = source.observe("p1")
            trajectory = BattleTrajectory(battle_id="double-force-switch", format_id="gen3randombattle", seed=35)
            prepared = prepare_direct_materialization_prefix(
                env=search_env,
                trajectory=trajectory,
                player_id="p1",
                prefix_decision_round_count=0,
                start_override=start_override,
                public_materialization_state=materialization,
                expected_current_observation=expected_boundary,
            )
            self.assertIsNotNone(prepared)
            assert prepared is not None
            self.assertTrue(search_env.legal_actions("p2")[4])
            expected = source.step({"p1": 4, "p2": 4})
            search = puct_branch_search(
                env=search_env,
                trajectory=trajectory,
                player_id="p1",
                prefix_decision_round_count=0,
                legal_action_mask=expected_boundary.legal_action_mask,
                opponent_actions={"p2": 4},
                value_fn=lambda _history: 0.0,
                action_priors=tuple(1.0 if index == 4 else 0.0 for index in range(9)),
                cpuct=1.0,
                root_visit_budget=1,
                start_override=start_override,
                expected_current_observation=expected_boundary,
                prepared_prefix=prepared,
            )
            release_prepared_replay_prefix(search_env, prepared)
            actual = search.candidates[0].value_candidate.branch.step_result

        self.assertEqual(
            actual.observations["p1"].metadata["self_active"]["condition"],
            expected.observations["p1"].metadata["self_active"]["condition"],
        )
        self.assertEqual(tuple(candidate.action_index for candidate in search.candidates), (4,))

    def test_public_materialization_preserves_three_member_actor_request_order(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),
                        FixturePokemon(species="Charmeleon", ability="Blaze", moves=("Ember", "Tackle")),
                        FixturePokemon(species="Charizard", ability="Blaze", moves=("Ember", "Tackle")),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),
                        FixturePokemon(species="Wartortle", ability="Torrent", moves=("Water Gun", "Tackle")),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 5, "p2": 0})  # p1 switches to the third team member.
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")
            expected_branch = source.step({"p1": 4, "p2": 0})

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            self.assertEqual(search_env._latest_requests["p1"], materialization.self_request)
            branch = search_env.step({"p1": 4, "p2": 0})

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(
            branch.observations["p1"].categorical_ids,
            expected_branch.observations["p1"].categorical_ids,
        )
        self.assertEqual(
            branch.observations["p1"].legal_action_mask,
            expected_branch.observations["p1"].legal_action_mask,
        )

    def test_public_materialization_preserves_actor_known_pp_after_switching_out(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),
                        FixturePokemon(species="Charmeleon", ability="Blaze", moves=("Ember", "Tackle")),
                    )
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Tackle",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Charmander uses Ember.
            expected_pp = source._latest_requests["p1"]["active"][0]["moves"][0]["pp"]
            source.step({"p1": 4, "p2": 0})  # Charmander switches out.
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")

            self.assertIn("charmander", materialization.self_move_states)
            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            search_env.step({"p1": 4, "p2": 0})  # Switch back to Charmander.
            actual_pp = search_env._latest_requests["p1"]["active"][0]["moves"][0]["pp"]

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual_pp, expected_pp)

    def test_public_materialization_preserves_actor_known_trapped_constraint(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Tackle",)),
                        FixturePokemon(species="Charmeleon", ability="Blaze", moves=("Tackle",)),
                    )
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Diglett", ability="Arena Trap", moves=("Tackle",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")
            self.assertTrue(materialization.self_request["active"][0]["maybeTrapped"])

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")

        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(actual.numeric_features, expected.numeric_features)

    def test_public_materialization_preserves_force_switch_boundary(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Magikarp", ability="Swift Swim", moves=("Tackle",), level=5),
                        FixturePokemon(species="Charmeleon", ability="Blaze", moves=("Tackle",)),
                    )
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Mewtwo", ability="Pressure", moves=("Psychic",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")
            self.assertTrue(materialization.self_request["forceSwitch"][0])
            expected_branch = source.step({"p1": 4})

            trajectory = BattleTrajectory(battle_id="force-switch", format_id="gen3randombattle", seed=7)
            prepared = prepare_direct_materialization_prefix(
                env=search_env,
                trajectory=trajectory,
                player_id="p1",
                prefix_decision_round_count=0,
                start_override=start_override,
                public_materialization_state=materialization,
                expected_current_observation=expected,
            )
            self.assertIsNotNone(prepared)
            assert prepared is not None
            actual = search_env.observe("p1")
            search = puct_branch_search(
                env=search_env,
                trajectory=trajectory,
                player_id="p1",
                prefix_decision_round_count=0,
                legal_action_mask=expected.legal_action_mask,
                opponent_actions={},
                value_fn=lambda _history: 0.0,
                action_priors=tuple(1.0 if index == 4 else 0.0 for index in range(9)),
                cpuct=1.0,
                root_visit_budget=1,
                start_override=start_override,
                expected_current_observation=expected,
                prepared_prefix=prepared,
            )
            release_prepared_replay_prefix(search_env, prepared)

        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(search.total_visits, 1)
        self.assertEqual(tuple(candidate.action_index for candidate in search.candidates), (4,))
        self.assertEqual(
            search.candidates[0].value_candidate.branch.step_result.observations["p1"].categorical_ids,
            expected_branch.observations["p1"].categorical_ids,
        )
        self.assertEqual(
            search.candidates[0].value_candidate.branch.step_result.observations["p1"].numeric_features,
            expected_branch.observations["p1"].numeric_features,
        )

    def test_public_materialization_preserves_spikes_layers(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Skarmory", ability="Keen Eye", moves=("Spikes", "Tackle")),)
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(species="Squirtle", ability="Torrent", moves=("Tackle",)),
                        FixturePokemon(species="Wartortle", ability="Torrent", moves=("Tackle",)),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")
            expected_branch = source.step({"p1": 0, "p2": 4})

            self.assertEqual(materialization.replay.side_condition_counts["p2"], {"spikes": 1})

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            branch = search_env.step({"p1": 0, "p2": 4})

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(
            branch.observations["p1"].categorical_ids,
            expected_branch.observations["p1"].categorical_ids,
        )
        self.assertEqual(
            branch.observations["p1"].numeric_features,
            expected_branch.observations["p1"].numeric_features,
        )

    def test_public_materialization_preserves_move_weather(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Ludicolo", ability="Swift Swim", moves=("Rain Dance", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Tackle",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")

            self.assertEqual(materialization.replay.weather, "raindance")
            self.assertEqual(materialization.replay.weather_set_turn, 1)

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            for _ in range(4):
                search_env.step({"p1": 0, "p2": 0})
            final_materialization = search_env.public_materialization_state("p1")

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertIsNone(final_materialization.replay.weather)

    def test_public_materialization_preserves_permanent_ability_weather(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Tyranitar", ability="Sand Stream", moves=("Protect",)),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Protect",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")

            self.assertEqual(materialization.replay.weather, "sandstorm")
            self.assertTrue(materialization.replay.weather_from_ability)

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            for _ in range(4):
                search_env.step({"p1": 0, "p2": 0})
            final_materialization = search_env.public_materialization_state("p1")

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(final_materialization.replay.weather, "sandstorm")

    def test_public_materialization_preserves_reflect_duration(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Slowbro", ability="Oblivious", moves=("Reflect", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Tackle",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")

            self.assertEqual(materialization.replay.side_condition_counts["p1"], {"reflect": 1})
            self.assertEqual(materialization.replay.side_condition_set_turns["p1"], {"reflect": 1})

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=7,
            )
            actual = search_env.observe("p1")
            for _ in range(4):
                search_env.step({"p1": 0, "p2": 0})
            final_materialization = search_env.public_materialization_state("p1")

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertNotIn("reflect", final_materialization.replay.side_condition_counts["p1"])

    def test_public_materialization_preserves_toxic_residual_stage(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Bulbasaur", ability="Overgrow", moves=("Toxic", "Protect")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Harden",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=31, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Bulbasaur badly poisons Squirtle.
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")
            # Non-damaging choices isolate the deterministic toxic residual from future move RNG.
            expected_branch = source.step({"p1": 1, "p2": 0})

            self.assertEqual(materialization.replay.toxic_stage["p2"], 2)
            payload = _public_materialization_payload(materialization)
            self.assertEqual(payload["sides"]["p2"]["toxicStage"], 1)

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=31,
            )
            actual = search_env.observe("p1")
            branch = search_env.step({"p1": 1, "p2": 0})

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(branch.observations["p1"].categorical_ids, expected_branch.observations["p1"].categorical_ids)
        self.assertEqual(branch.observations["p1"].numeric_features, expected_branch.observations["p1"].numeric_features)

    def test_public_materialization_rejects_unknown_toxic_stage_after_resume(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Bulbasaur", ability="Overgrow", moves=("Toxic", "Protect")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Harden",)),)
                ),
            },
        )
        with LocalShowdownEnv(config) as source:
            source.reset_with_start_override(seed=37, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = source.public_materialization_state("p1")

        unknown_replay = replace(
            materialization.replay,
            toxic_stage={**materialization.replay.toxic_stage, "p2": 0},
            toxic_stage_known={**materialization.replay.toxic_stage_known, "p2": False},
        )
        unknown = replace(materialization, replay=unknown_replay)
        payload = _public_materialization_payload(unknown)
        self.assertIsNone(payload["sides"]["p2"]["toxicStage"])
        self.assertIn("toxic-stage-unknown", payload["sides"]["p2"]["materializationBlockers"])

        with LocalShowdownEnv(config) as search_env:
            with self.assertRaisesRegex(LocalShowdownError, "toxic-stage-unknown"):
                search_env.materialize_public_world(
                    state=unknown,
                    start_override=start_override,
                    seed=37,
                )

    def test_public_materialization_preserves_static_public_volatiles(self) -> None:
        config = integration_config()
        assert config is not None
        cases = (
            ("Charmander", "Blaze", "Focus Energy", "focusenergy"),
            ("Shuckle", "Sturdy", "Ingrain", "ingrain"),
            ("Mudkip", "Torrent", "Mud Sport", "mudsport"),
            ("Poliwag", "Water Absorb", "Water Sport", "watersport"),
        )

        for species, ability, setup_move, volatile in cases:
            with self.subTest(volatile=volatile):
                start_override = BattleStartOverride(
                    player_teams={
                        "p1": pack_team(
                            (FixturePokemon(
                                species=species,
                                ability=ability,
                                moves=(setup_move, "Protect"),
                            ),)
                        ),
                        "p2": pack_team(
                            (FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)
                        ),
                    },
                )
                with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
                    source.reset_with_start_override(seed=37, start_override=start_override)
                    source.step({"p1": 0, "p2": 0})
                    expected = source.observe("p1")
                    materialization = source.public_materialization_state("p1")
                    expected_branch = source.step({"p1": 1, "p2": 0})

                    self.assertIn(volatile, materialization.replay.volatiles["p1"])

                    search_env.materialize_public_world(
                        state=materialization,
                        start_override=start_override,
                        seed=37,
                    )
                    actual = search_env.observe("p1")
                    branch = search_env.step({"p1": 1, "p2": 0})

                self.assertEqual(actual.categorical_ids, expected.categorical_ids)
                self.assertEqual(actual.numeric_features, expected.numeric_features)
                self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
                self.assertEqual(
                    branch.observations["p1"].categorical_ids,
                    expected_branch.observations["p1"].categorical_ids,
                )
                self.assertEqual(
                    branch.observations["p1"].numeric_features,
                    expected_branch.observations["p1"].numeric_features,
                )

    def test_public_materialization_preserves_confirmed_trick_items(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Furret",
                            ability="Keen Eye",
                            item="Choice Band",
                            moves=("Trick", "Tackle"),
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Alakazam",
                            ability="Synchronize",
                            item="Petaya Berry",
                            moves=("Harden", "Tackle"),
                        ),
                    )
                ),
            },
        )

        with (
            LocalShowdownEnv(config) as source,
            LocalShowdownEnv(config) as with_current_item,
            LocalShowdownEnv(config) as without_current_item,
        ):
            source.reset_with_start_override(seed=211, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Trick swaps Choice Band and Petaya Berry.
            materialization = source.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)

            self.assertEqual(payload["sides"]["p1"]["pokemon"][0]["currentItem"], "Petaya Berry")
            self.assertEqual(payload["sides"]["p2"]["pokemon"][0]["currentItem"], "Choice Band")
            source_items = {
                player: _active_item_state_from_snapshot(source.snapshot(), player)
                for player in ("p1", "p2")
            }

            with_current_item.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=211,
            )

            original_payload = local_showdown_module._public_materialization_payload

            def without_override_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
                stale_payload = original_payload(*args, **kwargs)
                for side in stale_payload["sides"].values():
                    for row in side["pokemon"]:
                        row.pop("currentItem", None)
                return stale_payload

            # Paired A/B: removing the protocol-confirmed override recreates the original
            # sampled items, while the production payload must match the live source exactly.
            with mock.patch.object(
                local_showdown_module,
                "_public_materialization_payload",
                side_effect=without_override_payload,
            ):
                without_current_item.materialize_public_world(
                    state=materialization,
                    start_override=start_override,
                    seed=211,
                )

            restored_items = {
                player: _active_item_state_from_snapshot(with_current_item.snapshot(), player)
                for player in ("p1", "p2")
            }
            stale_items = {
                player: _active_item_state_from_snapshot(without_current_item.snapshot(), player)
                for player in ("p1", "p2")
            }
            self.assertEqual(restored_items, source_items)
            self.assertNotEqual(stale_items, source_items)
            self.assertEqual(restored_items["p1"], ("petayaberry", "Choice Band"))
            self.assertEqual(restored_items["p2"], ("choiceband", "Petaya Berry"))

            source.reseed_simulator_rng(911)
            with_current_item.reseed_simulator_rng(911)
            without_current_item.reseed_simulator_rng(911)
            source.step({"p1": 1, "p2": 0})
            with_current_item.step({"p1": 1, "p2": 0})
            without_current_item.step({"p1": 1, "p2": 0})
            source_hp = _active_hp_from_snapshot(source.snapshot(), "p2")
            restored_hp = _active_hp_from_snapshot(with_current_item.snapshot(), "p2")
            stale_hp = _active_hp_from_snapshot(without_current_item.snapshot(), "p2")

        self.assertEqual(restored_hp, source_hp)
        self.assertLess(stale_hp, source_hp)

    def test_public_materialization_fails_closed_for_public_item_removal(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Sneasel",
                            ability="Keen Eye",
                            moves=("Knock Off", "Tackle"),
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Alakazam",
                            ability="Synchronize",
                            item="Leftovers",
                            moves=("Harden",),
                        ),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=223, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = source.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)

            self.assertIn(
                "item-state-removed:Alakazam",
                payload["sides"]["p2"]["materializationBlockers"],
            )
            with self.assertRaisesRegex(LocalShowdownError, "item-state-removed:Alakazam"):
                search_env.materialize_public_world(
                    state=materialization,
                    start_override=start_override,
                    seed=223,
                )

    def test_public_materialization_fails_closed_for_unconfirmed_item_mutation(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Sneasel",
                            ability="Keen Eye",
                            moves=("Thief", "Tackle"),
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Alakazam",
                            ability="Synchronize",
                            item="Leftovers",
                            moves=("Harden",),
                        ),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=227, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = source.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)

            self.assertIn(
                "item-state-unconfirmed:Sneasel",
                payload["sides"]["p1"]["materializationBlockers"],
            )
            self.assertIn(
                "item-state-unconfirmed:Alakazam",
                payload["sides"]["p2"]["materializationBlockers"],
            )
            with self.assertRaisesRegex(LocalShowdownError, "item-state-unconfirmed:Sneasel"):
                search_env.materialize_public_world(
                    state=materialization,
                    start_override=start_override,
                    seed=227,
                )

    def test_public_materialization_fails_closed_for_volatile_without_complete_public_state(self) -> None:
        """A volatile whose state really is NOT public must still refuse.

        Retargeted from Substitute to Confusion. Substitute was never an instance of this
        test's own premise: `_public_materialization_payload` has always shipped
        `substituteHealthState`, and `full` means `floor(maxhp / 4)` exactly. Confusion is
        the honest case -- its remaining turn count is private simulator RNG, so no public
        prefix can supply it, and the refusal is a real information limit rather than an
        unread payload key.
        """

        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Pikachu", ability="Static", moves=("Harden",)),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Gastly", ability="Levitate", moves=("Confuse Ray",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = source.public_materialization_state("p1")

            self.assertIn("confusion", materialization.replay.volatiles["p1"])
            with self.assertRaisesRegex(LocalShowdownError, "volatile effect confusion"):
                search_env.materialize_public_world(
                    state=materialization,
                    start_override=start_override,
                    seed=41,
                )

    # --- Public Substitute reconstruction ------------------------------------------------
    #
    # The direct bridge lane refused EVERY decision with a Substitute up, while the crate
    # lane (`engine_world.py:1415-1598`) built one from the same three payload keys. Measured
    # reach at the time this landed: 289 of 1682 gen3 randbat variants (17.18%) carry
    # Substitute across 75 of 220 species, and over 200 real battles / 15,370 decisions, 556
    # decisions had a Substitute up -- 508 of those slot-observations `full` and 52
    # `unknown`, so 90.7% were exactly derivable and needed no guess at all.

    def _substitute_materialization_state(self, source: LocalShowdownEnv) -> Any:
        materialization = source.public_materialization_state("p1")
        self.assertIn("substitute", materialization.replay.volatiles["p1"])
        self.assertEqual(materialization.replay.substitute_health_state["p1"], "full")
        payload = _public_materialization_payload(materialization)
        # The producer declares NO blocker here: it considers this state reconstructable.
        self.assertEqual(payload["sides"]["p1"]["materializationBlockers"], [])
        self.assertEqual(payload["sides"]["p1"]["substituteHealthState"], "full")
        return materialization

    @staticmethod
    def _substitute_start_override() -> BattleStartOverride:
        return BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Pikachu", ability="Static", moves=("Substitute",)),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)
                ),
            },
        )

    def test_public_materialization_restores_a_full_substitute_at_public_hp(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = self._substitute_start_override()

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = self._substitute_materialization_state(source)

            search_env.materialize_public_world(
                state=materialization, start_override=start_override, seed=41
            )
            snapshot = search_env.snapshot()
            substitute = _active_substitute_from_snapshot(snapshot, "p1")
            self.assertIsNotNone(substitute)
            assert substitute is not None
            maxhp = _active_maxhp_from_snapshot(snapshot, "p1")
            # gen 3 fixes a fresh Substitute at floor(maxhp / 4) -- Showdown's own
            # `substitute.condition.onStart`. Scaled to the SAMPLED world's max HP, which is
            # what `engine_world` documents too: not replay-scale remaining HP.
            self.assertEqual(substitute["hp"], maxhp // 4)
            self.assertGreater(substitute["hp"], 0)
            # Same serialized shape the already-validated scenario path builds.
            self.assertEqual(substitute["id"], "substitute")
            self.assertEqual(substitute["target"], "[Pokemon:p1a]")
            # The source's own Substitute must agree, or the two lanes disagree on one fact.
            self.assertEqual(
                _active_substitute_from_snapshot(source.snapshot(), "p1")["hp"],
                substitute["hp"],
            )

    def test_materialized_substitute_absorbs_damage_in_the_sampled_world(self) -> None:
        """Present-but-inert is the silently-wrong-world case, so require the sim to use it."""

        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Snorlax", ability="Immunity", moves=("Substitute",)),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Ditto", ability="Limber", moves=("Tackle",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=53, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = source.public_materialization_state("p1")
            self.assertIn("substitute", materialization.replay.volatiles["p1"])

            search_env.materialize_public_world(
                state=materialization, start_override=start_override, seed=53
            )
            before_hp = _active_hp_from_snapshot(search_env.snapshot(), "p1")
            before_sub = _active_substitute_from_snapshot(search_env.snapshot(), "p1")
            assert before_sub is not None
            search_env.step({"p1": 0, "p2": 0})
            after = search_env.snapshot()
            after_sub = _active_substitute_from_snapshot(after, "p1")

            # Tackle hit a Substitute: the holder's own HP is untouched and the Substitute
            # either lost HP or broke. Without a real `hp` field Showdown would take the
            # damage on the Pokemon instead.
            self.assertEqual(_active_hp_from_snapshot(after, "p1"), before_hp)
            self.assertTrue(
                after_sub is None or after_sub["hp"] < before_sub["hp"],
                f"Substitute neither absorbed nor broke: {before_sub} -> {after_sub}",
            )

    def test_public_materialization_fails_closed_and_counted_for_unknown_substitute_health(
        self,
    ) -> None:
        """The genuine information limit: refuse, but under a COUNTED, registered name.

        `unknown` means a non-breaking hit landed whose damage the public record never
        stated. `engine_world` samples that from `[1, initial - minDepletion]` because it is
        handed an rng and each world owns its hypothesis; `materialize` is a deterministic
        reconstruction with no rng, so sampling here would invent one unowned number and
        publish it as public state. The refusal stays -- what changes is that it is now
        nameable instead of landing in the `materializer_error` catch-all.
        """

        config = integration_config()
        assert config is not None
        start_override = self._substitute_start_override()

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = _with_substitute_provenance(
                self._substitute_materialization_state(source),
                player="p1",
                state="unknown",
                depletion=None,
                min_depletion=7,
            )

            with self.assertRaises(LocalShowdownError) as caught:
                search_env.materialize_public_world(
                    state=materialization, start_override=start_override, seed=41
                )

            category = root_puct_direct_materialization_rejection_category(caught.exception)
            self.assertEqual(category, "substitute_health_unknown")
            # A named category that the telemetry sanitizer drops is worth nothing -- an
            # unregistered key is discarded silently, which reads exactly like no refusal.
            self.assertEqual(
                sanitize_root_puct_direct_materialization_rejection_categories({category: 3}),
                {category: 3},
            )
            # ...and it must no longer be the catch-all it used to be filed under.
            self.assertNotEqual(category, "materializer_error")

    def test_public_materialization_refuses_substitute_provenance_stricter_boundaries(self) -> None:
        """Mutate toward the SAFER behaviour: each guard must be load-bearing.

        Every case here is one the fix could have let through. If any of these starts
        materializing, the boundary is unpinned and a wrong Substitute HP reaches a searched
        world -- which is worse than the refusal this PR removes.
        """

        config = integration_config()
        assert config is not None
        start_override = self._substitute_start_override()
        # (label, provenance kwargs, expected counted category)
        cases: tuple[tuple[str, dict[str, Any], str], ...] = (
            (
                # A malformed companion value must not ride along behind a valid state name.
                "full_with_nonzero_depletion",
                {"state": "full", "depletion": 5},
                "substitute_health_provenance_contradiction",
            ),
            (
                "unknown_with_nonzero_depletion",
                {"state": "unknown", "depletion": 5, "min_depletion": 5},
                "substitute_health_provenance_contradiction",
            ),
            (
                # `exact` REQUIRES a positive depletion; zero would silently mean `full`.
                "exact_with_zero_depletion",
                {"state": "exact", "depletion": 0},
                "substitute_health_provenance_contradiction",
            ),
            (
                "exact_with_negative_depletion",
                {"state": "exact", "depletion": -1},
                "substitute_health_provenance_contradiction",
            ),
            (
                # More proven depletion than this sampled world's Substitute can absorb.
                # Must refuse THIS world rather than build a zero/negative-HP Substitute.
                "exact_depletion_exceeds_initial",
                {"state": "exact", "depletion": 10_000},
                "substitute_depletion_world_incompatible",
            ),
            (
                "unrecognized_state_token",
                {"state": "mostly-there"},
                "substitute_health_provenance_contradiction",
            ),
            (
                # Volatile present, provenance says nothing is there: the payload's two
                # halves disagree, so neither half may be trusted.
                "absent_state_with_substitute_volatile",
                {"state": "absent"},
                "substitute_health_provenance_contradiction",
            ),
            (
                "broken_state_with_substitute_volatile",
                {"state": "broken"},
                "substitute_health_provenance_contradiction",
            ),
            (
                "missing_state_with_substitute_volatile",
                {"state": None},
                "substitute_health_provenance_contradiction",
            ),
        )

        with LocalShowdownEnv(config) as source:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            base = self._substitute_materialization_state(source)

            for label, kwargs, expected_category in cases:
                with self.subTest(case=label):
                    with LocalShowdownEnv(config) as search_env:
                        with self.assertRaises(LocalShowdownError) as caught:
                            search_env.materialize_public_world(
                                state=_with_substitute_provenance(base, player="p1", **kwargs),
                                start_override=start_override,
                                seed=41,
                            )
                    category = root_puct_direct_materialization_rejection_category(
                        caught.exception
                    )
                    self.assertEqual(category, expected_category)
                    self.assertEqual(
                        sanitize_root_puct_direct_materialization_rejection_categories(
                            {category: 1}
                        ),
                        {category: 1},
                    )

    def test_public_materialization_restores_a_substitute_on_a_multi_pokemon_team(self) -> None:
        """A BENCH row must not be judged against the active slot's Substitute provenance.

        Every other Substitute construction test here uses a ONE-Pokemon team, so no bench row
        was ever walked. `applyPublicVolatiles` is called per row with `[]` for the bench, so
        without the `isActive` predicate the reverse provenance guard sees an empty `seen` set
        beside a `full` state and throws on **every benched mon while a Substitute is up** --
        i.e. every Substitute decision in production would refuse while this suite stayed
        green. Mutation confirmed it: dropping `isActive` SURVIVED the whole battery.

        The bug this pins is the identifier, not the value, which is why varying only the
        provenance values could never have found it.
        """

        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Pikachu", ability="Static", moves=("Substitute",), level=100
                        ),
                        FixturePokemon(
                            species="Snorlax", ability="Immunity", moves=("Harden",), level=100
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Ditto", ability="Limber", moves=("Harden",), level=100
                        ),
                        FixturePokemon(
                            species="Geodude", ability="Sturdy", moves=("Harden",), level=100
                        ),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7302, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            materialization = source.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)
            side = payload["sides"]["p1"]
            self.assertEqual(side["substituteHealthState"], "full")
            # The whole point of this fixture: a row the active-slot guard must skip.
            bench_rows = [row for row in side["pokemon"] if not row.get("active")]
            self.assertTrue(bench_rows, "fixture must expose at least one bench row")

            search_env.materialize_public_world(
                state=materialization, start_override=start_override, seed=7302
            )
            snapshot = search_env.snapshot()
            substitute = _active_substitute_from_snapshot(snapshot, "p1")
            assert substitute is not None
            self.assertEqual(substitute["hp"], _active_maxhp_from_snapshot(snapshot, "p1") // 4)
            # The bench mon must carry NO Substitute of its own.
            battle = snapshot.bridge_snapshot["battle"]
            bench = [p for p in battle["sides"][0]["pokemon"] if not p.get("isActive")]
            self.assertTrue(bench, "materialized world must still have a bench")
            for pokemon in bench:
                self.assertNotIn("substitute", pokemon.get("volatiles") or {})

    def test_public_materialization_succeeds_after_a_substitute_broke(self) -> None:
        """`broken` is the most common post-Substitute state and MUST still materialize.

        127 of the slot-observations in a 200-battle sample were `broken`. Nothing covered it,
        and dropping `"broken"` from `ABSENT_SUBSTITUTE_HEALTH_STATES` SURVIVED the battery --
        another mass fail-shut invisible to the suite, since every decision after any
        Substitute broke would refuse.
        """

        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Pikachu",
                            ability="Static",
                            moves=("Substitute", "Harden"),
                            level=100,
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Hitmonlee",
                            ability="Limber",
                            moves=("Seismic Toss", "Harden"),
                            level=100,
                        ),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7301, start_override=start_override)
            source.step({"p1": 0, "p2": 1})  # Substitute up.
            source.step({"p1": 1, "p2": 0})  # Seismic Toss breaks it outright.
            materialization = source.public_materialization_state("p1")

            self.assertEqual(materialization.replay.substitute_health_state["p1"], "broken")
            self.assertNotIn("substitute", materialization.replay.volatiles["p1"])
            payload = _public_materialization_payload(materialization)
            self.assertEqual(payload["sides"]["p1"]["volatiles"], [])
            self.assertIsNone(payload["sides"]["p1"]["substituteDepletion"])

            # Must NOT refuse: a Substitute that publicly ended leaves nothing to rebuild.
            search_env.materialize_public_world(
                state=materialization, start_override=start_override, seed=7301
            )
            self.assertIsNone(_active_substitute_from_snapshot(search_env.snapshot(), "p1"))

    def test_public_materialization_refuses_a_substitute_the_sampled_max_hp_cannot_size(
        self,
    ) -> None:
        """`floor(maxhp / 4) < 1` must refuse rather than build a degenerate Substitute.

        Unreachable through normal play -- Showdown's Shedinja clause refuses Substitute at
        `maxhp === 1` -- so this injects the contradiction directly onto a real Shedinja
        (maxhp 1, giving `initial == 0`). Pinned because the guard's OTHER arm,
        `!Number.isInteger(initial)`, catches a missing or non-numeric `maxhp`, and without it
        `full` returns `NaN`; since `NaN <= 0` is false, Showdown would then carry a Substitute
        that NEVER breaks. A silently wrong searched world is strictly worse than a refusal.

        SCOPE, stated rather than implied: this exercises the `initial < 1` arm. The harness
        cannot inject a non-numeric `maxhp` into the bridge's serialized snapshot, so the
        `!Number.isInteger` arm is covered only by removal of the whole condition, which this
        test does kill. Worth noting the Python sibling (`engine_world`) has NO equivalent
        guard at all and would compute `maxhp // 4 == 0` silently.
        """

        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Shedinja",
                            ability="Wonder Guard",
                            moves=("Harden",),
                            level=100,
                        ),
                    )
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7303, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            base = source.public_materialization_state("p1")
            active = next(
                row
                for row in _public_materialization_payload(base)["sides"]["p1"]["pokemon"]
                if row.get("active")
            )
            # Shedinja is maxhp 1 at every level, so floor(maxhp / 4) == 0.
            self.assertEqual(int(str(active["condition"]).split()[0].split("/")[1]), 1)

            state = _with_substitute_provenance(
                _with_substitute_volatile(base, player="p1"), player="p1", state="full"
            )
            with self.assertRaises(LocalShowdownError) as caught:
                search_env.materialize_public_world(
                    state=state, start_override=start_override, seed=7303
                )
            self.assertEqual(
                root_puct_direct_materialization_rejection_category(caught.exception),
                "substitute_health_provenance_contradiction",
            )

    def test_public_materialization_refuses_substitute_provenance_without_its_volatile(self) -> None:
        """The OTHER direction: provenance says a Substitute is up, `volatiles` does not.

        Split out of the boundary battery above because those cases all keep the volatile and
        so all reach the health resolver. This one bypasses the resolver entirely, and
        guard-level mutation proved it: deleting the reverse check left the battery fully
        green, so without this test that guard was decoration.

        Defence in depth rather than a live path -- the producer clears health/origin
        provenance whenever the carried Substitute ends. Guarded anyway, because the two
        halves of the payload have different producers and nothing else makes them agree.
        """

        config = integration_config()
        assert config is not None
        start_override = self._substitute_start_override()
        cases: tuple[tuple[str, dict[str, Any]], ...] = (
            ("full_state_without_volatile", {"state": "full"}),
            ("exact_state_without_volatile", {"state": "exact", "depletion": 4}),
            ("unknown_state_without_volatile", {"state": "unknown", "min_depletion": 2}),
            # Provenance state agrees there is nothing there, but a depletion value survived.
            ("depletion_without_volatile", {"state": "absent", "depletion": 4}),
        )

        with LocalShowdownEnv(config) as source:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            base = self._substitute_materialization_state(source)

            for label, kwargs in cases:
                with self.subTest(case=label):
                    state = _without_substitute_volatile(
                        _with_substitute_provenance(base, player="p1", **kwargs), player="p1"
                    )
                    self.assertNotIn("substitute", state.replay.volatiles["p1"])
                    with LocalShowdownEnv(config) as search_env:
                        with self.assertRaises(LocalShowdownError) as caught:
                            search_env.materialize_public_world(
                                state=state, start_override=start_override, seed=41
                            )
                    category = root_puct_direct_materialization_rejection_category(
                        caught.exception
                    )
                    self.assertEqual(
                        category, "substitute_health_provenance_contradiction"
                    )

            stale_origin = _with_substitute_origin(
                _without_substitute_volatile(
                    _with_substitute_provenance(base, player="p1", state="absent"), player="p1"
                ),
                player="p1",
                origin="Smeargle",
            )
            self.assertNotIn("substitute", stale_origin.replay.volatiles["p1"])
            with LocalShowdownEnv(config) as search_env:
                with self.assertRaises(LocalShowdownError) as caught:
                    search_env.materialize_public_world(
                        state=stale_origin, start_override=start_override, seed=41
                    )
            self.assertEqual(
                root_puct_direct_materialization_rejection_category(caught.exception),
                "substitute_health_provenance_contradiction",
            )

    def test_public_materialization_restores_a_really_depleted_substitute(self) -> None:
        """`exact` from a REAL public chronology, not a rewritten provenance triple.

        Seismic Toss is one of gen 3's four fixed-damage moves, so a non-breaking hit with it
        makes the depletion public. This is the only Substitute test here whose provenance the
        parser derived end to end, which is what makes it evidence that the payload contract
        and the arithmetic agree rather than that my rewrite helper matches my resolver.
        """

        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Snorlax",
                            ability="Immunity",
                            moves=("Substitute", "Harden"),
                            level=100,
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Hitmonlee",
                            ability="Limber",
                            moves=("Seismic Toss", "Harden"),
                            level=100,
                        ),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=6101, start_override=start_override)
            source.step({"p1": 0, "p2": 1})  # Substitute up, opponent Hardens.
            source.step({"p1": 1, "p2": 0})  # Seismic Toss hits the Substitute.
            materialization = source.public_materialization_state("p1")

            # Derived by the parser from public protocol alone.
            self.assertEqual(materialization.replay.substitute_health_state["p1"], "exact")
            depletion = materialization.replay.substitute_depletion["p1"]
            self.assertEqual(depletion, 100)  # Seismic Toss at level 100.
            self.assertIn("substitute", materialization.replay.volatiles["p1"])

            search_env.materialize_public_world(
                state=materialization, start_override=start_override, seed=6101
            )
            snapshot = search_env.snapshot()
            substitute = _active_substitute_from_snapshot(snapshot, "p1")
            assert substitute is not None
            maxhp = _active_maxhp_from_snapshot(snapshot, "p1")
            self.assertEqual(substitute["hp"], maxhp // 4 - depletion)
            # Concretely: 461 // 4 == 115 initial, minus 100 == 15 remaining.
            self.assertEqual(substitute["hp"], 15)
            # And it must agree with the source world it was reconstructed from.
            self.assertEqual(
                _active_substitute_from_snapshot(source.snapshot(), "p1")["hp"],
                substitute["hp"],
            )

    def test_public_materialization_restores_an_exact_depleted_substitute(self) -> None:
        """`exact` subtracts public fixed-damage depletion from the SAMPLED initial HP."""

        config = integration_config()
        assert config is not None
        start_override = self._substitute_start_override()

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            base = self._substitute_materialization_state(source)
            search_env.materialize_public_world(
                state=_with_substitute_provenance(
                    base, player="p1", state="exact", depletion=3, min_depletion=3
                ),
                start_override=start_override,
                seed=41,
            )
            snapshot = search_env.snapshot()
            substitute = _active_substitute_from_snapshot(snapshot, "p1")
            assert substitute is not None
            self.assertEqual(
                substitute["hp"], _active_maxhp_from_snapshot(snapshot, "p1") // 4 - 3
            )

    def test_public_materialization_preserves_static_volatile_mechanics(self) -> None:
        config = integration_config()
        assert config is not None
        cases = (
            (
                "flashfire",
                73,
                FixturePokemon(
                    species="Houndoom",
                    ability="Flash Fire",
                    moves=("Harden", "Ember"),
                ),
                FixturePokemon(
                    species="Charmander",
                    ability="Blaze",
                    moves=("Ember", "Harden"),
                ),
                {"p1": 0, "p2": 0},
                {"p1": 1, "p2": 1},
                "p2",
                "lower",
            ),
            (
                "focusenergy",
                2,
                FixturePokemon(species="Charmander", ability="Blaze", moves=("Focus Energy", "Tackle")),
                FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),
                {"p1": 0, "p2": 0},
                {"p1": 1, "p2": 0},
                "p2",
                "lower",
            ),
            (
                "ingrain",
                37,
                FixturePokemon(species="Shuckle", ability="Sturdy", moves=("Ingrain", "Protect")),
                FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Harden")),
                {"p1": 0, "p2": 0},
                {"p1": 1, "p2": 1},
                "p1",
                "higher",
            ),
            (
                "mudsport",
                47,
                FixturePokemon(species="Mudkip", ability="Torrent", moves=("Mud Sport", "Tackle")),
                FixturePokemon(species="Pikachu", ability="Static", moves=("Harden", "Thunder Shock")),
                {"p1": 0, "p2": 0},
                {"p1": 1, "p2": 1},
                "p1",
                "higher",
            ),
            (
                "watersport",
                59,
                FixturePokemon(species="Poliwag", ability="Water Absorb", moves=("Water Sport", "Tackle")),
                FixturePokemon(species="Charmander", ability="Blaze", moves=("Harden", "Ember")),
                {"p1": 0, "p2": 0},
                {"p1": 1, "p2": 1},
                "p1",
                "higher",
            ),
        )

        for volatile, seed, p1, p2, setup_actions, branch_actions, affected_side, expected_direction in cases:
            with self.subTest(volatile=volatile):
                start_override = BattleStartOverride(
                    player_teams={"p1": pack_team((p1,)), "p2": pack_team((p2,))}
                )
                with (
                    LocalShowdownEnv(config) as source,
                    LocalShowdownEnv(config) as with_effect,
                    LocalShowdownEnv(config) as without_effect,
                ):
                    source.reset_with_start_override(seed=seed, start_override=start_override)
                    source.step(setup_actions)
                    expected = source.observe("p1")
                    materialization = source.public_materialization_state("p1")

                    self.assertIn(volatile, materialization.replay.volatiles["p1"])
                    without_volatile = replace(
                        materialization,
                        replay=replace(
                            materialization.replay,
                            volatiles={**materialization.replay.volatiles, "p1": ()},
                        ),
                    )

                    with_effect.materialize_public_world(
                        state=materialization,
                        start_override=start_override,
                        seed=seed,
                    )
                    without_effect.materialize_public_world(
                        state=without_volatile,
                        start_override=start_override,
                        seed=seed,
                    )
                    actual = with_effect.observe("p1")
                    # Re-seeding both worlds at the request boundary makes this a direct
                    # Showdown-equivalence assertion instead of a paired-only effect check.
                    source.reseed_simulator_rng(911)
                    with_effect.reseed_simulator_rng(911)
                    source.step(branch_actions)
                    with_effect.step(branch_actions)
                    without_effect.step(branch_actions)
                    source_hp = _active_hp_from_snapshot(source.snapshot(), affected_side)
                    with_hp = _active_hp_from_snapshot(with_effect.snapshot(), affected_side)
                    without_hp = _active_hp_from_snapshot(without_effect.snapshot(), affected_side)

                self.assertEqual(actual.categorical_ids, expected.categorical_ids)
                self.assertEqual(actual.numeric_features, expected.numeric_features)
                self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
                # The reconstructed world intentionally has a shorter public-event history,
                # so compare simulator behavior rather than history-derived feature rows.
                self.assertEqual(with_hp, source_hp)
                if expected_direction == "higher":
                    self.assertGreater(with_hp, without_hp)
                else:
                    self.assertLess(with_hp, without_hp)

    def test_public_materialization_preserves_opponent_static_public_volatile(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)
                ),
                "p2": pack_team(
                    (FixturePokemon(
                        species="Shuckle",
                        ability="Sturdy",
                        moves=("Ingrain", "Protect"),
                    ),)
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=43, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")
            expected_branch = source.step({"p1": 0, "p2": 1})

            self.assertIn("ingrain", materialization.replay.volatiles["p2"])

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=43,
            )
            actual = search_env.observe("p1")
            branch = search_env.step({"p1": 0, "p2": 1})

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(branch.observations["p1"].categorical_ids, expected_branch.observations["p1"].categorical_ids)
        self.assertEqual(branch.observations["p1"].numeric_features, expected_branch.observations["p1"].numeric_features)

    def test_public_materialization_preserves_ingrain_through_baton_pass(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Smeargle",
                            ability="Own Tempo",
                            moves=("Ingrain", "Baton Pass", "Protect"),
                        ),
                        FixturePokemon(
                            species="Bulbasaur",
                            ability="Overgrow",
                            moves=("Tackle", "Protect"),
                        ),
                    )
                ),
                "p2": pack_team((FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)),
            }
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=37, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Ingrain
            source.step({"p1": 1, "p2": 0})  # Baton Pass
            self.assertEqual(source.requested_players(), ("p1",))
            source.step({"p1": 4})  # Switch to Bulbasaur.
            expected = source.observe("p1")
            materialization = source.public_materialization_state("p1")

            self.assertIn("ingrain", materialization.replay.volatiles["p1"])
            self.assertEqual(materialization.replay.direct_materialization_blockers["p1"], ())
            self.assertTrue(source._latest_requests["p1"]["active"][0]["trapped"])

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=37,
            )
            actual = search_env.observe("p1")
            self.assertFalse(actual.legal_action_mask[4])

            source.reseed_simulator_rng(919)
            search_env.reseed_simulator_rng(919)
            source.step({"p1": 1, "p2": 0})
            search_env.step({"p1": 1, "p2": 0})
            source_hp = _active_hp_from_snapshot(source.snapshot(), "p1")
            search_hp = _active_hp_from_snapshot(search_env.snapshot(), "p1")

        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(search_hp, source_hp)

    def test_public_materialization_preserves_pending_baton_pass_at_forced_switch(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Smeargle",
                            ability="Own Tempo",
                            moves=("Swords Dance", "Baton Pass", "Protect"),
                        ),
                        FixturePokemon(
                            species="Bulbasaur",
                            ability="Overgrow",
                            moves=("Tackle", "Protect"),
                        ),
                    )
                ),
                "p2": pack_team((FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)),
            }
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=73, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Swords Dance
            source.step({"p1": 1, "p2": 0})  # Baton Pass, then p1 must select a switch.
            self.assertEqual(source.requested_players(), ("p1",))
            materialization = source.public_materialization_state("p1")
            self.assertEqual(materialization.replay.pending_baton_pass, ("p1",))
            self.assertEqual(
                _public_materialization_payload(materialization)["pendingBatonPassSides"], ["p1"]
            )
            with self.assertRaisesRegex(ValueError, "invalid deferred opponent action"):
                _public_materialization_payload(
                    materialization,
                    deferred_opponent_actions={"p2": 4},
                )

            expected_boundary = source.observe("p1")
            trajectory = BattleTrajectory(battle_id="pending-baton-pass", format_id="gen3randombattle", seed=73)
            prepared = prepare_direct_materialization_prefix(
                env=search_env,
                trajectory=trajectory,
                player_id="p1",
                prefix_decision_round_count=0,
                start_override=start_override,
                public_materialization_state=materialization,
                deferred_opponent_actions={"p2": 0},
                expected_current_observation=expected_boundary,
            )
            self.assertIsNotNone(prepared)
            assert prepared is not None
            self.assertEqual(search_env.requested_players(), ("p1",))

            source.step({"p1": 4})
            search = puct_branch_search(
                env=search_env,
                trajectory=trajectory,
                player_id="p1",
                prefix_decision_round_count=0,
                legal_action_mask=expected_boundary.legal_action_mask,
                opponent_actions={},
                value_fn=lambda _history: 0.0,
                action_priors=tuple(1.0 if index == 4 else 0.0 for index in range(9)),
                cpuct=1.0,
                root_visit_budget=1,
                start_override=start_override,
                expected_current_observation=expected_boundary,
                prepared_prefix=prepared,
            )
            release_prepared_replay_prefix(search_env, prepared)
            expected = source.observe("p1")
            actual = search.candidates[0].value_candidate.branch.step_result.observations["p1"]
            ordinary_boundary = source.public_materialization_state("p1")
            stale_actor_boundary = replace(
                ordinary_boundary,
                replay=replace(ordinary_boundary.replay, pending_baton_pass=("p1",)),
            )
            stale_opponent_boundary = replace(
                ordinary_boundary,
                replay=replace(ordinary_boundary.replay, pending_baton_pass=("p2",)),
            )

        # The opposing action is hidden at the forced-switch boundary. The direct world samples
        # it into the restored queue, so both the pass and the interrupted turn resolve normally.
        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(tuple(candidate.action_index for candidate in search.candidates), (4,))
        self.assertEqual(source._parser.snapshot().boosts["p1"], {"atk": 2})
        self.assertEqual(search_env._parser.snapshot().boosts["p1"], {"atk": 2})
        self.assertEqual(_public_materialization_payload(stale_actor_boundary)["pendingBatonPassSides"], [])
        self.assertEqual(_public_materialization_payload(stale_opponent_boundary)["pendingBatonPassSides"], [])

    def test_public_materialization_samples_deferred_baton_pass_action_without_private_request(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Smeargle",
                            ability="Own Tempo",
                            moves=("Swords Dance", "Baton Pass", "Protect"),
                        ),
                        FixturePokemon(
                            species="Bulbasaur",
                            ability="Overgrow",
                            moves=("Tackle", "Protect"),
                        ),
                    )
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Ditto", ability="Limber", moves=("Harden", "Protect")),)
                ),
            }
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=79, start_override=start_override)
            source.step({"p1": 0, "p2": 0})  # Swords Dance versus the private Harden request.
            source.step({"p1": 1, "p2": 0})  # Baton Pass interrupts before Harden resolves.
            materialization = source.public_materialization_state("p1")
            payload = _public_materialization_payload(materialization)

            # Neither the pending source move nor an alternative must be copied from p2's private
            # request. The direct world receives only an action index sampled by the planner.
            self.assertIn("harden", json.dumps(source._latest_requests["p2"]).casefold())
            self.assertIn("protect", json.dumps(source._latest_requests["p2"]).casefold())
            serialized_payload = json.dumps(payload, sort_keys=True).casefold()
            # Narrowed 2026-07-29. This used to assert "harden" appears NOWHERE in the
            # payload, as a proxy for "nothing was copied from p2's private request". The
            # proxy stopped tracking the intent once the payload began carrying the publicly
            # observed last move: p2 VISIBLY used Harden on turn 1 — the protocol carries
            # `|move|p2a: Ditto|Harden|p2a: Ditto` — so its appearance as `lastUsedMove` is
            # public fact, not leakage. (The turn-2 Harden, which Baton Pass interrupted
            # before it resolved, is the one that must not leak, and does not: it never
            # reached a `|move|` line.)
            #
            # The real invariant is asserted directly below instead of by proxy: p2's entry
            # carries no moveset, and no deferred opponent action was copied.
            # Scoped to p2: our OWN side legitimately carries a full moveset (Protect
            # included), so the check has to look at the opponent's subtree, not the whole
            # payload. p2's Protect was never used publicly and must not appear anywhere.
            p2_serialized = json.dumps(payload["sides"]["p2"], sort_keys=True).casefold()
            self.assertEqual(payload["sides"]["p2"].get("lastUsedMove"), "harden")
            self.assertNotIn("protect", p2_serialized)
            self.assertNotIn("moves", payload["sides"]["p2"]["pokemon"][0])
            self.assertEqual(payload["deferredOpponentActions"], {})

            # Action one is Protect, not the live battle's previously chosen Harden. This proves
            # the restored queue follows the predictor's sampled world rather than the live queue.
            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=79,
                deferred_opponent_actions={"p2": 1},
            )
            search_env.step({"p1": 4})
            protocol = "\n".join(search_env.protocol_lines)

            # A hidden-mode planner can rank slots that do not exist in the sampled world. Its
            # public priors are conditioned on sampled legal slots without reading a source
            # battle request, so the best available slot is selected without duplicate worlds.
            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=79,
                deferred_opponent_action_priors={"p2": (0.10, 0.90, 0.30, 0.40)},
            )
            search_env.step({"p1": 4})
            conditioned_protocol = "\n".join(search_env.protocol_lines)

        self.assertIn("|move|p2a: Ditto|Protect|", protocol)
        self.assertNotIn("|move|p2a: Ditto|Harden|", protocol)
        self.assertIn("|move|p2a: Ditto|Protect|", conditioned_protocol)
        self.assertNotIn("|move|p2a: Ditto|Harden|", conditioned_protocol)
        self.assertEqual(protocol.count("|upkeep"), 1)
        self.assertEqual(conditioned_protocol.count("|upkeep"), 1)

    def test_public_materialization_reconstructs_baton_passed_substitute_from_its_creator(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Smeargle",
                            ability="Own Tempo",
                            moves=("Substitute", "Baton Pass"),
                        ),
                        FixturePokemon(
                            species="Bulbasaur",
                            ability="Overgrow",
                            moves=("Tackle",),
                        ),
                    )
                ),
                "p2": pack_team((FixturePokemon(species="Ditto", ability="Limber", moves=("Harden",)),)),
            }
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=41, start_override=start_override)
            source.step({"p1": 0, "p2": 0})
            source.step({"p1": 1, "p2": 0})
            source.step({"p1": 4})
            materialization = source.public_materialization_state("p1")

            self.assertIn("substitute", materialization.replay.volatiles["p1"])
            self.assertEqual(materialization.replay.direct_materialization_blockers["p1"], ())
            self.assertEqual(materialization.replay.substitute_origin_species["p1"], "smeargle")
            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=41,
            )

    def test_public_materialization_fails_closed_when_actor_pp_history_is_unavailable(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),
                        FixturePokemon(species="Charmeleon", ability="Blaze", moves=("Ember", "Tackle")),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),
                        FixturePokemon(species="Wartortle", ability="Torrent", moves=("Water Gun", "Tackle")),
                    )
                ),
            },
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=7, start_override=start_override)
            source.step({"p1": 0, "p2": 1})  # Charmander spends PP before switching out.
            source.step({"p1": 4, "p2": 1})
            materialization = source.public_materialization_state("p1")
            # The runtime retains actor-owned history. Confirm the safety check remains closed
            # when that player-known state is unavailable rather than inventing benched PP.
            materialization = replace(materialization, self_move_states={})

            with self.assertRaisesRegex(LocalShowdownError, "spent PP for a benched"):
                search_env.materialize_public_world(
                    state=materialization,
                    start_override=start_override,
                    seed=7,
                )

    def test_reset_with_start_override_rejects_format_mismatch(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team((FixturePokemon(species="Charmander", moves=("Tackle",)),)),
                "p2": pack_team((FixturePokemon(species="Squirtle", moves=("Tackle",)),)),
            },
        )

        with LocalShowdownEnv(config) as env:
            with self.assertRaisesRegex(ValueError, DEFAULT_GEN3_CUSTOM_FORMAT):
                env.reset_with_start_override(
                    seed=7,
                    format_id="gen3randombattle",
                    start_override=start_override,
                )

    def test_snapshot_restore_replays_same_branch_from_request_boundary(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=17, start_override=start_override)
            snapshot = env.snapshot()
            prefix_len = len(snapshot.protocol_lines)
            env.step({"p1": 0, "p2": 1})
            first_branch_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

            env.step({"p1": 1, "p2": 0})
            self.assertGreater(len(env.protocol_lines), prefix_len + len(first_branch_suffix))

            env.restore(snapshot)
            self.assertEqual(env.requested_players(), ("p1", "p2"))
            env.step({"p1": 0, "p2": 1})
            restored_branch_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

        self.assertEqual(restored_branch_suffix, first_branch_suffix)

    def test_search_snapshot_handle_replays_same_branch_without_exposing_simulator_state(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=17, start_override=start_override)
            snapshot = env.snapshot_for_search()
            self.assertIsInstance(snapshot.bridge_snapshot.get("snapshot_id"), str)
            self.assertNotIn("battle", snapshot.bridge_snapshot)
            prefix_len = len(snapshot.protocol_lines)
            env.step({"p1": 0, "p2": 1})
            expected_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

            env.reset_with_start_override(seed=19, start_override=start_override)
            env.restore_search_snapshot(snapshot)
            self.assertEqual(env.requested_players(), ("p1", "p2"))
            env.step({"p1": 0, "p2": 1})
            restored_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

            # A second restore of the same handle must start from an independent engine clone,
            # not from the state mutated by the prior restored branch.
            env.restore_search_snapshot(snapshot)
            env.step({"p1": 1, "p2": 0})
            env.restore_search_snapshot(snapshot)
            env.step({"p1": 0, "p2": 1})
            repeated_restored_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

        self.assertEqual(restored_suffix, expected_suffix)
        self.assertEqual(repeated_restored_suffix, expected_suffix)

    def test_search_snapshot_handle_fuses_restore_and_branch_step(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=17, start_override=start_override)
            snapshot = env.snapshot_for_search()
            prefix_len = len(snapshot.protocol_lines)

            before_explicit = env.root_puct_bridge_timing_snapshot()
            env.restore_search_snapshot(snapshot)
            explicit_result = env.step({"p1": 0, "p2": 1})
            explicit_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])
            after_explicit = env.root_puct_bridge_timing_snapshot()

            before_fused = env.root_puct_bridge_timing_snapshot()
            before_fused_branch = env.root_puct_branch_step_timing_snapshot()
            fused_result = env.step_from_search_snapshot(snapshot, {"p1": 0, "p2": 1})
            fused_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])
            after_fused = env.root_puct_bridge_timing_snapshot()
            after_fused_branch = env.root_puct_branch_step_timing_snapshot()

            # The retained handle remains an immutable branch point after a fused visit.
            env.step_from_search_snapshot(snapshot, {"p1": 1, "p2": 0})
            env.step_from_search_snapshot(snapshot, {"p1": 0, "p2": 1})
            repeated_fused_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

        self.assertEqual(fused_suffix, explicit_suffix)
        self.assertEqual(repeated_fused_suffix, explicit_suffix)
        self.assertEqual(fused_result.requested_players, explicit_result.requested_players)
        self.assertEqual(fused_result.rewards, explicit_result.rewards)
        self.assertEqual(fused_result.terminal, explicit_result.terminal)
        self.assertEqual(after_explicit["bridge_round_trip_count"] - before_explicit["bridge_round_trip_count"], 2)
        self.assertEqual(after_fused["bridge_round_trip_count"] - before_fused["bridge_round_trip_count"], 1)
        self.assertEqual(
            after_fused["bridge_node_processing_count"] - before_fused["bridge_node_processing_count"],
            1,
        )
        for key in (
            "branch_local_state_restore_count",
            "branch_choice_encoding_count",
            "branch_bridge_round_trip_count",
            "branch_bridge_node_processing_count",
            "branch_result_projection_count",
        ):
            self.assertEqual(after_fused_branch[key] - before_fused_branch[key], 1)
        self.assertEqual(
            after_fused_branch["branch_observation_projection_count"]
            - before_fused_branch["branch_observation_projection_count"],
            2,
        )
        for key in (
            "branch_observation_state_normalization_count",
            "branch_observation_incremental_sync_count",
            "branch_observation_replay_snapshot_count",
            "branch_observation_player_state_normalization_count",
            "branch_observation_state_annotation_count",
            "branch_observation_encoding_count",
            "branch_belief_overlay_projection_count",
        ):
            self.assertEqual(after_fused_branch[key] - before_fused_branch[key], 2)
        for key in (
            "branch_local_state_restore_seconds",
            "branch_choice_encoding_seconds",
            "branch_bridge_round_trip_seconds",
            "branch_bridge_node_processing_seconds",
            "branch_result_projection_seconds",
            "branch_observation_projection_seconds",
            "branch_observation_state_normalization_seconds",
            "branch_observation_incremental_sync_seconds",
            "branch_observation_replay_snapshot_seconds",
            "branch_observation_player_state_normalization_seconds",
            "branch_observation_state_annotation_seconds",
            "branch_observation_encoding_seconds",
            "branch_belief_overlay_projection_seconds",
        ):
            self.assertGreaterEqual(after_fused_branch[key] - before_fused_branch[key], 0.0)
        nested_state_normalization_seconds = sum(
            after_fused_branch[key] - before_fused_branch[key]
            for key in (
                "branch_observation_incremental_sync_seconds",
                "branch_observation_replay_snapshot_seconds",
                "branch_observation_player_state_normalization_seconds",
                "branch_observation_state_annotation_seconds",
            )
        )
        parent_state_normalization_seconds = (
            after_fused_branch["branch_observation_state_normalization_seconds"]
            - before_fused_branch["branch_observation_state_normalization_seconds"]
        )
        # The outer observation timer must contain every nested attribution timer.
        self.assertGreaterEqual(
            parent_state_normalization_seconds + 1e-9,
            nested_state_normalization_seconds,
        )

    def test_search_snapshot_fast_path_reuses_choices_and_limits_zero_rollout_view(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            }
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=23, start_override=start_override)
            snapshot = env.snapshot_for_search()
            self.assertEqual(set(snapshot.search_choice_cache), {"p1", "p2"})
            self.assertIn(0, snapshot.search_choice_cache["p1"])
            self.assertIn(1, snapshot.search_choice_cache["p2"])

            with mock.patch.object(env, "_choices_for_actions", side_effect=AssertionError("cache miss")):
                result = env.step_from_search_snapshot_for_player(
                    snapshot,
                    {"p1": 0, "p2": 1},
                    observation_player="p1",
                )

            with self.assertRaisesRegex(ValueError, "p1: action_index 8 is not legal"):
                env.step_from_search_snapshot_for_player(
                    snapshot,
                    {"p1": 8, "p2": 1},
                    observation_player="p1",
                )
            # Integral floats compare equal to integer dictionary keys, but the
            # uncached translator rejects them while indexing the legal mask.
            # Keep the fast path on that exact validation behavior.
            with self.assertRaises(TypeError):
                env._cached_search_choices(snapshot, {"p1": 1.0, "p2": 1})

        self.assertEqual(set(result.observations), {"p1"})
        self.assertEqual(result.requested_players, ("p1", "p2"))

    def test_search_snapshot_restores_independent_annotation_trackers(self) -> None:
        config = integration_config()
        assert config is not None
        config = replace(
            config,
            set_belief_source=True,
            feature_masks=ObservationFeatureMasks(tier2_investment=True),
        )
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Tauros",
                            ability="Intimidate",
                            moves=("Double-Edge", "Earthquake"),
                            level=76,
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Snorlax",
                            ability="Immunity",
                            moves=("Body Slam", "Earthquake"),
                            level=71,
                        ),
                    )
                ),
            },
            # The custom-game shell makes the sampled-world snapshot controllable;
            # the observation format keeps the source-backed Gen 3 set universe
            # active for the annotation evidence this regression exercises.
            observation_format_id="gen3randombattle",
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=23, start_override=start_override)
            # Build a real annotation prefix before capturing the search snapshot.
            # Tauros/Snorlax are source-backed sets, and this turn yields a residual
            # for each perspective plus one assessed investment strike per tracker.
            env.step({"p1": 0, "p2": 0})
            snapshot = env.snapshot_for_search()
            annotation_cache = snapshot.annotation_cache
            self.assertIsNotNone(annotation_cache)
            assert annotation_cache is not None
            self.assertEqual(set(annotation_cache.tier2_trackers), {"p1", "p2"})
            self.assertEqual(set(annotation_cache.investment_trackers), {"p1", "p2"})
            self.assertTrue(
                all(tracker._residuals for tracker in annotation_cache.tier2_trackers.values())
            )
            self.assertTrue(
                all(tracker._state.strikes for tracker in annotation_cache.investment_trackers.values())
            )

            def tracker_state(
                tier2_trackers: Mapping[str, Any], investment_trackers: Mapping[str, Any]
            ) -> tuple[dict[str, tuple[object, ...]], dict[str, tuple[object, ...]]]:
                return (
                    {
                        player: (
                            tracker._fold._processed,
                            tracker._assessed_until,
                            dict(tracker._residuals),
                            {key: tuple(turns) for key, turns in tracker._cb_turns.items()},
                            set(tracker._cb_non_ko),
                            set(tracker._cb_bit_indices),
                        )
                        for player, tracker in tier2_trackers.items()
                    },
                    {
                        player: (
                            tracker._fold._processed,
                            tracker._assessed_until,
                            tuple(tracker._state.strikes),
                            dict(tracker._state.token_codes),
                            {
                                key: (
                                    list(ledger.hp.pins),
                                    ledger.hp.blocked,
                                    ledger.hp.concluded_value,
                                    ledger.hp.concluded_class,
                                    ledger.hp.concluded_turns,
                                    {
                                        stat: (
                                            list(axis.pins),
                                            axis.blocked,
                                            axis.concluded_value,
                                            axis.concluded_class,
                                            axis.concluded_turns,
                                        )
                                        for stat, axis in ledger.defense.items()
                                    },
                                )
                                for key, ledger in tracker._state.ledgers.items()
                            },
                        )
                        for player, tracker in investment_trackers.items()
                    },
                )

            prefix_state = tracker_state(
                annotation_cache.tier2_trackers,
                annotation_cache.investment_trackers,
            )

            # Branch A grows both trackers beyond the non-empty prefix.
            first_result = env.step_from_search_snapshot(snapshot, {"p1": 1, "p2": 1})
            self.assertIsNot(env._tier2_trackers["p1"], annotation_cache.tier2_trackers["p1"])
            self.assertIsNot(
                env._investment_trackers["p1"], annotation_cache.investment_trackers["p1"]
            )
            self.assertGreater(
                env._tier2_trackers["p1"]._fold._processed,
                annotation_cache.tier2_trackers["p1"]._fold._processed,
            )
            self.assertGreater(
                len(env._tier2_trackers["p1"]._residuals),
                len(annotation_cache.tier2_trackers["p1"]._residuals),
            )
            self.assertGreater(
                len(env._investment_trackers["p1"]._state.strikes),
                len(annotation_cache.investment_trackers["p1"]._state.strikes),
            )
            self.assertEqual(
                tracker_state(
                    annotation_cache.tier2_trackers,
                    annotation_cache.investment_trackers,
                ),
                prefix_state,
            )

            env.restore_search_snapshot(snapshot)
            self.assertIsNot(env._tier2_trackers["p1"], annotation_cache.tier2_trackers["p1"])
            self.assertIsNot(
                env._investment_trackers["p1"], annotation_cache.investment_trackers["p1"]
            )
            self.assertEqual(
                env._tier2_trackers["p1"]._assessed_until,
                annotation_cache.tier2_trackers["p1"]._assessed_until,
            )
            self.assertEqual(
                env._investment_trackers["p1"]._assessed_until,
                annotation_cache.investment_trackers["p1"]._assessed_until,
            )
            self.assertEqual(
                tracker_state(env._tier2_trackers, env._investment_trackers),
                prefix_state,
            )

            # Branch B takes a distinct suffix; it must also leave the captured
            # prefix unmodified. Replaying branch A then proves one sibling cannot
            # leak its annotation state into another.
            env.step_from_search_snapshot(snapshot, {"p1": 1, "p2": 0})
            self.assertEqual(
                tracker_state(
                    annotation_cache.tier2_trackers,
                    annotation_cache.investment_trackers,
                ),
                prefix_state,
            )
            replayed_result = env.step_from_search_snapshot(snapshot, {"p1": 1, "p2": 1})

        self.assertEqual(first_result.observations, replayed_result.observations)

    def test_root_puct_bridge_timing_tracks_completed_search_commands(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=17, start_override=start_override)
            before = env.root_puct_bridge_timing_snapshot()
            snapshot = env.snapshot_for_search()
            env.step({"p1": 0, "p2": 1})
            env.restore_search_snapshot(snapshot)
            after = env.root_puct_bridge_timing_snapshot()

        # Snapshot, one branch choice, and restore each complete one bridge
        # request/response exchange and include a Node processing measurement.
        self.assertEqual(after["bridge_round_trip_count"] - before["bridge_round_trip_count"], 3)
        self.assertEqual(
            after["bridge_node_processing_count"] - before["bridge_node_processing_count"],
            3,
        )
        self.assertGreater(after["bridge_round_trip_seconds"] - before["bridge_round_trip_seconds"], 0.0)
        self.assertGreaterEqual(
            after["bridge_node_processing_seconds"] - before["bridge_node_processing_seconds"],
            0.0,
        )
        self.assertLessEqual(
            after["bridge_node_processing_seconds"] - before["bridge_node_processing_seconds"],
            after["bridge_round_trip_seconds"] - before["bridge_round_trip_seconds"],
        )

    def test_search_snapshot_handle_restores_direct_materialized_public_state(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            }
        )

        with LocalShowdownEnv(config) as source, LocalShowdownEnv(config) as search_env:
            source.reset_with_start_override(seed=17, start_override=start_override)
            source.step({"p1": 0, "p2": 1})
            materialization = source.public_materialization_state("p1")

            search_env.materialize_public_world(
                state=materialization,
                start_override=start_override,
                seed=17,
            )
            expected = search_env.observe("p1")
            expected_replay = search_env._parser.snapshot()
            expected_belief = expected.metadata["belief_view"]
            snapshot = search_env.snapshot_for_search()

            search_env.step({"p1": 0, "p2": 1})
            expected_next = search_env.observe("p1")
            search_env.reset_with_start_override(seed=19, start_override=start_override)
            search_env.restore_search_snapshot(snapshot)
            actual = search_env.observe("p1")
            actual_replay = search_env._parser.snapshot()
            search_env.step({"p1": 0, "p2": 1})
            actual_next = search_env.observe("p1")

        self.assertEqual(actual_replay, expected_replay)
        self.assertEqual(actual.metadata["belief_view"], expected_belief)
        self.assertEqual(actual.categorical_ids, expected.categorical_ids)
        self.assertEqual(actual.numeric_features, expected.numeric_features)
        self.assertEqual(actual.legal_action_mask, expected.legal_action_mask)
        self.assertEqual(actual_next.metadata["belief_view"], expected_next.metadata["belief_view"])
        self.assertEqual(actual_next.categorical_ids, expected_next.categorical_ids)
        self.assertEqual(actual_next.numeric_features, expected_next.numeric_features)
        self.assertEqual(actual_next.legal_action_mask, expected_next.legal_action_mask)

    def test_search_snapshot_handle_rejects_live_rollout(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team((FixturePokemon(species="Charmander", moves=("Ember",)),)),
                "p2": pack_team((FixturePokemon(species="Squirtle", moves=("Water Gun",)),)),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset(seed=17)
            with self.assertRaisesRegex(LocalShowdownError, "belief-sampled start override"):
                env.snapshot_for_search()

            env.reset_with_start_override(seed=19, start_override=start_override)
            snapshot = env.snapshot_for_search()
            env.reset(seed=23)
            with self.assertRaisesRegex(LocalShowdownError, "belief-sampled start override"):
                env.restore_search_snapshot(snapshot)
            with self.assertRaisesRegex(LocalShowdownError, "belief-sampled start override"):
                env.step_from_search_snapshot(snapshot, {"p1": 0, "p2": 0})

            env.reset_with_start_override(seed=29, start_override=start_override)
            self.assertTrue(env.release_search_snapshot(snapshot))
            self.assertFalse(env.release_search_snapshot(snapshot))
            with self.assertRaisesRegex(LocalShowdownError, "Unknown search snapshot"):
                env.restore_search_snapshot(snapshot)
            with self.assertRaisesRegex(LocalShowdownError, "Unknown search snapshot"):
                env.step_from_search_snapshot(snapshot, {"p1": 0, "p2": 0})

    def test_snapshot_restore_reuses_prepared_world_in_fresh_bridge_shell(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=17, start_override=start_override)
            snapshot = env.snapshot()
            prefix_len = len(snapshot.protocol_lines)
            env.step({"p1": 0, "p2": 1})
            expected_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

            env.reset(seed=19)
            with self.assertRaisesRegex(ValueError, "format does not match"):
                env.restore(snapshot)

            env.reset_with_start_override(seed=19, start_override=start_override)
            self.assertNotEqual(env._battle_token, snapshot.battle_token)
            env.restore(snapshot)
            self.assertEqual(env.requested_players(), ("p1", "p2"))
            env.step({"p1": 0, "p2": 1})
            restored_suffix = _without_timestamp_lines(env.protocol_lines[prefix_len:])

        self.assertEqual(restored_suffix, expected_suffix)

    def test_snapshot_restore_preserves_investment_trackers(self) -> None:
        config = integration_config()
        assert config is not None
        config = replace(
            config,
            set_belief_source=True,
            feature_masks=ObservationFeatureMasks(tier2_investment=True),
        )
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (
                        FixturePokemon(
                            species="Tauros",
                            ability="Intimidate",
                            moves=("Double-Edge", "Earthquake"),
                            level=76,
                        ),
                    )
                ),
                "p2": pack_team(
                    (
                        FixturePokemon(
                            species="Snorlax",
                            ability="Immunity",
                            moves=("Body Slam", "Earthquake"),
                            level=71,
                        ),
                    )
                ),
            },
            observation_format_id="gen3randombattle",
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=19, start_override=start_override)
            env.step({"p1": 0, "p2": 0})
            env.observe("p1")
            self.assertIn("p1", env._investment_trackers)
            self.assertTrue(env._tier2_trackers["p1"]._residuals)
            self.assertTrue(env._investment_trackers["p1"]._state.strikes)
            snapshot = env.snapshot()
            before_restore = env.observe("p1")
            env.step({"p1": 0, "p2": 0})
            self.assertIn("p1", env._investment_trackers)

            env.restore(snapshot)
            self.assertIn("p1", env._investment_trackers)
            self.assertEqual(env.observe("p1"), before_restore)

    def test_snapshot_restore_after_terminal_branch_keeps_stream_usable(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Mewtwo", ability="Pressure", moves=("Psychic", "Recover")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Caterpie", ability="Shield Dust", moves=("Tackle",), level=1),)
                ),
            },
        )

        with LocalShowdownEnv(config) as env:
            env.reset_with_start_override(seed=23, start_override=start_override)
            snapshot = env.snapshot()
            terminal_branch = env.step({"p1": 0, "p2": 0})
            self.assertIsNotNone(terminal_branch.terminal)

            env.restore(snapshot)
            self.assertEqual(env.requested_players(), ("p1", "p2"))
            restored_branch = env.step({"p1": 1, "p2": 0})

        self.assertIsNone(restored_branch.terminal)

    def test_reseed_simulator_rng_replays_same_seed_and_diverges_different_seed(self) -> None:
        config = integration_config()
        assert config is not None
        start_override = BattleStartOverride(
            player_teams={
                "p1": pack_team(
                    (FixturePokemon(species="Charmander", ability="Blaze", moves=("Ember", "Tackle")),)
                ),
                "p2": pack_team(
                    (FixturePokemon(species="Squirtle", ability="Torrent", moves=("Water Gun", "Tackle")),)
                ),
            },
        )

        def run_branch(reseed: int):
            with LocalShowdownEnv(config) as env:
                env.reset_with_start_override(seed=31, start_override=start_override)
                self.assertEqual(env.requested_players(), ("p1", "p2"))
                prefix_len = len(env.protocol_lines)
                env.reseed_simulator_rng(reseed)
                self.assertEqual(env.requested_players(), ("p1", "p2"))
                result = env.step({"p1": 0, "p2": 1})
                suffix = _without_timestamp_or_reseed_lines(env.protocol_lines[prefix_len:])
            return result, suffix

        first_result, first_suffix = run_branch(777)
        same_seed_result, same_seed_suffix = run_branch(777)
        different_seed_result, different_seed_suffix = run_branch(778)

        self.assertIsNone(first_result.terminal)
        self.assertIsNone(same_seed_result.terminal)
        self.assertIsNone(different_seed_result.terminal)
        self.assertEqual(same_seed_suffix, first_suffix)
        self.assertNotEqual(different_seed_suffix, first_suffix)

    def test_random_vs_random_rollout_reaches_terminal_or_cap_without_showdown_errors(self) -> None:
        config = integration_config()
        assert config is not None
        with LocalShowdownEnv(config) as env:
            result = RolloutDriver(
                env=env,
                policies={"p1": RandomLegalPolicy(), "p2": RandomLegalPolicy()},
                config=RolloutConfig(max_decision_rounds=120),
            ).run(seed=3)
            lines = env.protocol_lines

        self.assertIn(result.terminal.winner, {"p1", "p2", None})
        self.assertGreater(len(result.trajectory.steps), 0)
        for step in result.trajectory.steps:
            self.assertTrue(step.legal_action_mask[step.action_index])
        self.assertFalse(any(line.startswith("|error|") for line in lines))

    def test_same_seed_reproduces_winner_and_first_actions(self) -> None:
        first = self._rollout_summary(seed=11)
        second = self._rollout_summary(seed=11)

        self.assertEqual(first, second)

    def _rollout_summary(self, *, seed: int) -> tuple[str | None, tuple[int, ...]]:
        config = integration_config()
        assert config is not None
        with LocalShowdownEnv(config) as env:
            result = RolloutDriver(
                env=env,
                policies={"p1": RandomLegalPolicy(), "p2": RandomLegalPolicy()},
                config=RolloutConfig(max_decision_rounds=120),
            ).run(seed=seed)
        return result.terminal.winner, tuple(step.action_index for step in result.trajectory.steps[:24])


class LocalShowdownSimulatorRevisionTest(unittest.TestCase):
    """The env's belief ledger is bound to the revision of the simulator checkout it drives."""

    def _env(self, revision, showdown_root="/nonexistent/showdown-checkout"):
        config = LocalShowdownConfig(showdown_root=showdown_root, set_belief_source=False)
        with mock.patch.object(
            local_showdown_module, "checkout_simulator_revision", return_value=revision
        ) as read_revision:
            env = LocalShowdownEnv(config)
        read_revision.assert_called_once_with(config.resolved_showdown_root())
        return env

    @staticmethod
    def _feed(engine, lines):
        from test_belief import _events

        for event in _events(lines):
            engine.ingest_event(event)

    def test_constructed_ledger_replays_the_checkout_revision(self) -> None:
        from test_belief import SLEEP_TALK_INTO_PRESSURE, SLEEP_TALK_USES, _sleep_talk_uses

        for revision, uses in SLEEP_TALK_USES:
            with self.subTest(revision=revision):
                env = self._env(revision)
                self.assertEqual(env._belief_engine.simulator_revision, revision)
                self._feed(env._belief_engine, SLEEP_TALK_INTO_PRESSURE)
                self.assertEqual(_sleep_talk_uses(env._belief_engine), uses)

    def test_reset_ledger_replays_the_checkout_revision(self) -> None:
        from test_belief import SLEEP_TALK_INTO_PRESSURE, SLEEP_TALK_USES, _sleep_talk_uses

        for revision, uses in SLEEP_TALK_USES:
            with self.subTest(revision=revision):
                env = self._env(revision)
                before = env._belief_engine
                with mock.patch.object(env, "_validate_runtime"), mock.patch.object(
                    env, "_start_bridge"
                ), mock.patch.object(env, "_bridge_request_boundary"):
                    env._reset(seed=1, start_override=None)
                self.assertIsNot(env._belief_engine, before)
                self.assertEqual(env._belief_engine.simulator_revision, revision)
                self._feed(env._belief_engine, SLEEP_TALK_INTO_PRESSURE)
                self.assertEqual(_sleep_talk_uses(env._belief_engine), uses)

    def test_self_move_states_replay_the_checkout_revision(self) -> None:
        # Own PP: Sleep Talk's called Body Slam into the Pressure foe, then dragged out (tests/test_own_moves.py).
        from test_own_moves import APRIL, DECEMBER, MAX, _sleep_talk_then, line, request

        lines = _sleep_talk_then('|move|p1a: Snorlax|Body Slam|p2a: Absol|[from]Sleep Talk',
                                 '|move|p2a: Absol|Roar|p1a: Snorlax', '|drag|p1a: Gengar|Gengar, L80|300/300', '|turn|3')
        current = request('Gengar', rqid=3)
        dex = SimpleNamespace(move_info=lambda key: SimpleNamespace(max_pp=MAX[key]))
        # The own-PP ledger reads the bound set source's always-Pressure species from the checkout's sets, so the env is
        # built on the registered checkout (POKEZERO_SHOWDOWN_ROOT, as the sibling tests); its revision is the one named.
        from _showdown_root import showdown_root_str
        for revision, sleep_talk in ((APRIL, 15), (DECEMBER, 14)):
            with self.subTest(revision=revision):
                env = self._env(revision, showdown_root=showdown_root_str())
                self.assertEqual(env._simulator_revision, revision)
                env._lines = [*lines, line(current)]
                env._latest_requests = {"p1": current}
                with mock.patch.object(local_showdown_module, "load_showdown_dex_cached", return_value=dex):
                    rows = {row.ident: row for row in env.self_move_states("p1")}
                self.assertEqual(rows["snorlax"].reason, "")
                self.assertIsNotNone(rows["snorlax"].pp)
                self.assertEqual(dict(zip(rows["snorlax"].moves, rows["snorlax"].pp))["sleeptalk"], sleep_talk)

    def test_unregistered_checkout_revision_refuses(self) -> None:
        # The replay parser reads its revision's replay-rule record when it is built, so an unregistered revision
        # refuses there, by name, before the belief ledger is reached.
        from pokezero.replay_rules import DESCRIBED_REVISIONS, ReplayRuleError

        with self.assertRaises(ReplayRuleError) as caught:
            self._env("0" * 40)
        self.assertIs(type(caught.exception), ReplayRuleError)
        self.assertEqual(str(caught.exception),
                         f"unregistered simulator revision {'0' * 40!r}; described: {DESCRIBED_REVISIONS}")

    def test_unreadable_checkout_revision_refuses_to_start(self) -> None:
        # The env drives a simulator, so it must name the simulator's revision: an unreadable one refuses by name.
        from pokezero.local_showdown import LocalShowdownError, SIMULATOR_REVISION_UNREADABLE

        with self.assertRaisesRegex(LocalShowdownError, SIMULATOR_REVISION_UNREADABLE):
            self._env(None)

    def test_checkout_revision_reader_never_guesses(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as empty:
            self.assertIsNone(local_showdown_module.checkout_simulator_revision(empty))


class CheckoutSimulatorRevisionAgreementTest(unittest.TestCase):
    def test_reader_agrees_with_git_on_this_repository(self) -> None:
        import subprocess

        repo = Path(__file__).resolve().parents[1]
        try:
            completed = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                       text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            self.skipTest(f"git unavailable: {error!r}")
        if completed.returncode != 0:
            self.skipTest("not a git checkout")
        self.assertEqual(local_showdown_module.checkout_simulator_revision(repo), completed.stdout.strip())


class CheckoutSimulatorRevisionReaderTest(unittest.TestCase):
    """The checkout's revision is read from git metadata with the standard library, never a process,
    and every unexpected shape gives None (the ledger then refuses where revisions differ)."""

    SHA = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
    OTHER = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"

    def setUp(self) -> None:
        from tempfile import TemporaryDirectory

        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        # No process may be started while reading: patch both entry points to fail loudly.
        for name in ("run", "Popen", "check_output"):
            patcher = mock.patch.object(
                local_showdown_module.subprocess, name, side_effect=AssertionError("no process may be started")
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="ascii")

    def _repo(self, head: str, *, name: str = "checkout") -> Path:
        root = self.tmp / name
        self._write(root / ".git" / "HEAD", head)
        return root

    def read(self, root) -> object:
        return local_showdown_module.checkout_simulator_revision(root)

    def test_detached_head(self) -> None:
        self.assertEqual(self.read(self._repo(self.SHA + "\n")), self.SHA)

    def test_symbolic_ref_to_a_loose_ref(self) -> None:
        root = self._repo("ref: refs/heads/main\n")
        self._write(root / ".git" / "refs" / "heads" / "main", self.SHA + "\n")
        self.assertEqual(self.read(root), self.SHA)

    def test_symbolic_ref_through_packed_refs(self) -> None:
        root = self._repo("ref: refs/heads/main\n")
        self._write(root / ".git" / "packed-refs",
                    "# pack-refs with: peeled fully-peeled sorted \n"
                    f"{self.OTHER} refs/heads/other\n{self.SHA} refs/heads/main\n^{self.OTHER}\n")
        self.assertEqual(self.read(root), self.SHA)

    def test_a_loose_ref_wins_over_packed_refs(self) -> None:
        root = self._repo("ref: refs/heads/main\n")
        self._write(root / ".git" / "refs" / "heads" / "main", self.OTHER + "\n")
        self._write(root / ".git" / "packed-refs", f"{self.SHA} refs/heads/main\n")
        self.assertEqual(self.read(root), self.OTHER)

    def test_linked_worktree_gitdir_file_and_commondir(self) -> None:
        common = self.tmp / "main" / ".git"
        self._write(common / "refs" / "heads" / "feature", self.SHA + "\n")
        worktree_git = common / "worktrees" / "wt"
        self._write(worktree_git / "HEAD", "ref: refs/heads/feature\n")
        self._write(worktree_git / "commondir", "../..\n")
        for gitdir in (str(worktree_git), "../main/.git/worktrees/wt"):
            with self.subTest(gitdir=gitdir):
                root = self.tmp / "wt"
                self._write(root / ".git", f"gitdir: {gitdir}\n")
                self.assertEqual(self.read(root), self.SHA)

    def test_a_ref_climbing_out_of_refs_is_refused_even_when_its_target_exists(self) -> None:
        # Each target is a readable file holding a valid object name, so only the `..` refusal
        # stops the reader from following the ref outside the refs tree.
        for head, target in (
            ("ref: refs/../outside\n", ("outside",)),
            ("ref: refs/heads/../../outside\n", ("outside",)),
            ("ref: refs/heads/../main\n", ("refs", "main")),
        ):
            with self.subTest(head=head.strip()):
                root = self._repo(head, name="climb-" + str(len(target)) + "-" + str(head.count("..")))
                # The directories the ref climbs through exist, so the path would resolve.
                (root / ".git" / "refs" / "heads").mkdir(parents=True, exist_ok=True)
                self._write(root / ".git" / Path(*target), self.SHA + "\n")
                self.assertIsNone(self.read(root))

    def test_missing_git_directory(self) -> None:
        root = self.tmp / "plain"
        root.mkdir()
        self.assertIsNone(self.read(root))
        self.assertIsNone(self.read(self.tmp / "absent"))

    def test_fail_closed_shapes(self) -> None:
        cases = {
            "garbage head": ("not a ref\n", {}),
            "short object name": (self.SHA[:12] + "\n", {}),
            "upper-case object name": (self.SHA.upper() + "\n", {}),
            "sha-256 object name": ("a" * 64 + "\n", {}),
            "symbolic ref to a missing ref": ("ref: refs/heads/main\n", {}),
            "ref outside refs/": ("ref: HEAD\n", {}),
            "ref escaping the git directory": ("ref: refs/../../outside\n", {"../outside": self.SHA + "\n"}),
            "loose ref holding garbage": ("ref: refs/heads/main\n", {"refs/heads/main": "oops\n"}),
            "malformed packed-refs line": ("ref: refs/heads/main\n", {"packed-refs": f"{self.SHA}\n"}),
            "duplicate packed ref": ("ref: refs/heads/main\n",
                                     {"packed-refs": f"{self.SHA} refs/heads/main\n{self.OTHER} refs/heads/main\n"}),
            "oversized loose ref": ("ref: refs/heads/main\n", {"refs/heads/main": self.SHA + "\n" + " " * 70000}),
            "ref cycle": ("ref: refs/heads/a\n", {"refs/heads/a": "ref: refs/heads/b\n",
                                                   "refs/heads/b": "ref: refs/heads/a\n"}),
        }
        for index, (label, (head, files)) in enumerate(cases.items()):
            with self.subTest(case=label):
                root = self._repo(head, name=f"case{index}")
                for relative, text in files.items():
                    self._write(root / ".git" / relative, text)
                self.assertIsNone(self.read(root))

    def test_fail_closed_gitdir_files(self) -> None:
        for index, text in enumerate(("", "gitdir:\n", "worktree: elsewhere\n", "gitdir: /nonexistent/path\n")):
            with self.subTest(text=text):
                root = self.tmp / f"gitfile{index}"
                self._write(root / ".git", text)
                self.assertIsNone(self.read(root))
        common = self.tmp / "m" / ".git"
        worktree_git = common / "worktrees" / "wt"
        self._write(worktree_git / "HEAD", "ref: refs/heads/feature\n")
        self._write(worktree_git / "commondir", "../../missing\n")
        root = self.tmp / "badcommon"
        self._write(root / ".git", f"gitdir: {worktree_git}\n")
        self.assertIsNone(self.read(root))

    def test_env_construction_starts_no_process(self) -> None:
        root = self._repo(self.SHA + "\n")
        env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=str(root), set_belief_source=False))
        self.assertEqual(env._simulator_revision, self.SHA)
        self.assertEqual(env._belief_engine.simulator_revision, self.SHA)

if __name__ == "__main__":
    unittest.main()
