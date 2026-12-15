"""Leaf-vs-reality differential for the leaf observation path (PR #730
review gate — the only harness that exercises evolve-on-change, the delta
families, per-branch recompute, and self-order evolution; the depth-0
root-parity gate structurally cannot fire any of them).

Per same-seat decision boundary (row n -> row n+1) of a golden corpus v2
fold sidecar:

1. reconstruct the engine world at row n from the recorded public payload +
   TRUE teams (the fidelity harness's machinery: true-team override,
   publicly-derivable recharge/Truant flags);
2. drive the RECORDED joint actions round by round through
   ``pokezero_search.branch_events`` and select the enumerated branch
   consistent with what actually happened (post-state + realized action
   order matching — ``fidelity_gate_events`` verbatim);
3. advance a FRESH copy of row n's recorded fold state over the synthesized
   lines, apply row n+1's annotation overlay, evolve the self-team display
   order (Showdown switch-swap semantics), and ``encode_leaf`` the reached
   engine state at the accumulated turn;
4. byte-diff all five observation arrays against ROW N+1's recorded golden
   arrays.

Classification discipline (every family counted, none averaged away):

- ``state``      — MUST-MATCH engine-state-derived cells; any entry is a
                   defect (this class gates the exit code);
- ``fold``       — transition-block / tendency / pinned cells: inherits the
                   fidelity gate's documented (b)/(c) classes (damage-roll
                   collapse envelopes, merged no-op branches, ...);
- ``epistemic``  — belief facts + opponent-team membership: row n+1 saw new
                   REVEALS; the leaf path root-freezes the epistemic surface
                   per world BY DESIGN (column map);
- ``engine_pp_model`` — PP columns diverging within the SAME revealed set:
                   residual PP-count mismatches after the line-replay fix
                   (LeafMeta::move_charges replays the parser's charging
                   rules; the engine's own DecrementPP only fires below
                   10 PP — column map F3). A PP/validity cell whose bucket
                   VALIDITY bit also flipped is the root-frozen revealed
                   set / bucket composition meeting new reveals and counts
                   as ``epistemic``; transform-tagged PP cells count as
                   ``engine_model`` (copied 5-PP instance moves);
- ``engine_roll`` — damage-roll collapse envelopes: HP fractions, substitute
                   breaks, pinch-berry thresholds (fidelity class b);
- ``engine_model`` — tagged vendored-engine deviations (Transform empty
                   delta, Encore volatile not applied, recharge consumed a
                   ply early, Baton-Passed saved moves, in-branch screen
                   set-turns);
- ``ledger_skew`` — recorded production inconsistencies (ledger condition
                   strings keep stale status suffixes through cures);
- ``turn``       — field-token turn count (defect class alongside ``state``).

Usage:
    PYTHONPATH=src python scripts/leaf_vs_reality.py \
        --corpus corpus/golden-v2 [--corpus corpus/golden-v2-scenarios] \
        --tables corpus/encoder_tables.json [--json report.json]
"""

from __future__ import annotations

from collections import Counter

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from pokezero.local_showdown import default_showdown_root  # noqa: E402
from pokezero.search_world import require_undeclared_environment  # the crate's world only
require_undeclared_environment('scripts/leaf_vs_reality.py', showdown_root=default_showdown_root())
import pokezero_search  # noqa: E402

from pokezero.dex import load_showdown_dex, normalize_id  # noqa: E402
from pokezero.env import BattleStartOverride  # noqa: E402
from pokezero import replay_rules as rr  # noqa: E402
from pokezero.engine_world import (  # noqa: E402
    EngineWorldUnsupported,
    battle_spec_from_payload,
    hidden_power_engine_id,
    unpack_team,
)
from pokezero.golden_corpus import GOLDEN_ARRAY_FIELDS, load_golden_corpus  # noqa: E402
from pokezero.local_showdown import DEFAULT_SHOWDOWN_ROOT  # noqa: E402
from pokezero.poke_engine_adapter import build_poke_engine_state  # noqa: E402

from fidelity_gate_events import (  # noqa: E402
    anchor_observation_metadata,
    production_recharging_slots,
    branch_matches_target,
    candidate_action_actors,
    chosen_candidate,
    load_corpus,
    payload_side_target,
    realized_action_actors,
    truant_loaf_slots,
)
# PRE-EXISTING BREAK, fixed here: `TOKEN_BLOCKS` was renamed FIXED_TOKEN_BLOCKS by the V3
# history trim (ffc2723f) and this import was never updated, so THIS ENTIRE GATE has been
# unimportable — not merely failing, unrunnable — since that commit. The name was never used
# in this module, so dropping it is the whole fix. Worth stating plainly because the accepted-
# divergences ledger claims `state`/`turn` are "pinned at ZERO by the gate's exit code": that
# claim has been vacuous for as long as the gate could not start.
from leaf_root_parity import bitwise_equal, block_of, column_names  # noqa: E402
from differential_denominator import check_denominator, gate as denominator_gate

# Column families that are EXPECTED to diverge one boundary ahead, with the
# reason each is expected (kept explicit — the honest-classification rule).
EPISTEMIC_PREFIXES = (
    "CATEGORY_BELIEF_",
    # Alias of the first belief-ability bucket column in the exported layout.
    "CATEGORY_FIXED_COUNT",
    "NUMERIC_POSSIBLE_",
    "NUMERIC_REVEALED_",
    "NUMERIC_CANDIDATE_SET_COUNT",
    "NUMERIC_UNCERTAINTY",
    "NUMERIC_EXPECTED_",
)
PP_COLUMNS = ("NUMERIC_MOVE_PP_FRACTION", "NUMERIC_OPP_MOVE_PP")
# Timed side-condition duration columns: a condition SET during the branch
# has no set-turn (column map: documented approximation).
TIMED_COLUMNS = (
    "NUMERIC_SELF_REFLECT_TURNS",
    "NUMERIC_OPP_REFLECT_TURNS",
    "NUMERIC_SELF_LIGHT_SCREEN_TURNS",
    "NUMERIC_OPP_LIGHT_SCREEN_TURNS",
    "NUMERIC_SELF_SAFEGUARD_TURNS",
    "NUMERIC_OPP_SAFEGUARD_TURNS",
    "NUMERIC_SELF_MIST_TURNS",
    "NUMERIC_OPP_MIST_TURNS",
)


def offset_column_names(tables: Mapping[str, Any]) -> dict[str, dict[int, str]]:
    """Column-index -> name maps with OFFSET bucket families resolved
    (`NUMERIC_OPP_MOVE_PP_OFFSET+k`, `CATEGORY_BELIEF_MOVE_OFFSET+k`, ...)."""

    layout = tables["layout"]
    names = column_names(tables)
    buckets = layout["belief_buckets"]
    cat_ranges = (
        ("CATEGORY_BELIEF_ABILITY_OFFSET", buckets["ability"]),
        ("CATEGORY_BELIEF_ITEM_OFFSET", buckets["item"]),
        ("CATEGORY_BELIEF_MOVE_OFFSET", buckets["move"]),
        ("CATEGORY_VOLATILE_OFFSET", layout["volatile_bucket_count"]),
    )
    num_ranges = (
        ("NUMERIC_OPP_MOVE_PP_OFFSET", buckets["move"]),
        ("NUMERIC_OPP_MOVE_PP_VALID_OFFSET", buckets["move"]),
        (
            "NUMERIC_STAT_WEATHER_REVEAL_OFFSET",
            2 * len(layout["constants"]["weather_reveal_order"]),
        ),
    )
    for kind, ranges in (("categorical_ids", cat_ranges), ("numeric_features", num_ranges)):
        columns = layout[
            "categorical_columns" if kind == "categorical_ids" else "numeric_columns"
        ]
        for base_name, width in ranges:
            base = columns.get(base_name)
            if base is None:
                continue
            for k in range(int(width)):
                names[kind].setdefault(base + k, f"{base_name}+{k}")
    return names


# The v4 k0 feature pack's ROOT-FROZEN columns. The leaf lane writes these from the root's
# observation_metadata and never re-derives them, so at depth > 0 they describe the root, not
# the leaf. They are listed rather than prefix-matched because they do not share one: the
# alternative is a prefix rule that silently adopts future columns it was never reasoned about.
#
# Why frozen rather than fixed: the hazard pair encodes the gen3 grounding rule (Levitate, Flying,
# Air Balloon-less gen3 semantics, unrevealed-slot accounting), and re-deriving that rule in Rust
# is the duplication this design deliberately refuses — a second implementation that drifts is
# worse than a stale-but-consistent one. The matchup pair is the opposite case: its data DOES
# exist at the leaf (fold.rs::matchup_counters is branch-advanced, keyed by (side, species,
# facing)), so it is frozen only because it is not yet surfaced through ProductsData. That one is
# a genuine follow-up, not a permanent divergence.
#
# A1 (forced recharge) is SPLIT BY SIDE and is not listed here, because it rides the
# CATEGORY_VOLATILE_* bag as `volatile:mustrecharge` rather than owning a column — listing it
# would mean sweeping every other volatile into the class too.
#   - OPPONENT side: LIVE. It was the one pack member that did not merely go stale at a leaf but
#     contradicted the same observation's action surface, which reads the MUSTRECHARGE volatile
#     live; leaf.rs refreshes opponent_must_recharge from the branch's own volatile_statuses.
#   - SELF side: STILL ROOT-FROZEN IN leaf.rs, but the reason it was frozen is gone. The freeze
#     was correct only because `engine_search.py::_recharging_slots` never returned our own slot,
#     so deriving the flag from volatile_statuses would have written False at depth 0 for a
#     genuinely recharging self mon and REGRESSED root/leaf parity. _recharging_slots is now
#     SYMMETRIC: it locks our slot from the parser's `self_must_recharge`, the same tracker that
#     feeds the opponent side. The root world therefore carries the volatile, and the depth-0
#     regression the freeze avoided can no longer happen. Making the leaf side live is a
#     rust-side change and is NOT done here — but it is now unblocked, and the gates below can
#     hold it honest, which they could not before.
# NOTE for anyone testing this area: the four gates USED to derive `recharging` for BOTH slots
# from the recorded chosen candidate, which seeded each gate's world from the very thing it was
# checking — so they would ratify a self-side write rather than catch it. They now use
# fidelity_gate_events.production_recharging_slots, which mirrors _recharging_slots and reads the
# parser tracker. Shown end-to-end in reports/c141_recharge_gate_injection_proof.md -- and read
# its limits section, because the result is narrower than the headline: the pre-task-4 gates
# also caught 4 of the 5 rows, and the whole signal lives in one battle of twelve.
# Independence from the recorded action is the property that lets them catch a
# bad write; symmetry is what keeps the two boundaries MEASURED. Both are needed and they are
# different properties. See tests/test_recharge_gate_derivation.py.
# The matchup pair, written from the fold since `matchup_counters` reached `ProductsData`. It used
# to sit in V4_ROOT_FROZEN_PACK_COLUMNS below, which was never a designed freeze -- the counters
# lived in the fold but were not carried on ProductsData, so the leaf fell through to the root
# row's `opponent_matchup_switch_evidence`.
#
# It is NOT in an excuse class and it is NOT gated by raw count either: a leaf fold advanced over
# synthesized lines can legitimately count an event reality did not, which is the documented `fold`
# class. What is gated is the RELATIONSHIP that made surfacing correct -- measured over a 12-game
# v4 corpus at 1271 boundaries, every boundary where the matchup pair diverges is also one where
# the ALREADY-live tendency triple diverges (4 and 4, a 1:1 set match). A regression to the frozen
# behaviour breaks that instantly: the pair went to 380 + 194 divergent boundaries while the
# tendency columns stayed at 4. So `matchup_excess` = boundaries where the pair diverges and no
# live tendency column does, and that gates the exit code.
#
# KNOWN false-positive class, and the reason the gate has an ALLOWANCE rather than a zero
# threshold. The matchup table is strictly finer-grained than the marginal that excuses it, so a
# marginal can agree while a facing-level cell disagrees: if reality switches our active BEFORE
# their attack and the synthesized branch orders it after -- the ordering ambiguity this harness
# already classes as `fold` -- then `stayed_and_attacked` is +1 in both while the cell moves from
# (theirs, old active) to (theirs, new active). The unit test
# `test_the_pair_is_conditioned_on_which_of_OUR_mons_is_active` is that exact shape. It did not
# fire on 12 games; it is not structurally impossible.
#
# An earlier revision documented that class as expected AND hard-failed on excess > 0. Independent
# review pointed out those are incompatible: the first legitimate facing-ordering divergence turns
# the harness red with the committed docs saying "expected", which is how a gate ends up disabled.
# So the discriminator this prose names -- MAGNITUDE, ones against hundreds -- is what gates; see
# `matchup_excess_allowance` below.
#
# Deliberately keyed per BOUNDARY, not per (boundary, token): the looser excuse is the right side
# to err on given the false-positive class above, and a regression is not remotely close to the
# margin either way.
V4_MATCHUP_PAIR_COLUMNS = frozenset(
    {"NUMERIC_MON_SWITCHED_VS_ACTIVE", "NUMERIC_MON_STAYED_VS_ACTIVE"}
)

# ONE chosen RATE: 1.25% of the boundaries actually compared, floored at 1 and capped at 16.
#
# Only the upper bound is measured. A desurfacing regression puts excess at 425 of 1271 boundaries,
# i.e. 33%, so 1.25% sits 26x under the signal it must catch. The lower bound is UNCONSTRAINED:
# observed noise is 0, so any positive rate is trivially "above the noise" and 1.25% has exactly as
# much evidence behind it as 0.3% or 3%.
#
# Stated as a rate rather than as two constants because the earlier two-constant framing was
# circular -- 80 was picked so the 12-game corpus landed just under the ceiling, and the ceiling was
# then cited as the reason 80 was safe. The ceiling does not bind below 1280 compared boundaries, so
# on every corpus in use today the two collapse to one; it exists only to stop the rate running away
# on a very large corpus.
#
# Why a rate at all: `excess <= matchup_divergent_boundaries <= compared`, so a FIXED allowance makes
# the arm structurally incapable of firing on a small corpus -- point the harness at the 3-boundary
# committed sample with the surface fully reverted and a flat 16 returns a pass for a totally
# desurfaced encoder. Taking `max` over corpora stops sum-dilution but not SHARD-dilution: split one
# corpus into 40 pieces and a flat allowance is dead on every piece.
MATCHUP_EXCESS_ALLOWANCE = 16
MATCHUP_EXCESS_BOUNDARIES_PER_UNIT = 80


def matchup_excess_allowance(compared_boundaries: int) -> int:
    """Tolerated excess for a run that COMPARED `compared_boundaries` boundaries.

    952 compared -> 11 (against a measured 425 when regressed); 3 -> 1, so a total regression on the
    committed sample still fires. Never 0: that would re-create the zero-threshold incoherence this
    allowance exists to remove.

    Takes boundaries COMPARED rather than boundaries contained, because a skipped boundary cannot
    contribute to excess and sizing the allowance by corpus size would credit capacity that does not
    exist.
    """
    return max(
        1,
        min(
            MATCHUP_EXCESS_ALLOWANCE,
            compared_boundaries // MATCHUP_EXCESS_BOUNDARIES_PER_UNIT,
        ),
    )

# The already-live twin on the same tokens, from the same fold, 1/64 instead of 1/8.
#
# All THREE members of the triple, including NUMERIC_MON_TURNS_ACTIVE_TOTAL. An earlier revision
# excluded it on the stated grounds that including it "would loosen the subset from 4 to 95 and let
# most of a full regression through". That arithmetic is wrong, and independent review caught it:
# the frozen build puts 471 boundaries in the matchup set, so widening the excuse set to 95 cannot
# take excess below ~376. Measured rather than bounded: frozen excess is 470 with the two paired
# counters and 425 with all three -- both enormous against a surfaced excess of 0, which is
# unchanged either way because the surfaced 4 is a subset of both excuse sets.
#
# So the exclusion bought no detection and cost false-alarm headroom on the sibling MOST likely to
# co-occur with a real false positive: TURNS_ACTIVE_TOTAL diverges on 91 of 1271 boundaries (7%),
# which is direct evidence that the leaf fold's per-mon occupant attribution is routinely off
# against reality here -- and occupant attribution is what the matchup cell's `facing` key is
# derived from.
V4_LIVE_TENDENCY_COLUMNS = frozenset(
    {
        "NUMERIC_MON_SWITCHED_BEFORE_ATTACK",
        "NUMERIC_MON_STAYED_AND_ATTACKED",
        "NUMERIC_MON_TURNS_ACTIVE_TOTAL",
    }
)

V4_ROOT_FROZEN_PACK_COLUMNS = frozenset(
    {
        "NUMERIC_TRUANT_LOAF",
        "NUMERIC_LAST_DAMAGE_DEALT",
        "NUMERIC_LAST_DAMAGE_TAKEN",
        "NUMERIC_SELF_HAZARD_CREDIT",
        "NUMERIC_OPP_HAZARD_CREDIT",
        "NUMERIC_SELF_HAZARD_EXPECTED",
        "NUMERIC_OPP_HAZARD_EXPECTED",
        "NUMERIC_SELF_ITEMS_REMOVED_CREDIT",
        "NUMERIC_OPP_ITEMS_REMOVED_CREDIT",
        "NUMERIC_CHOICE_LOCKED",
        "NUMERIC_ITEM_SWAPPED",
        "CATEGORY_LAST_USED_MOVE",
        "CATEGORY_TRACED_ABILITY",
    }
)


def classify(
    array: str,
    block: str,
    column: str,
    opp_membership: bool,
    tags: set[str],
    reveal_pp: bool = False,
) -> str:
    # BEFORE the fold prefix rule on purpose, and it still is, for the reason the rule was
    # written: the matchup pair is named NUMERIC_MON_*, so the prefix would sweep it into `fold`
    # by name coincidence, and being accidentally accepted is how a divergence stops being
    # reviewed. It IS fold-derived at the leaf now, so `fold` would be the right class for the
    # wrong reason -- it gets its own label instead, and `matchup_excess` below gates it.
    if column in V4_MATCHUP_PAIR_COLUMNS:
        return "matchup_fold"
    if column in V4_ROOT_FROZEN_PACK_COLUMNS:
        return "root_frozen_pack"
    if block == "transition" or column.startswith(
        ("NUMERIC_STAT_", "NUMERIC_MON_", "NUMERIC_TIER2_")
    ):
        return "fold"
    if opp_membership:
        return "epistemic"
    if column.startswith(EPISTEMIC_PREFIXES):
        return "epistemic"
    if reveal_pp:
        # The bucket's VALIDITY bit or MOVE-identity cell flipped alongside:
        # the divergence is the ROOT-FROZEN revealed-move set / bucket
        # composition meeting row n+1's new reveals (epistemic by design),
        # not a PP-count error — only same-revealed-set same-bucket PP
        # mismatches are the engine_pp class.
        return "epistemic"
    if "curestatus" in tags and column == "CATEGORY_SECONDARY" and block in (
        "self_team",
        "opponent_team",
    ):
        # Ledger condition strings keep stale status suffixes through cures
        # (recorded production skew; see the tag).
        return "ledger_skew"
    if "item_boost" in tags and column.startswith("NUMERIC_BOOST_"):
        # Pinch-berry boosts are roll-threshold-dependent (see the tag).
        return "engine_roll"
    if "transform" in tags or "recharge" in tags or "encore" in tags or "baton_pass" in tags:
        # Transform: the gen3 engine's Transform is an empty delta (world
        # construction fail-closes on transformed roots for the same reason).
        # Recharge: the engine consumes the recharge one ply early on
        # faint-replacement plies (documented deviation). Encore: the engine
        # does not apply the Encore volatile from a branch (root encore
        # states fail-close as encore_move_unknown). Checked BEFORE the PP
        # class: each of these corrupts the whole action/PP surface (copied
        # 5-PP instance moves, the recharge pseudo-request, a Baton-Passed
        # saved move that never resolves engine-side), so tagged PP cells are
        # the engine-model deviation, not PP-tracking errors.
        return "engine_model"
    if "merged_outcome" in tags and column.startswith(PP_COLUMNS):
        # The PARSER charges PP for a |move| line reality replaced with
        # |cant| (or vice versa) — the merged no-op outcome ambiguity
        # (insufficiency #1), not a PP-tracking error. Scoped to PP columns
        # only: other cells on such boundaries keep their own classes.
        return "engine_model"
    if column.startswith(PP_COLUMNS):
        return "engine_pp_model"
    if column in TIMED_COLUMNS:
        return "engine_model"
    if column in ("NUMERIC_HP_FRACTION", "NUMERIC_SUB_HP_FRACTION"):
        # Damage-roll collapse: the engine prices one representative roll;
        # reality rolled elsewhere in the envelope (fidelity class b).
        return "engine_roll"
    if column in ("NUMERIC_TURN_COUNT",):
        return "turn"
    return "state"


def engine_move_string_for(
    candidate: Mapping[str, Any], side_moves: list[str], side_species: list[str]
) -> str | None:
    """`fidelity_gate_events.engine_move_string` (kept import-stable)."""

    from fidelity_gate_events import engine_move_string

    return engine_move_string(candidate, side_moves, side_species)


def drive_pair(
    *,
    corpus: Mapping[str, Any],
    battle_id: str,
    seat: str,
    row_n: Mapping[str, Any],
    row_next: Mapping[str, Any],
    dex,
    history_lines: list[str],
    tables_json: str,
    observation_schema_version: str,
) -> tuple[str, Any]:
    """Returns (status, payload). status='ok' payload=(buffers, turn); else a
    skip reason string."""

    games = corpus["games"]
    decisions = corpus["decisions"]
    game = games[battle_id]
    true_teams = game.get("true_teams") or {}
    packed = {slot: (true_teams.get(slot) or {}).get("packed") for slot in ("p1", "p2")}
    if not packed["p1"] or not packed["p2"]:
        return "skip:no_true_teams", None
    round_n = row_n["decision_round_index"]
    round_next = row_next["decision_round_index"]
    anchor = decisions.get((battle_id, round_n, seat))
    if anchor is None:
        return "skip:no_anchor_row", None
    payload = anchor.get("public_materialization")
    if not isinstance(payload, Mapping):
        return "skip:no_payload", None

    teams = {slot: unpack_team(packed[slot]) for slot in ("p1", "p2")}
    party_display = {slot: [mon.species for mon in teams[slot]] for slot in ("p1", "p2")}

    # PRODUCTION's derivation, not the recorded candidate's. Deriving `recharging` from the
    # chosen action seeded this gate's world from the thing the gate is checking, so the world
    # could only ever agree -- the "would ratify a symmetric write rather than catch a bad one"
    # warning that leaf.rs and leaf_vs_reality.py both carry. See
    # fidelity_gate_events.production_recharging_slots.
    recharging = production_recharging_slots(
        anchor_observation_metadata(decisions.get((battle_id, round_n, seat))),
        seat,
    )
    truant = truant_loaf_slots(history_lines, payload, teams)

    override = BattleStartOverride(player_teams={"p1": packed["p1"], "p2": packed["p2"]})
    try:
        # poke-engine / pokezero_search leaf-vs-reality is April (champion) by construction.
        world = battle_spec_from_payload(
            payload,
            override,
            dex=dex,
            approximate_sleep_turns=True,
            approximate_substitute_health=True,
            recharging_slots=tuple(recharging),
            truant_slots=tuple(truant),
            simulator_revision=rr.CHAMPION_REVISION,
            replay_rules=rr.described_rules(rr.CHAMPION_REVISION),
        )
        state = build_poke_engine_state(world.spec)
    except EngineWorldUnsupported as error:
        return f"skip:world_unsupported:{error.reason}", None
    except Exception:  # noqa: BLE001
        return "skip:world_error", None

    def active_move_ids(row: Mapping[str, Any], slot: str) -> list[str]:
        active = payload_side_target(row.get("public_materialization") or {}, slot)
        mons = teams[slot]
        if active is not None:
            matching = [m for m in mons if normalize_id(m.species) == active["species"]]
            if matching:
                mons = matching
        moves = []
        for mon in mons:
            for move in mon.moves:
                move_id = normalize_id(move)
                if move_id.startswith("hiddenpower"):
                    try:
                        move_id = hidden_power_engine_id(move_id, mon.ivs)
                    except Exception:  # noqa: BLE001
                        pass
                moves.append(move_id)
        return moves

    root_state_str = state.to_string()
    state_str = root_state_str
    turn = int(payload.get("turn") or 0)
    synthesized: list[str] = []
    lossy_tags: list[str] = []
    pre_hp: dict[str, int | None] = {
        slot: (payload_side_target(payload, slot) or {}).get("hp") for slot in ("p1", "p2")
    }

    for round_index in range(round_n, round_next):
        moves = {}
        for slot in ("p1", "p2"):
            row = decisions.get((battle_id, round_index, slot))
            if row is None:
                moves[slot] = "none"
                continue
            candidate = chosen_candidate(row)
            if candidate is None:
                return "skip:no_candidate", None
            move = engine_move_string_for(
                candidate, active_move_ids(row, slot), party_display[slot]
            )
            if move is None:
                return "skip:action_unmapped", None
            moves[slot] = move
        ctx = json.dumps(
            {"p1": party_display["p1"], "p2": party_display["p2"], "turn": turn}
        )
        try:
            report = json.loads(
                pokezero_search.branch_events(
                    state_str, moves["p1"], moves["p2"], ctx, True, True
                )
            )
        except ValueError:
            return "skip:branch_events_error", None
        target_payload = None
        for slot in (seat, "p1", "p2"):
            row = decisions.get((battle_id, round_index + 1, slot))
            if row is not None:
                target_payload = row.get("public_materialization")
                break
        if not isinstance(target_payload, Mapping):
            return "skip:no_target_payload", None
        targets = {slot: payload_side_target(target_payload, slot) for slot in ("p1", "p2")}
        def faint_pattern_ok(branch: Mapping[str, Any]) -> bool:
            # The fidelity matcher's roll-scaled HP tolerance can conflate a
            # KO'd active with a barely-alive one (0 vs 1 HP within the
            # envelope) — an OBSERVATION diff cares about exactly that bit,
            # so require faint-pattern equality per side.
            for slot in ("p1", "p2"):
                target = targets.get(slot)
                if target is None or target.get("hp") is None:
                    continue
                post_hp = ((branch.get("post") or {}).get(slot) or {}).get("active_hp")
                if post_hp is None:
                    return False
                if (post_hp <= 0) != (int(target["hp"]) <= 0):
                    return False
            return True

        matches = [
            branch
            for branch in report["branches"]
            if branch.get("post_state")
            and branch_matches_target(branch.get("post") or {}, targets, party_display, pre_hp)
            and faint_pattern_ok(branch)
        ]
        if not matches:
            return "skip:no_branch_match", None
        if len(matches) > 1:
            realized = realized_action_actors(row_next.get("event_slice") or (), turn)
            if realized:
                ordered = [
                    b for b in matches if candidate_action_actors(b["events"]) == realized
                ]
                if ordered:
                    matches = ordered
        matches.sort(key=lambda b: -float(b.get("percentage") or 0.0))
        branch = matches[0]
        synthesized.extend(branch["events"])
        lossy_tags.extend(branch.get("lossy") or ())
        state_str = branch["post_state"]
        for slot in ("p1", "p2"):
            pre_hp[slot] = (branch.get("post") or {}).get(slot, {}).get("active_hp")
        if branch.get("turn_completed"):
            turn += 1

    if lossy_tags:
        return "skip:lossy_render", None

    row_inputs = {
        "battle_id": anchor.get("battle_id"),
        "battle_seed": anchor.get("battle_seed"),
        "format_id": anchor.get("format_id"),
        "player_id": anchor.get("player_id"),
        "observation_schema_version": observation_schema_version,
        "observation_metadata": anchor.get("observation_metadata"),
        "public_materialization": payload,
    }
    ctx = json.dumps(
        {
            "p1": list(world.party_species["p1"]),
            "p2": list(world.party_species["p2"]),
            "turn": int(payload.get("turn") or 0),
        }
    )
    try:
        encoder = pokezero_search.LeafEncoder(
            tables_json, json.dumps(row_inputs, sort_keys=True), ctx, root_state_str
        )
        fold = pokezero_search.FoldState.from_payload(row_n["fold_state"])
        fold.advance_in_place(synthesized)
        overlay = row_next.get("annotation_overlay") or {}
        if overlay:
            fold.apply_annotations_in_place({int(k): tuple(v) for k, v in overlay.items()})
        buffers = encoder.encode_leaf(state_str, fold, turn, synthesized)
    except Exception as error:  # noqa: BLE001
        return f"skip:encode_error:{type(error).__name__}", None
    tags = set()
    # Transform anywhere in the game so far (reality's lines, not ours: the
    # gen3 engine's Transform is an empty delta — the leaf Ditto never
    # transforms, which is exactly why world construction fail-closes on
    # transformed ROOT states; boundaries inside a transformed game inherit
    # the same engine-model gap).
    if any(
        "|-transform|" in line
        for source in (synthesized, history_lines, row_next.get("event_slice") or ())
        for line in source
    ):
        tags.add("transform")
    # In-branch Encore: the vendored gen3 engine does not apply the Encore
    # volatile from a branch (world construction fail-closes on ROOT encore
    # states for the same reason: encore_move_unknown).
    if any(
        "|Encore" in line
        for source in (synthesized, row_next.get("event_slice") or ())
        for line in source
    ):
        tags.add("encore")
    # Baton Pass in the driven span: a pivot's saved move never resolves
    # after the replacement in the vendored engine (known fail-soft,
    # belief_edge_case_matrix) — e.g. Spikes committed behind a Baton Pass
    # never lands on the engine side.
    if any(
        "Baton Pass" in line
        for source in (synthesized, row_next.get("event_slice") or ())
        for line in source
    ):
        tags.add("baton_pass")
    # An item-triggered boost in reality's span (pinch berries): whether the
    # berry fires is damage-roll-dependent (25% threshold) and the collapsed
    # engine roll can miss it.
    if any(
        "|-boost|" in line and "[from] item:" in line
        for line in (row_next.get("event_slice") or ())
    ):
        tags.add("item_boost")
    # A |-curestatus| in reality's span: the belief ledger's CONDITION string
    # keeps the stale status suffix through cures (Refresh/Heal Bell — the
    # recorded production skew the root-parity gate also documents), so
    # status-derived cells for the cured mon reproduce the LEDGER, which the
    # engine-derived leaf legitimately disagrees with.
    if any(
        "|-curestatus|" in line
        for line in (row_next.get("event_slice") or ())
    ):
        tags.add("curestatus")
    # Merged no-op outcome ambiguity (insufficiency #1): the engine merges a
    # fully-paralyzed turn, a missed move, and a failed move into ONE branch
    # when the deltas coincide; the renderer picks the dominant-mass cause,
    # and when reality took the minority outcome the |cant| structure differs
    # — the PARSER charges PP for a |move| line the reality stream replaced
    # with |cant| (or vice versa). Detected by comparing per-actor |cant|
    # counts between the synthesized lines and reality's slice.
    def cant_counts(lines) -> Counter:
        return Counter(
            line.split("|")[2] for line in lines if str(line).startswith("|cant|")
        )

    if cant_counts(synthesized) != cant_counts(row_next.get("event_slice") or ()):
        tags.add("merged_outcome")
    # A recharge request at the target boundary: the engine consumes the
    # recharge one ply early on faint-replacement plies (documented engine
    # deviation, docs/crate_search_design.md fidelity findings), so recharge
    # legality/turn shape can diverge.
    target_row = corpus["decisions"].get(
        (battle_id, row_next["decision_round_index"], seat)
    )
    if target_row is not None and any(
        candidate.get("kind") == "move"
        and normalize_id(str(candidate.get("move_id") or "")) == "recharge"
        for candidate in (target_row.get("observation_metadata") or {}).get(
            "action_candidates"
        )
        or ()
    ):
        tags.add("recharge")
    return "ok", (buffers, turn, tags)


def anchor_observation_schema(golden_rows, battle_id: str, row_n, seat: str) -> str:
    """The OBSERVATION schema the anchor row was encoded at.

    Deliberately not defaulted to the tables' own schema version: the encoder compares this
    against the table layout and a self-derived value would make that guard vacuous. Missing
    means "", which the guard rejects — the honest outcome, and now a visible one.
    """
    golden = golden_rows.get((battle_id, row_n["decision_round_index"], seat))
    return "" if golden is None else str(golden.observation_schema_version or "")


def gate_exit_code(
    defect_rows: int, matchup_excess_rows: int, allowance: int = MATCHUP_EXCESS_ALLOWANCE
) -> int:
    """The exit gate, extracted so the matchup arm is testable without a corpus.

    On any corpus that exercises the matchup columns, `defect_rows` is already nonzero from
    pre-existing state-class divergences (124 on the 12-game v4 corpus), so the matchup arm's
    contribution to the EXIT CODE cannot be observed end-to-end -- only its printed count can.
    Independent review flagged exactly that gap. This function is the whole decision, so
    `tests/test_leaf_vs_reality_gate.py` can pin it directly.

    `state`/`turn` keep a ZERO threshold: any member is a defect. The matchup arm gets an allowance,
    because its documented false-positive class produces excess in the ones while a desurfacing
    regression produces it in the hundreds -- measured 0 surfaced against 425 frozen. The allowance
    is passed in rather than read from the module constant because it scales with the boundaries a
    run actually COMPARED; see `matchup_excess_allowance`.

    Called once PER CORPUS, with that corpus's own excess and allowance, and the verdicts OR'd. An
    earlier revision passed the worst corpus's excess against the tightest corpus's allowance, which
    gates on a cross-product whose halves can come from different corpora and can therefore fail a
    run in which every corpus passed its own threshold.
    """
    if defect_rows != 0:
        return 1
    return 1 if matchup_excess_rows > allowance else 0


def run_corpus(corpus_dir: Path, tables_json: str, tables: Mapping[str, Any]) -> dict[str, Any]:
    raw = load_corpus(corpus_dir)
    golden = load_golden_corpus(corpus_dir)
    golden_rows = {
        (row.battle_id, row.decision_round_index, row.player_id): row
        for row in golden.decision_rows
    }
    dex = load_showdown_dex(DEFAULT_SHOWDOWN_ROOT)
    names = offset_column_names(tables)
    vocab_inv = {v: k for k, v in tables["vocab"]["index"].items()}
    present_column = tables["layout"]["numeric_columns"]["NUMERIC_PRESENT"]
    opp_start, opp_stop = 7, 13
    # Opponent PP bucket geometry (reveal-vs-count discrimination): a PP or
    # validity cell whose bucket's VALIDITY bit also flipped diverges because
    # of the root-frozen revealed set / bucket composition (epistemic), not a
    # PP count.
    num_cols = tables["layout"]["numeric_columns"]
    move_bucket_width = int(tables["layout"]["belief_buckets"]["move"])
    pp_base = num_cols.get("NUMERIC_OPP_MOVE_PP_OFFSET")
    pp_valid_base = num_cols.get("NUMERIC_OPP_MOVE_PP_VALID_OFFSET")

    counts: Counter[str] = Counter()
    class_rows: Counter[str] = Counter()
    # Gate state for the matchup pair; see V4_MATCHUP_PAIR_COLUMNS.
    matchup_boundaries: set[tuple[str, str, int]] = set()
    tendency_boundaries: set[tuple[str, str, int]] = set()
    families: Counter[tuple[str, str, str, str]] = Counter()
    family_examples: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for (battle_id, seat), chain in sorted(raw["fold_chains"].items()):
        history: list[str] = list(chain[0].get("event_slice") or ())
        for row_n, row_next in zip(chain, chain[1:]):
            status, payload = drive_pair(
                corpus=raw,
                battle_id=battle_id,
                seat=seat,
                row_n=row_n,
                row_next=row_next,
                dex=dex,
                history_lines=list(history),
                tables_json=tables_json,
                observation_schema_version=anchor_observation_schema(
                    golden_rows, battle_id, row_n, seat
                ),
            )
            history.extend(row_next.get("event_slice") or ())
            if status != "ok":
                counts[status] += 1
                continue
            # Counted HERE -- after the skip decision, before the comparison runs -- so it is
            # independent of exact/divergent. Deriving it from their sum would make the
            # partition identity unfalsifiable, which is the tautology this harness already
            # shipped once (`compared` was assigned `exact + divergent` and then cited as
            # evidence). An attempt that reaches here and never classifies makes
            # matched + diverged < measured, which is the whole point.
            # NB: counted after the `no_golden_row` skip below, not here -- see that site.
            buffers, _turn, tags = payload
            golden_row = golden_rows.get(
                (battle_id, row_next["decision_round_index"], seat)
            )
            if golden_row is None:
                counts["skip:no_golden_row"] += 1
                continue
            # Counted HERE: after every skip decision including this one, before the
            # comparison. An earlier revision counted above the `no_golden_row` check, which
            # made a benign missing row report as "attempted but never classified" -- a
            # partition break that is really a skip, double-counted into `skipped` as well.
            counts["attempted"] += 1

            # Opponent-membership tokens: revealed between the boundaries.
            want_numeric = numpy.ascontiguousarray(
                golden_row.arrays.numeric_features, dtype="<f8"
            )
            got_numeric = numpy.frombuffer(
                buffers["numeric_features"], dtype="<f8"
            ).reshape(want_numeric.shape)
            membership_tokens = {
                token
                for token in range(opp_start, opp_stop)
                if got_numeric[token, present_column] != want_numeric[token, present_column]
            }
            reveal_buckets: set[tuple[int, int]] = set()
            want_cat = numpy.ascontiguousarray(
                golden_row.arrays.categorical_ids, dtype="<i4"
            )
            got_cat = numpy.frombuffer(buffers["categorical_ids"], dtype="<i4").reshape(
                want_cat.shape
            )
            move_cat_base = tables["layout"]["categorical_columns"].get(
                "CATEGORY_BELIEF_MOVE_OFFSET"
            )
            for token in range(opp_start, opp_stop):
                for k in range(move_bucket_width):
                    valid_flip = pp_valid_base is not None and (
                        got_numeric[token, pp_valid_base + k]
                        != want_numeric[token, pp_valid_base + k]
                    )
                    # The bucket holds a DIFFERENT move (candidate-set
                    # recomposition between the root-frozen belief and row
                    # n+1's): PP cells then compare across different moves.
                    bucket_flip = move_cat_base is not None and (
                        got_cat[token, move_cat_base + k]
                        != want_cat[token, move_cat_base + k]
                    )
                    if valid_flip or bucket_flip:
                        reveal_buckets.add((token, k))

            row_classes: set[str] = set()
            row_families: set[tuple[str, str, str, str]] = set()
            for name, dtype, _ in GOLDEN_ARRAY_FIELDS:
                want = numpy.ascontiguousarray(getattr(golden_row.arrays, name), dtype=dtype)
                got = numpy.frombuffer(buffers[name], dtype=dtype).reshape(want.shape)
                equal = bitwise_equal(got, want)
                if bool(equal.all()):
                    continue
                for position in numpy.argwhere(~equal):
                    if want.ndim == 2:
                        token, column = int(position[0]), int(position[1])
                        colname = names.get(name, {}).get(column, f"col{column}")
                    else:
                        token, column = int(position[0]), -1
                        colname = name
                        if name == "legal_action_mask":
                            token, column = -1, int(position[0])
                            colname = f"action{column}"
                    block = (
                        block_of(token, tables["layout"]["token_count"])
                        if token >= 0
                        else name
                    )
                    opp_membership = (
                        isinstance(token, int) and token in membership_tokens
                    )
                    klass = None
                    if colname.startswith("CATEGORY_VOLATILE"):
                        decoded = {
                            vocab_inv.get(int(got[tuple(int(v) for v in position)])),
                            vocab_inv.get(int(want[tuple(int(v) for v in position)])),
                        }
                        if "volatile:substitute" in decoded:
                            # Substitute presence is roll/approximation-
                            # dependent (approximate sub health + collapsed
                            # rolls decide whether a hit breaks it).
                            klass = "engine_roll"
                    reveal_pp = bool(
                        name == "numeric_features"
                        and token in range(opp_start, opp_stop)
                        and (
                            (
                                pp_base is not None
                                and pp_base <= column < pp_base + move_bucket_width
                                and (token, column - pp_base) in reveal_buckets
                            )
                            or (
                                pp_valid_base is not None
                                and pp_valid_base <= column < pp_valid_base + move_bucket_width
                                and (token, column - pp_valid_base) in reveal_buckets
                            )
                        )
                    )
                    if klass is None:
                        klass = classify(
                            name, block, colname, opp_membership, tags, reveal_pp
                        )
                    family = (klass, name, block, colname)
                    row_classes.add(klass)
                    row_families.add(family)
                    if family not in family_examples:
                        index = tuple(int(v) for v in position)
                        family_examples[family] = {
                            "battle_id": battle_id,
                            "seat": seat,
                            "rounds": [
                                row_n["decision_round_index"],
                                row_next["decision_round_index"],
                            ],
                            "token": token,
                            "column": column,
                            "got": got[index].item(),
                            "want": want[index].item(),
                        }
            if not row_classes:
                counts["exact"] += 1
            else:
                counts["divergent"] += 1
                for klass in row_classes:
                    class_rows[klass] += 1
                for family in row_families:
                    families[family] += 1
                boundary = (battle_id, seat, row_n["decision_round_index"])
                for family in row_families:
                    if family[3] in V4_MATCHUP_PAIR_COLUMNS:
                        matchup_boundaries.add(boundary)
                    elif family[3] in V4_LIVE_TENDENCY_COLUMNS:
                        tendency_boundaries.add(boundary)

    # Boundaries where the fold-driven matchup pair diverges but NO live tendency column does.
    # Sorted for a stable report; the count is what gates.
    matchup_excess = sorted(matchup_boundaries - tendency_boundaries)
    return {
        "corpus": str(corpus_dir),
        "boundaries": sum(len(c) - 1 for c in raw["fold_chains"].values() if len(c) > 1),
        "matchup_divergent_boundaries": len(matchup_boundaries),
        "live_tendency_divergent_boundaries": len(tendency_boundaries),
        "matchup_excess": [list(entry) for entry in matchup_excess],
        "counts": dict(sorted(counts.items())),
        "class_rows": dict(sorted(class_rows.items())),
        "families": [
            {
                "class": klass,
                "array": array,
                "block": block,
                "column": column,
                "rows": count,
                "example": family_examples.get((klass, array, block, column)),
            }
            for (klass, array, block, column), count in sorted(
                families.items(), key=lambda item: (item[0][0], -item[1], item[0][3])
            )
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, action="append", required=True)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    tables_json = args.tables.read_text(encoding="utf-8")
    tables = json.loads(tables_json)
    reports = []
    defect_rows = 0
    matchup_excess_rows = 0
    matchup_excess_rows_max = 0
    matchup_allowance_min = MATCHUP_EXCESS_ALLOWANCE
    matchup_arm_failed = False
    for corpus_dir in args.corpus:
        report = run_corpus(corpus_dir, tables_json, tables)
        reports.append(report)
        print(f"== {corpus_dir}")
        print(f"   same-seat boundaries: {report['boundaries']}")
        for key, value in report["counts"].items():
            print(f"   {key:44s} {value}")
        if report["class_rows"]:
            print("   divergent boundaries by class:")
            for klass, value in report["class_rows"].items():
                print(f"     {klass:20s} {value}")
        for family in report["families"]:
            example = family["example"] or {}
            print(
                f"   [{family['class']:>15s}] {family['array']}/{family['block']}/"
                f"{family['column']:38s} {family['rows']:4d}  e.g. "
                f"{example.get('battle_id')}#{example.get('rounds')} "
                f"got={example.get('got')!r} want={example.get('want')!r}"
            )
        defect_rows += report["class_rows"].get("state", 0) + report["class_rows"].get(
            "turn", 0
        )
        excess = report.get("matchup_excess") or []
        # #2: calibrate on boundaries actually COMPARED, not on what the corpus contains. Skipped
        # boundaries cannot contribute to excess, so sizing the allowance by corpus size credits
        # capacity that does not exist -- and the worst case is this harness's own history: with the
        # schema-guard break skipping 100% of boundaries, a corpus-sized allowance printed no INERT
        # line (1271 > 15) and exited 0, which is precisely the "pass the gate was never able to
        # withhold" that the line exists to announce.
        compared = report["counts"].get("exact", 0) + report["counts"].get("divergent", 0)
        allowance = matchup_excess_allowance(compared)
        print(
            f"   matchup pair: {report['matchup_divergent_boundaries']} divergent boundaries, "
            f"live tendency {report['live_tendency_divergent_boundaries']}, "
            f"excess {len(excess)} (allowance {allowance})"
        )
        # Say so when the corpus CANNOT produce a failing excess, rather than reporting a pass the
        # gate was never able to withhold -- silent inertness is this harness's recurring bug (the
        # schema-guard skip printed "divergent boundaries: 0" for a 100%-skipped run, and the
        # NUMERIC_MON_* prefix put these columns in an un-gated class while a comment claimed
        # otherwise).
        #
        # The predicate is the RUN's capacity, not what it happened to observe. Excess is keyed per
        # boundary, so it cannot exceed the number compared; comparing the OBSERVED divergence count
        # instead would fire on every healthy run -- 4 divergences against an allowance of 11 on the
        # 12-game corpus -- while asserting the false claim that no regression could fail here, when
        # a regression on that same corpus produces 471.
        if compared <= allowance:
            print(
                f"     matchup gate INERT on this corpus: only {compared} of "
                f"{report['boundaries']} same-seat boundaries were compared, which cannot exceed "
                f"an allowance of {allowance}, so no regression can fail this arm here"
            )
        for entry in excess[:5]:
            print(f"     excess boundary {entry}")
        # Dedented out of the display loop above on purpose: it was correct only because `max` is
        # idempotent, so trimming or gating that print would have silently pinned the gate at 0.
        #
        # The VERDICT is taken per corpus. Maximising excess and minimising the allowance
        # independently, as an earlier revision did, gates on a cross-product whose two halves can
        # come from different corpora: golden-v2 at 1271 boundaries/allowance 15 with 5 legitimate
        # divergences, plus a 300-boundary scenarios corpus at allowance 3 with none, yields
        # 5 > 3 and fails a run in which every corpus passed its own threshold. That is the round-3
        # incoherence returning through the aggregation instead of the threshold -- red on the
        # documented false-positive class, which is the scenario where someone disables the arm.
        matchup_arm_failed = (
            matchup_arm_failed or gate_exit_code(0, len(excess), allowance) == 1
        )
        matchup_excess_rows_max = max(matchup_excess_rows_max, len(excess))
        matchup_allowance_min = min(matchup_allowance_min, allowance)
        matchup_excess_rows += len(excess)
    if args.json:
        args.json.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
    print(f"\nDEFECT-CLASS (state+turn) divergent boundaries: {defect_rows}")
    # Gated alongside state+turn rather than folded into them: it is a different KIND of finding
    # (a broken relationship, not a wrong cell) and collapsing it would hide which one fired.
    print(
        f"MATCHUP-EXCESS boundaries (pair diverges, live tendency does not): "
        f"{matchup_excess_rows} (worst corpus {matchup_excess_rows_max}, "
        f"tightest allowance {matchup_allowance_min}) -- "
        f"arm {'FAILED' if matchup_arm_failed else 'passed'} per corpus"
    )
    # Worst-excess and tightest-allowance are printed as DIAGNOSTICS only; the verdict above is the
    # per-corpus one.
    # The denominator rule, ORed in: it can only raise the exit code, never lower it.
    denominator = denominator_gate([
        check_denominator(
            str(report["corpus"]),
            measured=report["counts"].get("attempted", 0),
            matched=report["counts"].get("exact", 0),
            diverged=report["counts"].get("divergent", 0),
            # Subscript, not .get: a renamed report key must CRASH rather than silently
            # disable rule 4, the only load-bearing rule. `measured` above fails safe (a
            # rename makes it 0 and rule 2 fires); this one would fail OPEN.
            contained=report["boundaries"],
            skipped=sum(v for k, v in report["counts"].items() if k.startswith("skip")),
        )
        for report in reports
    ])
    return 1 if (defect_rows != 0 or matchup_arm_failed or denominator) else 0


if __name__ == "__main__":
    raise SystemExit(main())
