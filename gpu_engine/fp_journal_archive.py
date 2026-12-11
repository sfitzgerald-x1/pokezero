"""Read-only, provenance-preserving access to archived opponent journals.

This module does not construct network observations or infer missing actions.
A manifest row addresses a whole game; all arms/seats sharing a battle seed must
use one split. Journal entries address the state *before* their request round.
Consumers must replay the complete game and verify request digests, legal choice
mapping and the terminal witness before accepting any training observations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

SCHEMA = "fp-game-manifest-v1"


class ArchiveError(ValueError):
    """An archive or manifest fails its declared contract."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True).encode()).hexdigest()


def read_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ArchiveError(f"expected object: {path}")
    return value


def game_document(row: dict, *, verify: bool = True) -> dict:
    path = Path(row["journal_path"])
    if verify and file_sha256(path) != row["journal_file_sha256"]:
        raise ArchiveError("journal file changed")
    document = read_json(path)
    pointer = row["game_pointer"]
    if pointer == "/source_game":
        document = document["source_game"]
    elif pointer != "":
        raise ArchiveError("unsupported game pointer")
    return document


def validate_journal(game: dict, fp_seat: str) -> list[dict]:
    entries = game.get("opponent_moves")
    if not isinstance(entries, list) or not entries:
        raise ArchiveError("missing journal")
    if game.get("opponent_moves_record_failures"):
        raise ArchiveError("journal recording failures")
    if game.get("opponent_moves_recorded", len(entries)) != len(entries):
        raise ArchiveError("journal count mismatch")
    previous = -1
    for entry in entries:
        index, action = entry.get("round"), entry.get("action")
        if type(index) is not int or index <= previous:
            raise ArchiveError("journal rounds are not strictly increasing")
        if entry.get("seat") != fp_seat:
            raise ArchiveError("journal seat mismatch")
        if type(action) is not int or not 0 <= action < 9:
            raise ArchiveError("invalid journal action")
        if not isinstance(entry.get("choice"), str) or not entry["choice"]:
            raise ArchiveError("missing journal choice")
        previous = index
    return entries


def split_for_game(battle_seed: int, fp_seed: int, *, battle_base: int,
                   fp_base: int, cluster_stop: int, finished_unix: float | None,
                   cutoff_unix: float, validation_modulus: int = 10,
                   validation_residue: int = 0) -> tuple[str, str | None]:
    """Fail closed outside the frozen, paired seed domain; no decision-level split."""
    if type(battle_seed) is not int or type(fp_seed) is not int:
        return "excluded", "missing_seed"
    cluster = battle_seed - battle_base
    if not 0 <= cluster < cluster_stop or fp_seed - fp_base != cluster:
        return "excluded", "outside_training_seed_domain"
    if finished_unix is None or not finished_unix < cutoff_unix:
        return "excluded", "not_proven_before_cutoff"
    if validation_modulus < 2 or not 0 <= validation_residue < validation_modulus:
        raise ArchiveError("invalid validation rule")
    return ("validation" if cluster % validation_modulus == validation_residue else "train"), None


def load_manifest(path: str | Path, *, split: str | None = None) -> Iterator[dict]:
    """Validate split assignments globally before yielding any requested rows."""
    by_battle, by_fp = {}, {}
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("schema") != SCHEMA:
                raise ArchiveError(f"unsupported manifest schema at line {line_number}")
            assigned = row.get("split")
            if assigned not in {"train", "validation", "excluded"}:
                raise ArchiveError("invalid split")
            if assigned != "excluded":
                for field, seen in (("battle_seed", by_battle), ("fp_seed", by_fp)):
                    seed = row.get(field)
                    if type(seed) is not int:
                        raise ArchiveError("missing seed")
                    if seed in seen and seen[seed] != assigned:
                        raise ArchiveError(f"seed crosses splits: {field}")
                    seen[seed] = assigned
        # Keep only seed assignments in memory. Game configuration and provenance
        # can be much larger than the seed inventory in a multi-run manifest.
        stream.seek(0)
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if split is None or row["split"] == split:
                yield row


def load_own_actions(row: dict, *, verify: bool = True) -> list[dict]:
    """Return the recorded action sequence, never a regenerated policy sequence."""
    path = row.get("telemetry_path")
    if not path or not row.get("telemetry_sha256"):
        raise ArchiveError("missing own actions")
    if verify and file_sha256(path) != row["telemetry_sha256"]:
        raise ArchiveError("telemetry file changed")
    records = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("owner", row["own_seat"]) != row["own_seat"]:
                continue
            if type(entry.get("played_action_index")) is not int:
                continue
            if entry.get("schema") == "v2f.trapped-switch.v1":
                index = entry.get("decision_index")
                if (type(index) is not int or not records or index != len(records) - 1
                        or records[-1]["decision_index"] != index
                        or records[-1].get("trapped_retry")
                        or not 4 <= records[-1]["action"] < 9
                        or not 0 <= entry["played_action_index"] < 4
                        or entry.get("attempted_action_index", records[-1]["action"])
                        not in (None, records[-1]["action"])):
                    raise ArchiveError("invalid trapped correction join")
                record = records[-1]
                record.update(attempted_action_index=record["action"],
                              action=entry["played_action_index"], trapped_retry=True,
                              correction_line=line_number)
                continue
            records.append({"decision_index": entry.get("decision_index"),
                            "action": entry["played_action_index"], "turn": entry.get("turn"),
                            "line": line_number})
    if [r["decision_index"] for r in records] != list(range(row["own_decision_count"])):
        raise ArchiveError("own action sequence is incomplete or unordered")
    if any(not 0 <= r["action"] < 9 for r in records):
        raise ArchiveError("invalid own action")
    return records


def load_replay_bundle(row: dict) -> dict:
    """Load exact, pinned inputs for a consumer's deterministic replay.

    This validates file/sequence integrity, NOT replay fidelity. A digest of a
    request is a verification target, not the request body or a network input.
    """
    game = game_document(row)
    entries = validate_journal(game, row["fp_seat"])
    if game.get("seed") != row["battle_seed"] or len(entries) != row["decision_count"]:
        raise ArchiveError("manifest/game mismatch")
    own = load_own_actions(row)
    config = row.get("base_config")
    if not isinstance(config, dict) or canonical_sha256(config) != row.get("base_config_sha256"):
        raise ArchiveError("missing or changed replay configuration")
    for ref in row.get("replay_refs", []):
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ArchiveError(f"replay input changed: {ref['role']}")
    return {"manifest": row, "game": game, "base_config": config,
            "opponent_moves": entries, "own_actions": own,
            "fidelity": "unverified_requires_full_replay"}


def iter_decisions(row: dict) -> Iterator[dict]:
    """Yield labels with exact source pointers and before-action state references.

    The manifest/bundle is intentionally not repeated in each yielded record.
    Consumers load it once per game with load_replay_bundle(). These records
    contain privileged labels and must not be fed into an acting-policy view.
    """
    game = game_document(row)
    entries = validate_journal(game, row["fp_seat"])
    if len(entries) != row["decision_count"] or game.get("seed") != row["battle_seed"]:
        raise ArchiveError("manifest/game mismatch")
    for index, entry in enumerate(entries):
        yield {"game_id": row["game_id"], "split": row["split"],
               "journal_path": row["journal_path"],
               "journal_file_sha256": row["journal_file_sha256"],
               "json_pointer": f"{row['game_pointer']}/opponent_moves/{index}",
               "round": entry["round"], "seat": entry["seat"],
               "choice": entry["choice"], "action": entry["action"],
               "request_sha256": entry.get("request_sha256"),
               "state_ref": {"game_id": row["game_id"], "battle_seed": row["battle_seed"],
                             "before_round": entry["round"],
                             "reconstruction": "seeded_complete_joint_action_prefix"}}
