"""Bounded, read-only access to opponent journals; no network views are built here.

Request rounds (not battle turns) address the state BEFORE a choice, including
forced/simultaneous request boundaries. Exact replay is still mandatory. Fillers
can drive replay but cannot be labels. Own-seat trapped retries are joined only
when explicitly recorded. Opponent retries with duplicate rounds are refused;
team-preview choices are unsupported. Single-legal actions require the replay
consumer's legal mask. Inventory producers must exclude caps, timeouts, crashes,
unfinished games and reserved seeds, and count ArchiveError.code by game. They
also own resume ledgers and source-version admission; this module is not a census.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Iterator

from pokezero.depthn_row_ack import UnacknowledgedRow, read_rows

SCHEMA = "fp-game-manifest-v1"
MAX_DOCUMENT_BYTES = 128 * 1024 * 1024
MAX_LINE_BYTES = 16 * 1024 * 1024
MAX_MANIFEST_BYTES = 8 * 1024 * 1024 * 1024
MAX_MANIFEST_ROWS = 1_000_000
MAX_ACTIONS = 100_000

# Stable machine-readable rejection taxonomy. Inventory code counts these codes;
# human-readable exception text is not a field or path parsing interface.
ERROR_CODES = frozenset({
    "io_error", "invalid_input_path", "digest_mismatch", "invalid_json", "duplicate_json_key", "expected_object",
    "document_size_limit_exceeded", "missing_game_address", "unsupported_game_pointer",
    "missing_source_game", "unknown_label_provenance", "conflicting_label_provenance",
    "invalid_rebuild_declaration", "invalid_journal_seat", "missing_journal",
    "action_count_limit_exceeded", "journal_recording_failures", "journal_count_mismatch",
    "expected_journal_object", "journal_rounds_are_not_strictly_increasing",
    "journal_seat_mismatch", "invalid_journal_action", "missing_journal_choice",
    "unsupported_journal_choice", "invalid_validation_rule", "unsupported_manifest_schema",
    "invalid_split", "missing_manifest_identity", "invalid_decision_count",
    "missing_seed_or_decision_count", "invalid_own_decision_count", "seats_are_not_complementary",
    "manifest_size_limit_exceeded", "manifest_row_limit_exceeded", "duplicate_game_identity",
    "seed_crosses_splits", "invalid_trajectory_digest", "duplicate_eligible_content",
    "missing_own_actions", "telemetry_line_limit_exceeded", "invalid_trapped_correction_join",
    "invalid_own_action", "own_action_sequence_is_incomplete_or_unordered",
    "manifest_game_mismatch", "source_own_decision_count_mismatch",
    "source_own_decision_seat_mismatch", "unfinished_or_capped_game",
    "source_completion_status_mismatch", "missing_completion_evidence", "invalid_terminal_witness",
    "source_terminal_witness_mismatch", "missing_or_changed_replay_configuration",
    "malformed_replay_reference", "invalid_own_seat", "unacknowledged_own_action",
})


class ArchiveError(ValueError):
    """A rejected whole input. ``code`` is stable; producers count it, not paths."""

    def __init__(self, message: str, *, code: str | None = None):
        self.code = code or re.sub(r"[^a-z0-9]+", "_", message.lower()).strip("_")
        if self.code not in ERROR_CODES:
            raise ValueError("unregistered archive error code")
        super().__init__(message)


def _path(path: str | Path) -> Path:
    if not isinstance(path, (str, Path)) or not str(path) or "\x00" in str(path):
        raise ArchiveError("invalid input path")
    try:
        os.fsencode(path)
    except (UnicodeError, TypeError, ValueError) as error:
        raise ArchiveError("invalid input path") from error
    return Path(path)


def file_sha256(path: str | Path) -> str:
    path = _path(path)
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ArchiveError("unreadable input", code="io_error") from error
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    try:
        blob = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    except (TypeError, ValueError, RecursionError) as error:
        raise ArchiveError("invalid JSON value", code="invalid_json") from error
    return hashlib.sha256(blob).hexdigest()


def _bytes(path: str | Path, expected: str | None = None,
           *, changed: str = "input changed") -> bytes:
    path = _path(path)
    try:
        with path.open("rb") as stream:
            blob = stream.read(MAX_DOCUMENT_BYTES + 1)
    except OSError as error:
        raise ArchiveError("unreadable input", code="io_error") from error
    if len(blob) > MAX_DOCUMENT_BYTES:
        raise ArchiveError("document size limit exceeded")
    if expected is not None and hashlib.sha256(blob).hexdigest() != expected:
        raise ArchiveError(changed, code="digest_mismatch")
    return blob


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArchiveError("duplicate JSON key")
        result[key] = value
    return result


def _object(blob: bytes) -> dict:
    if not isinstance(blob, bytes):
        raise ArchiveError("malformed JSON object", code="invalid_json")
    try:
        value = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique_object)
    except ArchiveError:
        raise
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ArchiveError("malformed JSON object", code="invalid_json") from error
    if not isinstance(value, dict):
        raise ArchiveError("expected object")
    return value


def read_json(path: str | Path, *, expected: str | None = None) -> dict:
    """Parse the same bounded bytes that were hashed, never a second open."""
    return _object(_bytes(path, expected))


def _game(row: dict, verify: bool) -> tuple[dict, dict]:
    if not isinstance(row, dict):
        raise ArchiveError("expected object")
    try:
        blob = _bytes(row["journal_path"], row["journal_file_sha256"] if verify else None,
                      changed="journal file changed")
        outer = _object(blob)
        pointer = row["game_pointer"]
    except (KeyError, TypeError) as error:
        raise ArchiveError("missing game address") from error
    game = outer.get("source_game") if pointer == "/source_game" else outer
    if not isinstance(pointer, str) or pointer not in {"", "/source_game"}:
        raise ArchiveError("unsupported game pointer")
    if not isinstance(game, dict):
        raise ArchiveError("missing source game")
    return game, outer


def game_document(row: dict, *, verify: bool = True) -> dict:
    return _game(row, verify)[0]


def _provenance(entry: dict) -> dict:
    tag = entry.get("tag")
    if tag is None and "tag" not in entry:
        digest = entry.get("request_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{12}|[0-9a-f]{64}", digest):
            raise ArchiveError("unknown label provenance")
        provenance = {"tag": "captured", "reason": None,
                      "label_provenance": "captured_submission", "eligible": True}
    else:
        if not isinstance(tag, str) or tag not in {"chosen", "fill"} or not isinstance(entry.get("reason"), str) or not entry["reason"]:
            raise ArchiveError("unknown label provenance")
        if tag == "chosen" and entry["reason"] not in {"move", "cant_named", "switch", "replacement"}:
            raise ArchiveError("conflicting label provenance")
        provenance = {"tag": tag, "reason": entry["reason"], "eligible": tag == "chosen",
                      "label_provenance": "reconstructed_public_choice" if tag == "chosen" else "replay_filler"}
    for field in ("label_provenance", "eligible", "reason"):
        if field in entry and (type(entry[field]) is not type(provenance[field])
                               or entry[field] != provenance[field]):
            raise ArchiveError("conflicting label provenance")
    return provenance


def _validate_rebuild(game: dict, outer: dict) -> None:
    """Presence is a declaration, never a truthiness-based opt-out."""
    for source in (outer, game) if outer is not game else (outer,):
        if "journal_rebuild" not in source:
            continue
        declaration = source["journal_rebuild"]
        entries = game.get("opponent_moves")
        if (not isinstance(declaration, dict)
                or declaration.get("schema") != "v2s-fp-journal-rebuild.v1"
                or not isinstance(declaration.get("source_run"), str)
                or not declaration["source_run"] or not isinstance(entries, list)
                or any(not isinstance(entry, dict) or entry.get("tag") not in ["chosen", "fill"]
                       for entry in entries)):
            raise ArchiveError("invalid rebuild declaration")
        for field, count in (("entries", len(entries)),
                             ("chosen", sum(entry["tag"] == "chosen" for entry in entries)),
                             ("fill", sum(entry["tag"] == "fill" for entry in entries))):
            if type(declaration.get(field)) is not int or declaration[field] != count:
                raise ArchiveError("invalid rebuild declaration")


def validate_journal(game: dict, fp_seat: str) -> list[dict]:
    """Return chronological copies with explicit provenance and label eligibility."""
    if not isinstance(game, dict) or not isinstance(fp_seat, str) or fp_seat not in {"p1", "p2"}:
        raise ArchiveError("invalid journal seat")
    entries = game.get("opponent_moves")
    if not isinstance(entries, list) or not entries:
        raise ArchiveError("missing journal")
    if len(entries) > MAX_ACTIONS:
        raise ArchiveError("action count limit exceeded")
    if game.get("opponent_moves_record_failures"):
        raise ArchiveError("journal recording failures")
    if game.get("opponent_moves_recorded", len(entries)) != len(entries):
        raise ArchiveError("journal count mismatch")
    previous, result = -1, []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ArchiveError("expected journal object")
        index, action = entry.get("round"), entry.get("action")
        if type(index) is not int or index <= previous:
            raise ArchiveError("journal rounds are not strictly increasing")
        if entry.get("seat") != fp_seat:
            raise ArchiveError("journal seat mismatch")
        if type(action) is not int or not 0 <= action < 9:
            raise ArchiveError("invalid journal action")
        choice = entry.get("choice")
        if not isinstance(choice, str) or not choice:
            raise ArchiveError("missing journal choice")
        if not choice.split() or choice.split()[0] not in {"move", "switch"}:
            raise ArchiveError("unsupported journal choice")
        result.append(dict(entry, **_provenance(entry)))
        previous = index
    return result


def split_for_game(battle_seed: int, fp_seed: int, *, battle_base: int,
                   fp_base: int, cluster_stop: int, finished_unix: float | None,
                   cutoff_unix: float, validation_modulus: int = 10,
                   validation_residue: int = 0) -> tuple[str, str | None]:
    """Fail closed outside a caller-supplied frozen domain and date cutoff."""
    if (any(type(value) is not int for value in
            (battle_base, fp_base, cluster_stop, validation_modulus, validation_residue))
            or cluster_stop <= 0 or validation_modulus < 2
            or not 0 <= validation_residue < validation_modulus
            or type(cutoff_unix) not in (int, float)
            or (type(cutoff_unix) is float and not math.isfinite(cutoff_unix))):
        raise ArchiveError("invalid validation rule")
    if type(battle_seed) is not int or type(fp_seed) is not int:
        return "excluded", "missing_seed"
    cluster = battle_seed - battle_base
    if not 0 <= cluster < cluster_stop or fp_seed - fp_base != cluster:
        return "excluded", "outside_training_seed_domain"
    if (type(finished_unix) not in (int, float)
            or (type(finished_unix) is float and not math.isfinite(finished_unix))
            or not finished_unix < cutoff_unix):
        return "excluded", "not_proven_before_cutoff"
    return ("validation" if cluster % validation_modulus == validation_residue else "train"), None


def _row_contract(row: dict) -> None:
    if not isinstance(row, dict):
        raise ArchiveError("expected object")
    if row.get("schema") != SCHEMA:
        raise ArchiveError("unsupported manifest schema")
    if not isinstance(row.get("split"), str) or row["split"] not in {"train", "validation", "excluded"}:
        raise ArchiveError("invalid split")
    for key in ("game_id", "journal_path", "journal_file_sha256"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ArchiveError("missing manifest identity")
    _path(row["journal_path"])
    if row.get("telemetry_path") is not None:
        _path(row["telemetry_path"])
    refs = row.get("replay_refs", [])
    if not isinstance(refs, list):
        raise ArchiveError("malformed replay reference")
    for ref in refs:
        if not isinstance(ref, dict) or any(not isinstance(ref.get(k), str) or not ref[k]
                                            for k in ("path", "sha256", "role")):
            raise ArchiveError("malformed replay reference")
        _path(ref["path"])
    if not isinstance(row.get("game_pointer"), str) or row["game_pointer"] not in {"", "/source_game"}:
        raise ArchiveError("unsupported game pointer")
    if type(row.get("decision_count")) is not int or not 0 < row["decision_count"] <= MAX_ACTIONS:
        raise ArchiveError("invalid decision count")
    if row["split"] != "excluded":
        for key in ("battle_seed", "fp_seed", "own_decision_count"):
            if type(row.get(key)) is not int:
                raise ArchiveError("missing seed or decision count")
        if not 0 <= row["own_decision_count"] <= MAX_ACTIONS:
            raise ArchiveError("invalid own decision count")
        if (row.get("own_seat"), row.get("fp_seat")) not in [("p1", "p2"), ("p2", "p1")]:
            raise ArchiveError("seats are not complementary")


def load_manifest(path: str | Path, *, split: str | None = None,
                  expected_sha256: str | None = None) -> Iterator[dict]:
    """Validate ALL rows before yielding from a private disk snapshot.

    Memory is bounded by identity/seed sets and one bounded JSONL row. Limits
    bound those sets and temporary disk usage. The source is opened once; later
    writes cannot change yielded rows. Optional expected_sha256 pins the snapshot.
    Identical eligible journal contents or trajectory digests are refused, as are
    repeated game IDs (even excluded IDs). Producers must deduplicate explicitly.
    """
    path = _path(path)
    by_battle, by_fp, identities, contents, trajectories = {}, {}, set(), set(), set()
    digest, size, count = hashlib.sha256(), 0, 0
    try:
        with tempfile.TemporaryFile(mode="w+b") as snapshot:
            with Path(path).open("rb") as stream:
                while True:
                    line = stream.readline(MAX_LINE_BYTES + 1)
                    if not line:
                        break
                    size += len(line)
                    if len(line) > MAX_LINE_BYTES or size > MAX_MANIFEST_BYTES:
                        raise ArchiveError("manifest size limit exceeded")
                    digest.update(line)
                    if not line.strip():
                        continue
                    count += 1
                    if count > MAX_MANIFEST_ROWS:
                        raise ArchiveError("manifest row limit exceeded")
                    row = _object(line)
                    _row_contract(row)
                    if row["game_id"] in identities:
                        raise ArchiveError("duplicate game identity")
                    identities.add(row["game_id"])
                    assigned = row["split"]
                    if assigned != "excluded":
                        for field, seen in (("battle_seed", by_battle), ("fp_seed", by_fp)):
                            seed = row[field]
                            if seed in seen and seen[seed] != assigned:
                                raise ArchiveError("seed crosses splits")
                            seen[seed] = assigned
                        content = (row["journal_file_sha256"], row["game_pointer"])
                        trajectory = row.get("trajectory_sha256")
                        if trajectory is not None and not isinstance(trajectory, str):
                            raise ArchiveError("invalid trajectory digest")
                        if content in contents or (trajectory and trajectory in trajectories):
                            raise ArchiveError("duplicate eligible content")
                        contents.add(content)
                        if trajectory:
                            trajectories.add(trajectory)
                    snapshot.write(line)
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                raise ArchiveError("manifest changed", code="digest_mismatch")
            snapshot.seek(0)
            for line in snapshot:
                row = _object(line)
                if split is None or row["split"] == split:
                    yield row
    except OSError as error:
        raise ArchiveError("unreadable manifest snapshot", code="io_error") from error


def load_own_actions(row: dict, *, verify: bool = True) -> list[dict]:
    """Return recorded actions only, joining literal own-seat correction records."""
    _row_contract(row)
    if not isinstance(row.get("own_seat"), str) or row["own_seat"] not in {"p1", "p2"}:
        raise ArchiveError("invalid own seat")
    path = row.get("telemetry_path")
    if not path or not isinstance(row.get("telemetry_sha256"), str) or not row["telemetry_sha256"]:
        raise ArchiveError("missing own actions")
    blob = _bytes(path, row["telemetry_sha256"] if verify else None,
                  changed="telemetry file changed")
    records = []

    blank = object()

    def parse(line):   # as before: the length limit first (blank lines included), then blank lines skipped
        if len(line) > MAX_LINE_BYTES:
            raise ArchiveError("telemetry line limit exceeded")
        return blank if not line.strip() else _object(line)
    # The rows come from the one loader (pokezero.depthn_row_ack.read_rows): a row never acknowledged (the
    # `acknowledgement` key, any value) is never read as an own action; the whole input is refused (fail closed), before
    # any correction or owner is interpreted.
    try:
        entries = read_rows(blob, parse=parse, skip_blank=False)
    except UnacknowledgedRow as error:
        raise ArchiveError("unacknowledged own action") from error
    for line_number, entry in zip(entries.numbers, entries):
        if entry is blank:
            continue
        correction = entry.get("schema") == "v2f.trapped-switch.v1"
        # Corrections must be recognized before ANY generic action/owner filter.
        if correction:
            index, action = entry.get("decision_index"), entry.get("played_action_index")
            if (entry.get("owner", row["own_seat"]) != row["own_seat"]
                    or type(action) is not int or type(index) is not int
                    or not records or index != len(records) - 1
                    or records[-1]["decision_index"] != index
                    or records[-1].get("trapped_retry")
                    or not 4 <= records[-1]["action"] < 9 or not 0 <= action < 4
                    or type(entry.get("attempted_action_index", records[-1]["action"])) is not int
                    or entry.get("attempted_action_index", records[-1]["action"]) != records[-1]["action"]):
                raise ArchiveError("invalid trapped correction join")
            record = records[-1]
            record.update(attempted_action_index=record["action"], action=action,
                          trapped_retry=True, correction_line=line_number)
            continue
        if entry.get("owner", row["own_seat"]) != row["own_seat"]:
            continue
        if type(entry.get("played_action_index")) is not int or type(entry.get("decision_index")) is not int:
            raise ArchiveError("invalid own action")
        records.append({"decision_index": entry.get("decision_index"),
                        "action": entry["played_action_index"], "turn": entry.get("turn"),
                        "line": line_number})
        if len(records) > MAX_ACTIONS:
            raise ArchiveError("action count limit exceeded")
    count = row.get("own_decision_count")
    if type(count) is not int or not 0 <= count <= MAX_ACTIONS:
        raise ArchiveError("invalid own decision count")
    if [r["decision_index"] for r in records] != list(range(count)):
        raise ArchiveError("own action sequence is incomplete or unordered")
    if any(not 0 <= r["action"] < 9 for r in records):
        raise ArchiveError("invalid own action")
    return records


def _game_contract(row: dict, game: dict, outer: dict) -> dict:
    if (row.get("own_seat"), row.get("fp_seat")) not in [("p1", "p2"), ("p2", "p1")]:
        raise ArchiveError("seats are not complementary")
    if type(row.get("own_decision_count")) is not int or not 0 <= row["own_decision_count"] <= MAX_ACTIONS:
        raise ArchiveError("invalid own decision count")
    _validate_rebuild(game, outer)
    if game.get("seed") != row.get("battle_seed"):
        raise ArchiveError("manifest/game mismatch")
    if type(game.get("pokezero_decisions")) is not int or game["pokezero_decisions"] != row.get("own_decision_count"):
        raise ArchiveError("source own decision count mismatch")
    players = game.get("pokezero_decision_players")
    if players is not None and players != [row["own_seat"]] * row["own_decision_count"]:
        raise ArchiveError("source own decision seat mismatch")
    for source in (row, game, outer):
        if source.get("capped") or source.get("error"):
            raise ArchiveError("unfinished or capped game")
        if source.get("status") is not None and source["status"] != "COMPLETE":
            raise ArchiveError("source completion status mismatch")
    if row.get("status") != "COMPLETE":
        raise ArchiveError("missing completion evidence")
    terminal = game.get("terminal_witness")
    if terminal is not None:
        if not isinstance(terminal, dict) or terminal.get("capped"):
            raise ArchiveError("unfinished or capped game")
        if terminal.get("status") not in ["PUBLIC_WIN", "PUBLIC_TIE"]:
            raise ArchiveError("invalid terminal witness")
        if row.get("outcome") != terminal:
            raise ArchiveError("source terminal witness mismatch")
    elif not game.get("winner") and not game.get("tied"):
        raise ArchiveError("missing completion evidence")
    return {"terminal": "recorded_witness" if terminal else "legacy_winner_requires_replay",
            "own_seats": "recorded" if players is not None else "legacy_missing_seat_array",
            "versions": "declared_unverified" if row.get("versions") else "legacy_missing_versions",
            "replay_refs": "declared" if row.get("replay_refs") else "legacy_missing_replay_refs"}


def load_replay_bundle(row: dict) -> dict:
    """Return a typed, chronology-preserving bundle; integrity is NOT fidelity.

    Required keys: manifest (dict), game (dict, original source fields),
    base_config (dict), opponent_moves (list[dict], increasing request rounds,
    ALL entries including fillers), own_actions (list[dict], contiguous decision
    indices, corrected action/attempt provenance), evidence (dict of admission
    classifications), fidelity (always 'unverified_requires_full_replay').
    Each opponent entry includes eligible: bool, label_provenance: str, tag: str,
    reason: str|None. Only eligible=True may supervise; fill remains replay-only.
    Eligible entries include captured submissions AND reconstructed public choices.
    Capture-only consumers must ALSO require label_provenance == 'captured_submission'.
    Missing legacy evidence is classified, never claimed to have been verified.
    Consumers must replay the entire game and verify legal actions, requests,
    actor inputs, source versions and terminal outcome before accepting labels.
    """
    _row_contract(row)
    game, outer = _game(row, True)
    evidence = _game_contract(row, game, outer)
    entries = validate_journal(game, row["fp_seat"])
    if len(entries) != row["decision_count"]:
        raise ArchiveError("manifest/game mismatch")
    if row["split"] == "excluded":
        entries = [dict(entry, eligible=False) for entry in entries]
    own = load_own_actions(row)
    config = row.get("base_config")
    if not isinstance(config, dict) or canonical_sha256(config) != row.get("base_config_sha256"):
        raise ArchiveError("missing or changed replay configuration")
    for ref in row.get("replay_refs", []):
        if file_sha256(ref["path"]) != ref["sha256"]:
            raise ArchiveError("replay input changed", code="digest_mismatch")
    return {"manifest": row, "game": game, "base_config": config,
            "opponent_moves": entries, "own_actions": own, "evidence": evidence,
            "fidelity": "unverified_requires_full_replay"}


def iter_decisions(row: dict) -> Iterator[dict]:
    """Yield ONLY eligible labels; source pointers still address original ordinals.

    The consumer loads the replay bundle once per game. Reconstruction fillers
    remain in that bundle, never here. Eligible includes captured submissions AND
    reconstructed public choices; capture-only consumers must ALSO require
    label_provenance == 'captured_submission'. A before_round reference does not itself
    prove replay fidelity and is never a network observation.
    """
    _row_contract(row)
    if row["split"] == "excluded":
        return
    game, outer = _game(row, True)
    _game_contract(row, game, outer)
    entries = validate_journal(game, row["fp_seat"])
    if len(entries) != row["decision_count"]:
        raise ArchiveError("manifest/game mismatch")
    for index, entry in enumerate(entries):
        if not entry["eligible"]:
            continue
        yield {"game_id": row["game_id"], "split": row["split"],
               "journal_path": row["journal_path"],
               "journal_file_sha256": row["journal_file_sha256"],
               "json_pointer": f"{row['game_pointer']}/opponent_moves/{index}",
               "round": entry["round"], "seat": entry["seat"],
               "choice": entry["choice"], "action": entry["action"],
               "request_sha256": entry.get("request_sha256"),
               "eligible": entry["eligible"], "label_provenance": entry["label_provenance"],
               "tag": entry["tag"], "reason": entry["reason"],
               "state_ref": {"game_id": row["game_id"], "battle_seed": row["battle_seed"],
                             "before_round": entry["round"],
                             "reconstruction": "seeded_complete_joint_action_prefix"}}
