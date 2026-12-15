"""Replay transcript.txt through the public belief ledger of a repository checkout; print its output.

How the committed goldens were produced (each from a clean checkout of the named commit):

    python tests/fixtures/belief_revision/generate_golden.py <checkout of 0c8cc9fa> > golden_april.json
    python tests/fixtures/belief_revision/generate_golden.py <checkout of 15c095d7> > golden_december.json
    python tests/fixtures/belief_revision/generate_golden.py <checkout of 0c8cc9fa> transcript_knockoff_trick.txt \
        > golden_knockoff_trick_april.json

transcript_knockoff_trick.txt carries December wire for one rule no earlier commit implements (a knocked-off
Pokemon that took an item by Trick loses it at its next switch-in), so it has only an April golden; the test
requires the December replay to equal it except for that item, named field by field.

0c8cc9fa is main before the simulator pin moved: its ledger replays the April simulator (f76228a1)
rules. 15c095d7 charged the December simulator (24c80eef) rule on every wire. Neither takes a
revision, so neither is passed one. The test replays the same transcript at the current head with
each registered revision and requires the same output, so a drift in either revision's behaviour
fails. The ledger's PP output is also run through the encoder's remaining-PP columns with a fixed
max-PP table, so the encoded values are pinned too.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
# Gen 3 random-battle max PP (base PP with three PP Ups) for every move the transcript reveals.
MAX_PP = {"knockoff": 32, "rest": 16, "sleeptalk": 16, "bodyslam": 24, "flamethrower": 24,
          "encore": 8, "calmmind": 32}


def transcript_lines(name: str = "transcript.txt") -> list[str]:
    return [line for line in (HERE / name).read_text(encoding="utf-8").splitlines()]


def _plain(value):
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in sorted(value.items())}
    return value


def ledger_output(engine, showdown_module) -> dict:
    """Every ledger field except the free-text evidence, plus the encoded remaining-PP columns."""
    dex = SimpleNamespace(move_info=lambda key: SimpleNamespace(max_pp=MAX_PP.get(key, 0)))
    sides = {}
    for side, beliefs in sorted(engine.snapshot().sides.items()):
        rows = []
        for belief in beliefs:
            row = {field.name: _plain(getattr(belief, field.name))
                   for field in dataclasses.fields(belief) if field.name != "evidence"}
            buckets = sorted(showdown_module._normalize_identifier(move) for move in belief.revealed_moves)
            num_row = [0.0] * (showdown_module.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + showdown_module.BELIEF_MOVE_BUCKET_COUNT)
            showdown_module._encode_opponent_move_pp_fractions(num_row, belief, buckets, dex=dex, write_validity=True)
            start = showdown_module.NUMERIC_OPP_MOVE_PP_OFFSET
            row["encoded_pp"] = {move: num_row[start + index] for index, move in enumerate(buckets)}
            rows.append(row)
        sides[side] = rows
    return {"sides": sides, "pressure_charge_counts": _plain(dict(engine.pressure_charge_counts))}


def replay(simulator_revision=None, transcript: str = "transcript.txt"):
    """Replay with the importable pokezero; pass a revision only when one is given."""
    from pokezero import showdown
    from pokezero.belief import PublicBattleBeliefEngine

    events = showdown.parse_showdown_replay(transcript_lines(transcript), battle_id="belief-revision-golden").public_events
    # The keyword only when a revision is given (an older tree takes none); no branch on the revision itself.
    kwargs = {key: value for key, value in (("simulator_revision", simulator_revision),) if value is not None}
    engine = PublicBattleBeliefEngine(**kwargs)
    for event in events:
        engine.ingest_event(event)
    return ledger_output(engine, showdown)


def main(argv: list[str]) -> None:
    root = Path(argv[1]).resolve()
    sys.path.insert(0, str(root / "src"))
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                            timeout=30, check=True).stdout.strip()
    output = replay(transcript=argv[2] if len(argv) > 2 else "transcript.txt")
    import pokezero

    if not Path(pokezero.__file__).resolve().is_relative_to(root):
        raise SystemExit("pokezero was not imported from the checkout being measured")
    print(json.dumps({"produced_at": commit, "ledger": output}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
