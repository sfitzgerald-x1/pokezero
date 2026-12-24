"""Pack a one-time real Showdown team pool; no battle or network inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


FIELDS = {
    "species": ((6,), np.uint16), "level": ((6,), np.uint8),
    "types": ((6, 2), np.uint8), "stats": ((6, 6), np.int32),
    "moves": ((6, 4), np.uint16), "pp": ((6, 4), np.int16),
    "item": ((6,), np.uint16), "ability": ((6,), np.uint16),
    "nature": ((6,), np.uint8), "ivs": ((6, 6), np.uint8),
    "evs": ((6, 6), np.uint16), "hidden_power_type": ((6,), np.uint8),
    "hidden_power_power": ((6,), np.uint8),
}


# Gen 3 batch W26 (WIRE-RULINGS M13.R3, R8; P6, conditional on W09), PROVISIONAL: host mirror of
# copy_moves.constructor_pp_ups for the packed pool. The pool's "moves" field is the team constructor's SET moves, so
# this is constructor provenance, not an inference from a battle's current slots: 3 PP Ups for every set move, 0 for a
# noPPBoosts move (Sketch, Struggle; copy_moves.NO_PP_BOOSTS, sim/pokemon.ts:382) and for an empty slot. The packed
# format (FIELDS) is unchanged; transition.state_from_pool takes a pool "pp_ups" array verbatim when one is supplied.
NO_PP_BOOSTS = frozenset({"sketch", "struggle"})
PP_UPS = 3


def constructor_pp_ups(moves, move_names):
    """[..., 6, 4] int8 PP Ups from packed set moves ([..., 6, 4] ids) and the pool's move vocabulary."""
    moves = np.asarray(moves)
    if moves.shape[-2:] != (6, 4) or moves.dtype.kind not in "iu":
        raise ValueError("pp_ups needs integer set moves shaped [..., 6, 4]")
    if np.any(moves >= len(move_names)) or np.any(moves < 0):
        raise ValueError("out-of-vocabulary move in pp_ups provenance")
    boosted = np.asarray([i != 0 and name not in NO_PP_BOOSTS for i, name in enumerate(move_names)])
    return np.where(boosted[moves], PP_UPS, 0).astype(np.int8)


def pack_stream(stream, *, count, seed_start):
    header = json.loads(next(stream))
    if (header.get("kind") != "header" or header.get("schema") != "pokezero.gpu-team-stream.v1"
            or header.get("team_count") != count or header.get("seed_start") != seed_start):
        raise ValueError("unexpected team stream header")
    arrays = {key: np.empty((count, *shape), dtype=dtype) for key, (shape, dtype) in FIELDS.items()}
    arrays["seeds"] = np.arange(seed_start, seed_start + count, dtype=np.uint32)
    for i in range(count):
        row = json.loads(next(stream))
        if row.get("kind") != "team" or row.get("index") != i or row.get("seed") != seed_start + i:
            raise ValueError("team stream is not the fixed chronological prefix")
        members = row["members"]
        if len(members) != 6:
            raise ValueError("six members required")
        for key, (shape, dtype) in FIELDS.items():
            raw = [m[key] for m in members]
            # NumPy promotes mixed bool/int rows to integers; reject before coercion.
            def integral_tree(value):
                return (all(integral_tree(v) for v in value) if isinstance(value, list)
                        else type(value) is int)
            if not integral_tree(raw):
                raise ValueError(f"noninteger input for {key}")
            value = np.asarray(raw)
            limits = np.iinfo(dtype)
            if (value.shape != shape or value.dtype.kind not in "iu"
                    or np.any(value < limits.min) or np.any(value > limits.max)):
                raise ValueError(f"invalid shape/range/type for {key}")
            arrays[key][i] = value
        if (np.any(arrays["stats"][i] <= 0)
                or np.any(arrays["level"][i] < 1) or np.any(arrays["level"][i] > 100)):
            raise ValueError("nonpositive stats/PP or invalid level")
        for field, vocabulary in [("species", "species"), ("moves", "moves"),
                                  ("types", "types"), ("item", "items"),
                                  ("ability", "abilities"), ("nature", "natures"),
                                  ("hidden_power_type", "types")]:
            if np.any(arrays[field][i] >= len(header["vocabulary"][vocabulary])):
                raise ValueError(f"out-of-vocabulary {field}")
        for field in ("species", "ability", "nature", "hidden_power_type"):
            if np.any(arrays[field][i] == 0):
                raise ValueError(f"missing required {field}")
        missing_move = arrays["moves"][i] == 0
        if (np.any(np.all(missing_move, axis=-1))
                or np.any((arrays["pp"][i] == 0) != missing_move)
                or np.any(arrays["pp"][i] < 0)):
            raise ValueError("each member needs a move; only empty move slots have zero PP")
        if np.any(missing_move[:, :-1] & ~missing_move[:, 1:]):
            raise ValueError("empty move slots must be trailing padding")
        if np.any(arrays["types"][i, :, 0] == 0):
            raise ValueError("missing primary type")
        if (np.any(arrays["hidden_power_power"][i] < 30)
                or np.any(arrays["hidden_power_power"][i] > 70)):
            raise ValueError("invalid Gen 3 Hidden Power power")
        hp_types = {"fighting", "flying", "poison", "ground", "rock", "bug", "ghost",
                    "steel", "fire", "water", "grass", "electric", "psychic", "ice",
                    "dragon", "dark"}
        if any(header["vocabulary"]["types"][int(t)] not in hp_types
               for t in arrays["hidden_power_type"][i]):
            raise ValueError("invalid Gen 3 Hidden Power type")
        if np.any(arrays["ivs"][i] > 31) or np.any(arrays["evs"][i] > 255):
            raise ValueError("invalid IV/EV range")
        if np.any(np.sum(arrays["evs"][i], axis=-1) > 510):
            raise ValueError("EV sum exceeds Gen 3 limit")
        if (i + 1) % 10000 == 0:
            print(f"POOL_TEAM_ROWS={i+1}/{count}", file=sys.stderr, flush=True)
    terminal = json.loads(next(stream))
    if terminal != {"kind": "terminal", "team_count": count}:
        raise ValueError("missing clean terminal team count")
    if next(stream, None) is not None:
        raise ValueError("unexpected trailing team output")
    values, counts = np.unique(arrays["moves"][arrays["moves"] != 0], return_counts=True)
    ranked = sorted(zip(values.tolist(), counts.tolist()), key=lambda x: (-x[1], x[0]))
    total = int(sum(counts))
    cumulative = 0
    ledger = []
    for move, n in ranked:
        cumulative += n
        ledger.append(dict(id=header["vocabulary"]["moves"][move], count=n,
                           share=n / total, cumulative_share=cumulative / total,
                           implemented=False))
    target = next(i + 1 for i, r in enumerate(ledger) if r["cumulative_share"] >= 0.85)
    header.update(schema="pokezero.gpu-team-pool.v1", completed_teams=count,
                  move_slots=int(total), move_frequency=ledger, target85_move_count=target,
                  tensor_move_slots=count * 24, empty_move_id=0,
                  frequency_basis="Actual generated move slots, not assumed catalog weights",
                  implemented_move_coverage=0.0, transition_implemented=False)
    arrays["metadata_utf8"] = encode_header(header)
    return arrays, header


def encode_header(header):
    return np.frombuffer(json.dumps(header, sort_keys=True).encode(), dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--showdown-root", required=True, type=Path)
    parser.add_argument("--source-commit-label", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--teams", type=int, default=200000)
    parser.add_argument("--seed-start", type=int, default=650000000)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = generate(args.out, teams=args.teams, seed_start=args.seed_start, node=args.node,
                      showdown_root=args.showdown_root, source_commit_label=args.source_commit_label)
    print(json.dumps(result, sort_keys=True))


def generate(out, *, teams, seed_start, node, showdown_root, source_commit_label):
    """Generate and exclusively publish the original deterministic shard format."""
    check_request(out, teams=teams, seed_start=seed_start)
    return write_stream([node, str(Path(__file__).with_name("generate_teams.cjs")),
        str(showdown_root), str(teams), str(seed_start), source_commit_label],
        out, teams=teams, seed_start=seed_start)


def generate_snapshot(out, *, set_source, snapshot_root, showdown, teams, seed_start):
    """``generate`` for a registered monthly snapshot: its own generator draws the teams, and the engine's mechanics
    checkout encodes them (``generate_snapshot_teams.cjs``).

    ``showdown`` is a runtime document's record of the mechanics checkout: root, commit, compiled tree and Node. Both
    checkouts are verified first: the mechanics checkout against that record, the snapshot against its registered pin,
    with every table rebuilt and every name it can deal admitted onto the shared Gen 3 vocabulary. The header then states
    the mechanics checkout's commit and build, and the snapshot's ``set_generator``, which the collector requires.
    """
    from pokezero import declared_binding, search_tables, set_source as sources, shared_gen3_vocab as shared_vocab
    from pokezero.live_protocol_actor import ActorContract
    context = f"snapshot pool '{set_source}'"
    check_request(out, teams=teams, seed_start=seed_start)
    generator = sources.set_generator(set_source)   # refuses a month that is not registered
    contract = ActorContract.for_set_source(set_source, showdown["commit"])
    checkout = declared_binding.verify_mechanics_checkout(dict(showdown=showdown), contract, context=context)
    node = declared_binding.checked_node(checkout, context=context)
    root = Path(snapshot_root).resolve(strict=True)
    sources.load(set_source, set_source_root=root, mechanics_root=checkout.root, node=node,
                 dex=declared_binding.checked_dex(checkout, context=context),
                 shared_vocabulary=shared_vocab.load_shared_gen3_vocabulary(checkout.root, format_ids=()))

    def finish(arrays, header):
        # The generator ran after the checks above, so the snapshot is checked again before anything is published.
        search_tables.verify_root(set_source, root)
        if search_tables.executed_digest(root, node=node) != generator["executed_sha256"]:
            raise ValueError(f"{context}: the snapshot's generator build changed while it drew the teams")
        return bind_snapshot(arrays, header, set_source=set_source,
                             compiled_tree_sha256=checkout.compiled_tree_sha256, context=context)
    script = Path(__file__).with_name("generate_snapshot_teams.cjs")
    return write_stream([node, str(script), str(root), checkout.root, str(teams), str(seed_start), checkout.revision],
                        out, teams=teams, seed_start=seed_start, finish=finish)


def bind_snapshot(arrays, header, *, set_source, compiled_tree_sha256, context):
    """The packed arrays and header with the snapshot's registered ``set_generator``, once the header is the mechanics
    checkout's and every team can be played: no excluded item, and nothing outside the ported list."""
    from pokezero import set_source as sources, shared_gen3_vocab as shared_vocab
    from .mechanics_guard import require_ported_pool, require_pool_engine_mechanics
    generator = sources.set_generator(set_source)
    if (header.get("compiled_tree") or {}).get("sha256") != compiled_tree_sha256:
        raise ValueError(f"{context}: the teams were not encoded by the verified mechanics build")
    require_pool_engine_mechanics(header, context=context)
    if header.get("seed_domain") != generator["seed_domain"] or header.get("format") != generator["format"]:
        raise ValueError(f"{context}: the stream has another seed domain or format than the registered generator")
    if sources.BANK_KEY in header or sources.BANK_SHA_KEY in header:
        raise ValueError(f"{context}: the stream already names a generator")
    for item in np.unique(arrays["item"]):
        if item:
            shared_vocab.check_item(header["vocabulary"]["items"][int(item)])
    header = dict(header, **{sources.BANK_KEY: generator, sources.BANK_SHA_KEY: sources.set_generator_sha256(generator)})
    sources.check_bank_generator(header, set_source, context=context)
    require_ported_pool({key: value for key, value in arrays.items() if key != "metadata_utf8"}, header, context=context)
    return dict(arrays, metadata_utf8=encode_header(header)), header


def check_request(out, *, teams, seed_start):
    if out.exists():
        raise FileExistsError("refusing to overwrite an existing team pool")
    if teams <= 0 or not 0 <= seed_start < seed_start + teams <= 2**32:
        raise ValueError("positive count and unsigned 32-bit seed range required")


def write_stream(command, out, *, teams, seed_start, finish=None):
    """Pack the team stream ``command`` writes and publish it. ``finish`` may check and replace (arrays, header) first."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        arrays, header = pack_stream(process.stdout, count=teams, seed_start=seed_start)
        code = process.wait(timeout=30)
        if code != 0:
            raise RuntimeError(f"Showdown team generator exited {code}")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
    if finish is not None:
        arrays, header = finish(arrays, header)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Atomic and exclusive publication: never replace an existing dataset.
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".partial", delete=False) as output:
        temporary = Path(output.name)
        try:
            np.savez_compressed(output, **arrays)
            output.flush()
            os.fsync(output.fileno())
            os.link(temporary, out)
        finally:
            temporary.unlink(missing_ok=True)
    with out.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(status="TEAM_POOL_COMPLETE", teams=teams, seed_start=seed_start,
                sha256=digest, bytes=out.stat().st_size,
                target85_move_count=header["target85_move_count"],
                unique_moves=len(header["move_frequency"]), transition_implemented=False,
                games_per_second=None)


if __name__ == "__main__":
    main()
