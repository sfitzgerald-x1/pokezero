"""Private request projection for the explicitly controlled Gen 3 FP search client.

Oracle modes (the request's `oracle`; gpu_engine.phase_d_oracle prices them at the root opponent decision only):
- M: FP's committed action (worlds conditioned on it, root prior a point mass on it);
- T: FP's true private team (worlds materialize it, root prior the configured reply model);
- MT: both (true-team worlds, point mass);
- L: the committed action as a leak only (conditioned worlds, root prior the configured reply model);
- X: `lambda` in [0, 1]: conditioned worlds, root prior lambda * onehot(action) + (1 - lambda) * the configured model
  (lambda 0 is L, lambda 1 is M);
- D: `distribution`, a list of {action, p} (FP's action distribution, e.g. its own K resamples; 1-9 distinct action
  identities, finite weights >= 0 summing above 0): conditioned worlds, root prior that distribution renormalized over each
  world's legal replies. Capture: FP-first's bridge supplies the committed action; the distribution must come from a
  `distribution` source (payload's argument), which the FP-first bridge does not build yet (capture raises CaptureFailure).
- P: distribution only, without a committed action or team. Worlds remain ordinary unconditioned draws; the supplied
  distribution is restricted to each world's legal replies. It must come from an independent distribution source.
  Optional unsupported_mass_limit in [0, 1] bounds the normalized mass lost in every world (default 0: refuse any loss).
  The response reports per-world loss and its request mean/maximum, including refusals.
"""

import math
import re

from .dex import normalize_id
from .showdown import _HIDDEN_POWER_TYPES

ARM_MODES = {"R": None, "S": None, "S+M": "M", "S+T": "T", "S+M+T": "MT", "S+L": "L", "S+X": "X", "S+D": "D", "S+P": "P"}
MODE_KEYS = {"M": {"mode", "action"}, "T": {"mode", "team"}, "MT": {"mode", "action", "team"},
             "L": {"mode", "action"}, "X": {"mode", "action", "lambda"}, "D": {"mode", "action", "distribution"}, "P": {"mode", "distribution"}}
POINT_MASS_MODES = ("M", "MT")   # root prior a point mass on the committed action (X at lambda 1 too)
MAX_DISTRIBUTION = 9


def root_operator(mode, reply_model, lam=None):
    """The reply_prior operator a COMPLETE response names for an oracle `mode` under `reply_model` (None: no oracle):
    oracle_point_mass (M, MT, X at lambda 1), oracle_mixture (X inside (0, 1)), oracle_distribution (D), else the configured
    model's: br_fp for a hosted reply model, own_prior for O on an oracle request, None (no record) for O without one."""
    if mode in POINT_MASS_MODES or mode == "X" and lam == 1:
        return "oracle_point_mass"
    if mode == "X" and lam != 0:
        return "oracle_mixture"
    if mode in ("D", "P"):
        return "oracle_distribution"
    if reply_model == "O":
        return None if mode is None else "own_prior"
    return "br_fp"
_MON_FIELDS = {"ident", "details", "condition", "active", "stats", "moves", "baseAbility", "ability", "item", "pokeball"}
_REQUIRED = {"ident", "details", "condition", "active", "stats", "moves", "item"}
_STATS = {"atk", "def", "spa", "spd", "spe"}
_SWITCH_FIELDS = {"ident", "details", "active", "condition"}


class CaptureFailure(ValueError):
    cause = "oracle_capture_failed"


class ProjectionFailure(ValueError):
    cause = "oracle_projection_failed"


def _id(value):
    if type(value) is not str:
        raise ValueError("literal Showdown name required")
    return normalize_id(value)


def _species(row):
    return _id(row["details"].split(",", 1)[0])


def _hidden_power(name):
    match = re.fullmatch(r"hiddenpower([a-z]*)([0-9]*)", name)
    if not match:
        raise ValueError("invalid Hidden Power commitment")
    kind, power = match.groups()
    if kind and kind not in _HIDDEN_POWER_TYPES or power and not re.fullmatch(r"[3-6][0-9]|70", power):
        raise ValueError("invalid Gen 3 Hidden Power attributes")
    return {**({"type": kind} if kind else {}), **({"power": int(power)} if power else {})}


def _ident(value, seat):
    return (type(value) is str and value.startswith(seat + ": ") and bool(value[4:])
            and value[4:] == value[4:].strip() and value.isprintable())


def _full_entry(row):
    return (_REQUIRED <= row.keys() and bool({"baseAbility", "ability"} & row.keys())
            and isinstance(row["stats"], dict) and set(row["stats"]) == _STATS)


def _update_entry(previous, update):
    if _full_entry(update):
        return update
    merged = {**previous, **update}
    if isinstance(update.get("stats"), dict) and isinstance(previous.get("stats"), dict):
        merged["stats"] = {**previous["stats"], **update["stats"]}
    return merged


def _team_ids(rows, seat):
    if type(rows) is not list or not 1 <= len(rows) <= 6:
        raise ValueError("FP private singles roster required")
    ids = [row.get("ident") if type(row) is dict else None for row in rows]
    if not all(_ident(ident, seat) for ident in ids) or len(set(ids)) != len(rows):
        raise ValueError("unique FP private roster identities required")
    return ids


def _merge_request(packet, seat, previous):
    rows = packet["side"].get("pokemon")
    sparse = packet.get("wait") is True or any(packet.get("forceSwitch", ()))
    if sparse and previous is not None and previous["side"]["pokemon"]:
        old = previous["side"]["pokemon"]
        if rows is None or rows == []:
            rows = old
        else:
            ids = _team_ids(rows, seat)
            prior = {row["ident"]: row for row in old}
            if set(ids) - prior.keys():
                raise ValueError("unexpected FP replacement roster identity")
            updates = {row["ident"]: row for row in rows}
            # Full packets carry the current (active-first) switch-slot order.
            # Sparse updates carry only changes to previously identified entries.
            order = ids
            if len(ids) < len(old):
                if (ids != [ident for ident in prior if ident in updates] or any(
                        "active" in row and row["active"] != prior[row["ident"]].get("active") for row in rows)):
                    raise ValueError("partial FP roster cannot establish the new switch-slot order")
                order = list(prior)
            rows = [_update_entry(prior[ident], updates.get(ident, {})) for ident in order]
    if packet.get("wait") is True and (rows is None or rows == []):
        # No action or switch-slot mapping is needed. T/MT will still require a full roster.
        rows = []
    else:
        _team_ids(rows, seat)
    return {**{k: packet[k] for k in ("active", "forceSwitch", "wait", "teamPreview") if k in packet},
            "side": {"id": seat, "pokemon": rows}}


def private_request(line, seat, previous):
    from .live_protocol_actor import _packet
    return _merge_request(_packet(line, seat), seat, previous)


def current_request(history, seat, *, team, choice):
    """Read only what the projection or opponent journal needs. Sparse switches need prior slot order."""
    from .live_protocol_actor import _packet

    updates = []
    for side, line in reversed(history):
        if side != seat:
            continue
        packet = _packet(line, seat)
        rows = packet["side"].get("pokemon")
        if not team:
            if choice is None or choice.lower().startswith("move "):
                return {**packet, "side": {"id": seat, "pokemon": []}}
            if type(rows) is list:
                rows = [{k: r[k] for k in _SWITCH_FIELDS if k in r} for r in rows]
                packet["side"] = {"id": seat, "pokemon": rows}
        updates.append(packet)
        sparse = packet.get("wait") or any(packet.get("forceSwitch", ()))
        if not sparse:
            break
        if type(rows) is list and len(rows) == 6 and all(
                type(r) is dict and (_full_entry(r) if team else _SWITCH_FIELDS <= r.keys()) for r in rows):
            break
    if not updates:
        raise ValueError("missing FP request")
    current = None
    for packet in reversed(updates):
        current = _merge_request(packet, seat, current)
    if any(current.get("forceSwitch", ())) and len(current["side"]["pokemon"]) != 6:
        raise ValueError("no complete FP switch-slot order")
    return current


def choice_view(packet):
    """The fields FP's existing choice decoder uses, entirely from its own request."""
    from types import SimpleNamespace
    from .showdown import _legal_action_mask, _self_team_from_request

    return SimpleNamespace(request=packet, self_team=_self_team_from_request(packet, packet["side"]["id"]),
                           legal_action_mask=_legal_action_mask(packet, allow_maybe_trapped=True))


def decode_choice(packet, choice):
    """Allow an FP Hidden Power name to commit just a subset of the displayed attributes."""
    from .teacher_capture import action_index_from_choice_string

    view = choice_view(packet)
    parts = choice.split(maxsplit=1)
    if len(parts) == 2 and parts[0].lower() == "switch" and not parts[1].isdigit():
        # Showdown checks the nickname or current species in party order, then
        # checks legality on that slot. A private nickname can be a base forme.
        name = parts[1].strip()
        for i, row in enumerate(packet["side"]["pokemon"]):
            if name.lower() == row["ident"][4:].lower() or _id(name) == _species(row):
                choice = f"switch {i+1}"
                break
        else:
            raise ValueError("FP switch name absent from its request")
    if len(parts) == 2 and parts[0].lower() == "move" and _id(parts[1]).startswith("hiddenpower"):
        committed = _hidden_power(_id(parts[1]))
        slots = [i for i, move in enumerate(packet["active"][0]["moves"][:4])
                 if view.legal_action_mask[i] and _id(move["id"]).startswith("hiddenpower")]
        if len(slots) != 1:
            raise ValueError("unique legal Hidden Power slot required")
        slot = slots[0]
        move = packet["active"][0]["moves"][slot]
        for value in (move["id"], move.get("move", move["id"])):
            displayed = _hidden_power(_id(value))
            if any(k in displayed and displayed[k] != v for k, v in committed.items()):
                raise ValueError("Hidden Power commitment differs from the requested move")
        return slot
    action = action_index_from_choice_string(view, choice)
    if action is None:
        raise ValueError("cannot map FP choice to its current request")
    return action


def capture(mode, history, seat, choice, *, lam=None, distribution=None, unsupported_mass_limit=None):
    """The oracle of `mode` for FP's held `choice` at its current request. X takes `lam`; D takes `distribution` (FP's
    choices with weights, payload's argument; None: not captured, so D refuses with CaptureFailure: the FP-first bridge
    builds no K-resample source yet)."""
    if mode in ("D", "P") and distribution is None:
        raise CaptureFailure("FP action distribution not captured (D needs FP's K-resample distribution)")
    try:
        packet = current_request(history, seat, team=mode in ("T", "MT", "P"), choice=None if mode == "P" else choice)
    except Exception as error:
        raise CaptureFailure("FP request capture failed") from error
    try:
        return payload(mode, packet, choice, lam=lam, distribution=distribution,
                       unsupported_mass_limit=unsupported_mass_limit)
    except Exception as error:
        raise ProjectionFailure("FP action or roster projection failed") from error


def _action(packet, fp_action):
    """FP's choice (a choice string, an action index, or None for a pass) as an oracle action identity."""
    from .live_protocol_actor import _actionable, _request_targets

    choice = fp_action if type(fp_action) is str else None
    if choice is not None:
        fp_action = decode_choice(packet, choice)
    if fp_action is None:
        if _actionable(packet) or packet.get("teamPreview"):
            raise ValueError("cannot pass for an actionable FP request")
        return {"kind": "pass"}
    if type(fp_action) is not int or not 0 <= fp_action < 9 or not choice_view(packet).legal_action_mask[fp_action]:
        raise ValueError("FP chose an action outside its current request")
    if fp_action < 4:
        move_id = packet["active"][0]["moves"][fp_action]["id"]
        ident = _id(move_id)
        action = {"kind": "move", "id": ident}
        if ident.startswith("hiddenpower"):
            action["id"] = "hiddenpower"
            if choice is not None:
                name = _id(choice.split(maxsplit=1)[1])
                if name.startswith("hiddenpower"):
                    action.update(_hidden_power(name))
        return action
    index = _request_targets(packet)[fp_action - 4]
    slot = packet["side"]["pokemon"][index]
    return {"kind": "switch", "id": slot["ident"], "species": _species(slot)}


def _distribution_weight(value):
    """Validate each source weight before duplicate choices can cancel one another."""
    if type(value) not in (int, float):
        raise ValueError("FP_DISTRIBUTION_INVALID_WEIGHT: finite number >= 0 required")
    try:
        weight = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError("FP_DISTRIBUTION_INVALID_WEIGHT: non-representable weight") from error
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("FP_DISTRIBUTION_INVALID_WEIGHT: finite number >= 0 required")
    return weight


def _distribution_sum(weights, *, sequential=False):
    try:
        if sequential:
            # Preserve D's original binary64 addition order (including its wire bytes).
            total = 0.
            for weight in weights:
                total += weight
        else:
            total = math.fsum(weights)
    except (OverflowError, ValueError) as error:
        raise ValueError("FP_DISTRIBUTION_INVALID_TOTAL: non-representable sum") from error
    if not math.isfinite(total):
        raise ValueError("FP_DISTRIBUTION_INVALID_TOTAL: finite sum required")
    return total


def payload(mode, packet, fp_action, *, lam=None, distribution=None, unsupported_mass_limit=None):
    """Project the held choice; an ordinal or generic move name commits no Hidden Power attributes. X: `lam` in [0, 1]. D:
    `distribution`, pairs (choice, weight) of FP's choices (each a choice string or an action index, as fp_action), merged by
    action identity."""
    if type(mode) is not str or mode not in MODE_KEYS:
        raise ValueError("an explicit FP oracle mode is required")
    if (lam is not None) != (mode == "X") or (distribution is not None) != (mode in ("D", "P")):
        raise ValueError("lambda goes with X and the distribution with D or P, and each requires it")
    if unsupported_mass_limit is not None and mode != "P":
        raise ValueError("unsupported_mass_limit belongs only to P")
    oracle = {"mode": mode}
    if unsupported_mass_limit is not None:
        oracle["unsupported_mass_limit"] = unsupported_mass_limit
    if "action" in MODE_KEYS[mode]:
        oracle["action"] = _action(packet, fp_action)
    if "team" in MODE_KEYS[mode]:
        oracle["team"] = packet["side"]["pokemon"]
    if mode == "X":
        oracle["lambda"] = lam
    if mode in ("D", "P"):
        merged = {}
        for choice, weight in distribution:
            weight = _distribution_weight(weight)
            action = _action(packet, choice)
            key = tuple(sorted(action.items()))
            merged.setdefault(key, [action, []])[1].append(weight)
        oracle["distribution"] = [{"action": action, "p": _distribution_sum(weights, sequential=mode == "D")}
                                  for action, weights in merged.values()]
    validate(oracle, mode, packet["side"]["id"])
    return oracle


def distribution_support(losses, limit, *, empty_worlds=()):
    """P's pre-renormalization loss. Empty support is measured, never inferred from a rounded ratio."""
    empty = set(empty_worlds)
    return dict(unsupported_mass_limit=float(limit), world_count=len(losses),
                worlds=[dict(world=i, unsupported_mass=loss, empty_support=i in empty) for i, loss in enumerate(losses)],
                mean_unsupported_mass=math.fsum(losses) / len(losses),
                max_unsupported_mass=max(losses), unsupported_worlds=sum(loss > 0 for loss in losses),
                over_limit_worlds=sum(loss > limit for loss in losses), empty_support_worlds=len(empty))


def _valid_action(action, seat):
    if type(action) is not dict:
        raise ValueError("FP oracle action must be an object")
    kind = action.get("kind")
    if kind == "pass":
        valid = set(action) == {"kind"}
    elif kind == "move":
        ident = action.get("id")
        if ident == "hiddenpower":
            valid = (set(action) <= {"kind", "id", "type", "power"}
                     and ("type" not in action or type(action["type"]) is str and action["type"] in _HIDDEN_POWER_TYPES)
                     and ("power" not in action or type(action["power"]) is int and 30 <= action["power"] <= 70))
        else:
            valid = (set(action) == {"kind", "id"} and type(ident) is str and re.fullmatch("[a-z0-9]+", ident)
                     and not ident.startswith("hiddenpower"))
    else:
        valid = (kind == "switch" and set(action) == {"kind", "id", "species"} and _ident(action["id"], seat)
                 and type(action["species"]) is str and re.fullmatch("[a-z0-9]+", action["species"]))
    if not valid:
        raise ValueError("invalid FP oracle action identity")


def validate(oracle, mode, seat):
    """Require exactly the fields permitted in this mode, including the peer's seat."""
    if (type(mode) is not str or mode not in MODE_KEYS or seat not in ("p1", "p2") or type(oracle) is not dict
            or oracle.get("mode") != mode):
        raise ValueError("FP oracle fields differ from the declared mode")
    optional = {"unsupported_mass_limit"} if mode == "P" else set()
    if not MODE_KEYS[mode] <= set(oracle) <= MODE_KEYS[mode] | optional:
        raise ValueError("FP oracle fields differ from the declared mode")
    if "unsupported_mass_limit" in oracle:
        limit = oracle["unsupported_mass_limit"]
        if type(limit) not in (int, float) or not 0 <= limit <= 1:
            raise ValueError("FP oracle unsupported_mass_limit must be a number in [0, 1]")
    if "action" in oracle:
        _valid_action(oracle["action"], seat)
    if "lambda" in oracle:
        lam = oracle["lambda"]
        if type(lam) not in (int, float) or isinstance(lam, bool) or not math.isfinite(lam) or not 0 <= lam <= 1:
            raise ValueError("FP oracle lambda must be a number in [0, 1]")
    if "distribution" in oracle:
        rows = oracle["distribution"]
        if type(rows) is not list or not 1 <= len(rows) <= MAX_DISTRIBUTION:
            raise ValueError(f"FP oracle distribution: 1-{MAX_DISTRIBUTION} entries required")
        seen = set()
        for row in rows:
            if type(row) is not dict or set(row) != {"action", "p"}:
                raise ValueError("FP oracle distribution entries are {action, p}")
            _valid_action(row["action"], seat)
            _distribution_weight(row["p"])
            key = tuple(sorted(row["action"].items()))
            if key in seen:
                raise ValueError("FP oracle distribution actions must be distinct")
            seen.add(key)
        if not _distribution_sum(float(row["p"]) for row in rows) > 0:
            raise ValueError("FP oracle distribution needs positive total weight")
        passes = [row["action"]["kind"] == "pass" for row in rows]
        if (any(passes) and len(rows) != 1 or "action" in oracle
                and any(passes) != (oracle["action"]["kind"] == "pass")):
            raise ValueError("a pass is FP's whole distribution exactly when FP passes")
    if "team" in oracle:
        ids = _team_ids(oracle["team"], seat)
        if len(ids) != 6:
            raise ValueError("the true Gen 3 random-battle team requires six entries")
        for row in oracle["team"]:
            if (set(row) - _MON_FIELDS or not _full_entry(row) or type(row["active"]) is not bool
                    or not all(type(value) is int and value > 0 for value in row["stats"].values())
                    or type(row["moves"]) is not list or not 1 <= len(row["moves"]) <= 4
                    or not all(type(move) is str and re.fullmatch("[a-z0-9]+", move) for move in row["moves"])
                    or not all(type(row[k]) is str for k in row.keys() - {"active", "stats", "moves"})):
                raise ValueError("complete Gen 3 Showdown private team entries required")
        action = oracle.get("action", {})
        if action.get("kind") == "switch" and not any(
                row["ident"] == action["id"] and _species(row) == action["species"] for row in oracle["team"]):
            raise ValueError("FP switch identity differs from its roster")
