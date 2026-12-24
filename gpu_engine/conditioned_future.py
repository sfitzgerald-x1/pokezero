"""Explicit suspended-state correspondence for the opt-in continuation oracle.

No collection, action selection or historical-panel admission. The original
construction certificate is required. A native refusal invalidates the whole
comparison, including any earlier positive branches; no fallback or filtering.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
from importlib import import_module

from pokezero.search_world import require_native_oracle_revision
import json
import math

from . import future_state as mapping


CAPSULE_FIELDS = (
    "pending_residual", "forced_switch", "baton_pass", "queued_actor",
    "queued_actions", "queued_stall", "residual_draws", "phazing_draws",
    "secondary_draws", "sleep_talk_draws", "replacement_count", "turn", "keys",
)
_BOOLEANS = {"pending_residual", "forced_switch", "baton_pass"}
_DRAW_BOUNDS = (2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2)
# Fidelity R: the engine's saved effect block is JAX-only. CAPSULE_FIELDS is also the native wire schema
# (rust/pokezero-search/src/conditioned_resume.rs accepts exactly those fields), so the block is not sent there;
# it joins every suspended future's key instead, and a native successor takes it by the engine's save rule (a
# successor still suspended keeps the block its resumed step replayed; any other carries 0). Two suspended
# futures that differ only in the saved block therefore never compare equal.
SAVED_BLOCK = "effect_draws"
SAVED_CURE = "shed_skin_draws"
# Gen 3 batch W03b amendment (X10): the one saved suspended-turn copy of ChanceInputs.random_power ([2], [0, 30300)).
# JAX-only like the two blocks above (the native wire has no such field): it joins every suspended key, and a native
# successor takes it by the engine's save rule (still suspended: the copy its resumed step replayed; otherwise 0).
SAVED_RANDOM_POWER = "random_power_draws"
RANDOM_POWER_BOUND = 30300   # random_power.RANDOM_POWER_BOUND, restated without importing JAX
# Gen 3 batch W13, bound at the wave-1 integration: the one saved suspended-turn copy of ChanceInputs.residual_ties
# (state.py residual_tie_draws [B,8] int32, per lane (8,); each column in {0, 1}; frozen columns 0 Ingrain, 1 Nightmare,
# 2 Curse, 3-7 reserved). JAX-only exactly like SAVED_RANDOM_POWER: the version-1 native wire (CAPSULE_FIELDS, unchanged)
# has no such field, so the copy joins every suspended key and a native successor takes it by the engine's save rule.
SAVED_RESIDUAL_TIES = "residual_tie_draws"
RESIDUAL_TIES_COLUMNS, RESIDUAL_TIES_BOUND = 8, 2   # transition.RESIDUAL_TIES_COLUMNS / _BOUND, restated without JAX
_NO_RESIDUAL_TIES = (0,) * RESIDUAL_TIES_COLUMNS
# Gen 3 batch W05 (multi-hit), bound at the wave-2 refit on K (VERDICT-W05-DESIGN Q3): the one saved suspended-turn copy
# of ChanceInputs.multihit (state.py multihit_draws [B,2,20] int32, BattleState position 83, per lane (2,20); column c of
# each seat in [0, MULTIHIT_BOUNDS[c])). JAX-only exactly like SAVED_RESIDUAL_TIES. CAPSULE_FIELDS above is the version-1
# native wire and is NOT widened: the KEY binds this copy, the native wire still cannot supply it, so a native successor
# takes it by the engine's save rule (still suspended: the copy its resumed step replayed; otherwise all zero).
SAVED_MULTIHIT = "multihit_draws"
# multihit.MULTIHIT_BOUNDS (= finite_law.MULTIHIT_BOUNDS), restated without importing JAX: 8 | 16 x 8 | 100 x 3 | 60 x 4 | 4 x 4.
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
MULTIHIT_WIDTH = len(MULTIHIT_BOUNDS)   # 20
_NO_MULTIHIT = ((0,) * MULTIHIT_WIDTH,) * 2
# Gen 3 batch W08 (Future Sight / Doom Desire), bound at the wave-3 integration: the one saved suspended-turn copy of
# ChanceInputs.delayed_accuracy (state.py delayed_accuracy_draws [B,2] int32, per lane (2,), indexed by the LANDING
# TARGET's side, [0, 100)). JAX-only exactly like SAVED_MULTIHIT: CAPSULE_FIELDS (the version-1 native wire) is not
# widened, the copy joins every suspended key, and a native successor takes it by the engine's save rule.
SAVED_DELAYED_ACCURACY = "delayed_accuracy_draws"
DELAYED_ACCURACY_BOUND = 100   # transition.DELAYED_ACCURACY_BOUND, restated without importing JAX
_NO_DELAYED_ACCURACY = (0, 0)
# Gen 3 batch W06 (M03.R8 P4): the one saved suspended-turn copy of ChanceInputs.lock_fatigue (state.py lock_fatigue_draws
# [B,2] int32, BattleState position 100, per lane (2,); each side in [0, 4), the holder side's fatigue confusion 2 + v).
# JAX-only exactly like SAVED_MULTIHIT: the version-1 native wire (CAPSULE_FIELDS, unchanged; Rust v1 unchanged) has no such
# field, so the copy joins every suspended key and a native successor takes it by the engine's save rule.
SAVED_LOCK_FATIGUE = "lock_fatigue_draws"
LOCK_FATIGUE_BOUND = 4   # transition.LOCK_FATIGUE_BOUND, restated without importing JAX
_NO_LOCK_FATIGUE = (0, 0)
# Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2"): the one saved suspended-turn copy of ChanceInputs.item_pick (state.py
# item_pick_draws [B,2] int32, per lane (2,); each in [0, 60)). JAX-only exactly like SAVED_MULTIHIT: the version-1
# native wire (CAPSULE_FIELDS, unchanged) has no such field, so the copy joins every suspended key and a native successor
# takes it by the engine's save rule.
SAVED_ITEM_PICK = "item_pick_draws"
ITEM_PICK_BOUND = 60   # transition.ITEM_PICK_BOUND, restated without JAX
_NO_ITEM_PICK = (0, 0)
# Gen 3 batch W21 (WIRE-RULINGS P8, P9, I4.R5): the two saved I4 leaves, JAX-only exactly like SAVED_MULTIHIT
# (CAPSULE_FIELDS is unchanged). held_extra_draws (per lane (2,15), column c in [0, HELD_EXTRA_BOUNDS[c])) follows the same
# save rule: still suspended keeps the replayed copy, otherwise all zero. quick_claw_draw (a scalar in [-1, 5), -1 = no
# roll) does NOT: the engine keeps the turn's draw through every resumed step and past the turn's end, so a native
# successor of a resumed step carries the resumed value whether or not it is still suspended.
SAVED_QUICK_CLAW, SAVED_HELD_EXTRA = "quick_claw_draw", "held_extra_draws"
NO_QUICK_CLAW_ROLL, QUICK_CLAW_BOUND = -1, 5     # held_extra.NO_QUICK_CLAW_ROLL / QUICK_CLAW_BOUND, restated without JAX
HELD_EXTRA_BOUNDS = (100,) * 6 + (10,) * 9       # held_extra.HELD_EXTRA_BOUNDS, restated without JAX
HELD_EXTRA_WIDTH = len(HELD_EXTRA_BOUNDS)        # 15
_NO_HELD_EXTRA = ((0,) * HELD_EXTRA_WIDTH,) * 2
# Gen 3 batch W18 (G8 binding text): the one saved suspended-turn copy of ChanceInputs.crit_third (state.py
# crit_third_draws [B,2,6] int32, per lane (2, 6); each value in {0, 1, 2}; row = side, column = hit-1). JAX-only exactly
# like SAVED_MULTIHIT: the version-1 native wire (CAPSULE_FIELDS, unchanged) has no such field, so the copy joins
# every suspended key and a native successor takes it by the engine's save rule.
SAVED_CRIT_THIRD = "crit_third_draws"
CRIT_THIRD_HITS, CRIT_THIRD_BOUND = 6, 3   # critical.CRIT_THIRD_HITS / _BOUND, restated without JAX
_NO_CRIT_THIRD = ((0,) * CRIT_THIRD_HITS,) * 2
# Gen 3 batch W24 (reviewer ruling G, review fix 3): the PERSISTENT per-position lastItem (state.py last_item
# [B,2] int32, per lane (2,)). The bound certificate drops the inactive addresses, so the leaf joins every complete key
# here (required keyword-only `last_item` of _complete_key, no default): two states differing only in it are distinct
# futures. The version-1 native wire has no lastItem, so a native successor takes the bound input's (a replacement keeps it
# with the position); a resumed JAX successor whose last_item differs from the bound input's (an eat or use in the resumed
# step, which the native successor cannot carry) is refused by LAST_ITEM_RESUMED_UNREPRESENTED.
LAST_ITEM = mapping.LAST_ITEM_FIELD
LAST_ITEM_RESUMED_UNREPRESENTED = "LAST_ITEM_RESUMED_UNREPRESENTED"


def _last_item(data):
    """Gen 3 batch W24: the persistent last_item, validated without casting. Required (storage decoders establish a
    historical root's zero history or refuse before it reaches here; no zero is supplied here); exactly (2,)
    non-negative ints."""
    if LAST_ITEM not in data:
        raise ValueError("MISSING_LAST_ITEM")
    value = mapping._freeze(data[LAST_ITEM])
    try:
        shape = mapping._shape(value)
    except ValueError:
        shape = None
    if shape != (2,) or any(type(v) is not int or v < 0 for v in value):
        raise ValueError("INVALID_LAST_ITEM")
    return value


# Gen 3 batch W26 (WIRE-RULINGS M13.R8, X17; P7b): the one saved suspended-turn copy of ChanceInputs.conversion_type
# (state.py conversion_type_draws [B,2] int32, per lane (2,), each in [0, 12252240)). JAX-only exactly like SAVED_MULTIHIT:
# the version-1 native wire (CAPSULE_FIELDS, unchanged) has no such field, so the copy joins every suspended key and a
# native successor takes it by the engine's save rule.
SAVED_CONVERSION_TYPE = "conversion_type_draws"
CONVERSION_TYPE_BOUND = 12252240   # copy_moves.CONVERSION_TYPE_BOUND, restated without importing JAX
_NO_CONVERSION_TYPE = (0, 0)
# Gen 3 batch W27 (M15.R6 / G9, X12, X13): the one saved suspended-turn copy of ChanceInputs.bounce_accuracy (state.py
# bounce_accuracy_draws [B,2] int32, per lane (2,), each in [0, 100), indexed by the Magic Coat holder). JAX-only
# exactly like SAVED_MULTIHIT: the version-1 native wire (CAPSULE_FIELDS, unchanged) has no such field, so the copy
# joins every suspended key and a native successor takes it by the engine's save rule.
SAVED_BOUNCE_ACCURACY = "bounce_accuracy_draws"
BOUNCE_ACCURACY_BOUND = 100   # transition.BOUNCE_ACCURACY_BOUND, restated without JAX
_NO_BOUNCE_ACCURACY = (0, 0)


def _saved_cure(data):
    if data.get("pending_residual") and SAVED_CURE not in data:
        raise ValueError("MISSING_SAVED_SHED_SKIN_BLOCK")
    value=mapping._freeze(data.get(SAVED_CURE,(0,0)))
    if mapping._shape(value)!=(2,) or any(type(v) is not int or not 0<=v<100 for v in value):
        raise ValueError("INVALID_SAVED_SHED_SKIN_BLOCK")
    return value


def _saved_random_power(data):
    """The saved random_power copy, validated without casting: required on a pending root (the resumed step replays it),
    (0, 0) on a closed root without the leaf. Historical storage decoders zero-fill the leaf before it reaches here."""
    if data.get("pending_residual") and SAVED_RANDOM_POWER not in data:
        raise ValueError("MISSING_SAVED_RANDOM_POWER_BLOCK")
    value = mapping._freeze(data.get(SAVED_RANDOM_POWER, (0, 0)))
    if mapping._shape(value) != (2,) or any(type(v) is not int or not 0 <= v < RANDOM_POWER_BOUND for v in value):
        raise ValueError("INVALID_SAVED_RANDOM_POWER_BLOCK")
    return value


def _saved_residual_ties(data):
    """The saved residual_ties copy, validated without casting: required on a pending root (the resumed step replays all
    eight columns), all-zero on a closed root without the leaf (historical storage decoders zero-fill it before it reaches
    here). Integral; exactly the per-lane shape of the state leaf (8,); each column in [0, 2). A malformed or PARTIAL bank
    (fewer or more columns, a bool, a float, an out-of-range value) refuses; nothing is padded or truncated."""
    if data.get("pending_residual") and SAVED_RESIDUAL_TIES not in data:
        raise ValueError("MISSING_SAVED_RESIDUAL_TIES_BLOCK")
    value = mapping._freeze(data.get(SAVED_RESIDUAL_TIES, _NO_RESIDUAL_TIES))
    if (mapping._shape(value) != (RESIDUAL_TIES_COLUMNS,)
            or any(type(v) is not int or not 0 <= v < RESIDUAL_TIES_BOUND for v in value)):
        raise ValueError("INVALID_SAVED_RESIDUAL_TIES_BLOCK")
    return value


def _saved_multihit(data):
    """Gen 3 batch W05: the saved multihit copy, validated without casting: required on a pending root (the resumed step
    replays all forty cells, dormant columns included), all-zero on a closed root without the leaf (historical pre-W05
    storage decoders zero-fill it before it reaches here). Integral; exactly the per-lane shape of the state leaf (2, 20);
    cell [s][c] in [0, MULTIHIT_BOUNDS[c]). A malformed or PARTIAL bank (a missing seat or column, an extra one, a ragged
    row, a bool, a float, a non-number, an out-of-range value) refuses by name; nothing is padded, truncated or cast."""
    if data.get("pending_residual") and SAVED_MULTIHIT not in data:
        raise ValueError("MISSING_SAVED_MULTIHIT_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_MULTIHIT, _NO_MULTIHIT))
        shape = mapping._shape(value)   # raises on a float, a string, None or a ragged/empty row
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_MULTIHIT_BLOCK") from None
    if (shape != (2, MULTIHIT_WIDTH)
            or any(type(v) is not int or not 0 <= v < bound
                   for row in value for v, bound in zip(row, MULTIHIT_BOUNDS, strict=True))):
        raise ValueError("INVALID_SAVED_MULTIHIT_BLOCK")
    return value


def _saved_delayed_accuracy(data):
    """Gen 3 batch W08: the saved delayed_accuracy copy, validated without casting: required on a pending root (the resumed
    order-11 pass replays it), (0, 0) on a closed root without the leaf (historical pre-W08 storage decoders zero-fill it
    before it reaches here). Integral; exactly (2,); each side in [0, 100). A malformed or partial copy refuses."""
    if data.get("pending_residual") and SAVED_DELAYED_ACCURACY not in data:
        raise ValueError("MISSING_SAVED_DELAYED_ACCURACY_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_DELAYED_ACCURACY, _NO_DELAYED_ACCURACY))
        shape = mapping._shape(value)
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_DELAYED_ACCURACY_BLOCK") from None
    if shape != (2,) or any(type(v) is not int or not 0 <= v < DELAYED_ACCURACY_BOUND for v in value):
        raise ValueError("INVALID_SAVED_DELAYED_ACCURACY_BLOCK")
    return value


def _saved_lock_fatigue(data):
    """Gen 3 batch W06: the saved lock_fatigue copy, validated without casting, as _saved_multihit: required on a
    pending root (the resumed step replays the ORIGINAL draw), (0, 0) on a closed root without the leaf (historical storage
    decoders zero-fill it before it reaches here). Integral; exactly the per-lane shape (2,); each side in [0, 4). A
    malformed or partial bank (a float or non-number included) refuses by name; nothing is padded, truncated or cast."""
    if data.get("pending_residual") and SAVED_LOCK_FATIGUE not in data:
        raise ValueError("MISSING_SAVED_LOCK_FATIGUE_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_LOCK_FATIGUE, _NO_LOCK_FATIGUE))
        shape = mapping._shape(value)   # raises on a float, a string, None or a ragged/empty row
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_LOCK_FATIGUE_BLOCK") from None
    if shape != (2,) or any(type(v) is not int or not 0 <= v < LOCK_FATIGUE_BOUND for v in value):
        raise ValueError("INVALID_SAVED_LOCK_FATIGUE_BLOCK")
    return value


def _saved_item_pick(data):
    """Gen 3 batch W19: the saved item_pick copy, validated without casting: required on a pending root (the resumed step
    replays both sides), (0, 0) on a closed root without the leaf (historical storage decoders zero-fill it before it
    reaches here). Integral; exactly (2,); each in [0, 60). A malformed or partial bank refuses; nothing is padded."""
    if data.get("pending_residual") and SAVED_ITEM_PICK not in data:
        raise ValueError("MISSING_SAVED_ITEM_PICK_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_ITEM_PICK, _NO_ITEM_PICK))
        shape = mapping._shape(value)
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_ITEM_PICK_BLOCK") from None
    if shape != (2,) or any(type(v) is not int or not 0 <= v < ITEM_PICK_BOUND for v in value):
        raise ValueError("INVALID_SAVED_ITEM_PICK_BLOCK")
    return value


def _saved_quick_claw(data):
    """Gen 3 batch W21: the saved quick_claw_draw, validated without casting: required on a pending root (the resumed step
    sorts with it), -1 (no roll) on a closed root without the leaf. An exact int in [-1, 5)."""
    if data.get("pending_residual") and SAVED_QUICK_CLAW not in data:
        raise ValueError("MISSING_SAVED_QUICK_CLAW_DRAW")
    value = data.get(SAVED_QUICK_CLAW, NO_QUICK_CLAW_ROLL)
    if type(value) is not int or not NO_QUICK_CLAW_ROLL <= value < QUICK_CLAW_BOUND:
        raise ValueError("INVALID_SAVED_QUICK_CLAW_DRAW")
    return value


def _saved_held_extra(data):
    """Gen 3 batch W21: the saved held_extra copy, validated without casting, exactly like _saved_multihit: required on a
    pending root (the resumed step replays all thirty cells, reserved columns included), all-zero on a closed root
    without the leaf; shape (2, 15); cell [s][c] in [0, HELD_EXTRA_BOUNDS[c]). Nothing is padded, truncated or cast."""
    if data.get("pending_residual") and SAVED_HELD_EXTRA not in data:
        raise ValueError("MISSING_SAVED_HELD_EXTRA_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_HELD_EXTRA, _NO_HELD_EXTRA))
        shape = mapping._shape(value)
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_HELD_EXTRA_BLOCK") from None
    if (shape != (2, HELD_EXTRA_WIDTH)
            or any(type(v) is not int or not 0 <= v < bound
                   for row in value for v, bound in zip(row, HELD_EXTRA_BOUNDS, strict=True))):
        raise ValueError("INVALID_SAVED_HELD_EXTRA_BLOCK")
    return value


def _saved_crit_third(data):
    """Gen 3 batch W18: the saved crit_third copy, validated without casting: required on a pending root (the resumed step
    replays both rows and all six hit columns), all-zero on a closed root without the leaf (historical storage decoders
    zero-fill it, or refuse, before it reaches here). Integral; exactly (2, 6); each value in [0, 3). A malformed or
    PARTIAL bank (ragged rows included) refuses by name; nothing is padded or truncated."""
    if data.get("pending_residual") and SAVED_CRIT_THIRD not in data:
        raise ValueError("MISSING_SAVED_CRIT_THIRD_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_CRIT_THIRD, _NO_CRIT_THIRD))
        shape = mapping._shape(value)   # raises on a float, a string, None or a ragged/empty row
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_CRIT_THIRD_BLOCK") from None
    if (shape != (2, CRIT_THIRD_HITS)
            or any(type(v) is not int or not 0 <= v < CRIT_THIRD_BOUND for v in _leaves(value))):
        raise ValueError("INVALID_SAVED_CRIT_THIRD_BLOCK")
    return value


def _saved_conversion_type(data):
    """Gen 3 batch W26: the saved conversion_type copy, validated without casting: required on a pending root (the resumed
    step replays it), (0, 0) on a closed root without the leaf (historical storage decoders zero-fill it before it reaches
    here). Integral; exactly the per-lane shape (2,); each value in [0, 12252240). A malformed or partial bank refuses."""
    if data.get("pending_residual") and SAVED_CONVERSION_TYPE not in data:
        raise ValueError("MISSING_SAVED_CONVERSION_TYPE_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_CONVERSION_TYPE, _NO_CONVERSION_TYPE))
        shape = mapping._shape(value)   # raises on a float, a string, None or a ragged/empty row
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_CONVERSION_TYPE_BLOCK") from None
    if shape != (2,) or any(type(v) is not int or not 0 <= v < CONVERSION_TYPE_BOUND for v in value):
        raise ValueError("INVALID_SAVED_CONVERSION_TYPE_BLOCK")
    return value


def _saved_bounce_accuracy(data):
    """Gen 3 batch W27: the saved bounce_accuracy copy, validated without casting: required on a pending root (the resumed
    step replays it), (0, 0) on a closed root without the leaf (historical storage decoders zero-fill it before it reaches
    here). Integral; exactly the per-lane shape (2,); each value in [0, 100). A malformed or partial bank refuses; nothing
    is padded or truncated."""
    if data.get("pending_residual") and SAVED_BOUNCE_ACCURACY not in data:
        raise ValueError("MISSING_SAVED_BOUNCE_ACCURACY_BLOCK")
    try:
        value = mapping._freeze(data.get(SAVED_BOUNCE_ACCURACY, _NO_BOUNCE_ACCURACY))
        shape = mapping._shape(value)
    except (ValueError, TypeError):
        raise ValueError("INVALID_SAVED_BOUNCE_ACCURACY_BLOCK") from None
    if shape != (2,) or any(type(v) is not int or not 0 <= v < BOUNCE_ACCURACY_BOUND for v in value):
        raise ValueError("INVALID_SAVED_BOUNCE_ACCURACY_BLOCK")
    return value
_EFFECT_BOUNDS = (16, 16, 4, 2, 2)
_NO_BLOCK = ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0))


def _saved_block(data):
    value = mapping._freeze(data[SAVED_BLOCK]) if SAVED_BLOCK in data else _NO_BLOCK
    if (mapping._shape(value) != (2, 5) or any(type(v) is not int for v in _leaves(value))
            or any(not 0 <= v < bound for row in value for v, bound in zip(row, _EFFECT_BOUNDS, strict=True))):
        raise ValueError("INVALID_SAVED_EFFECT_BLOCK")
    return value


@dataclass(frozen=True)
class SuspendedNativeInput:
    raw_native: str
    raw_jax: tuple
    capsule: tuple
    certificate: mapping.Certificate
    source_certificate: mapping.Certificate
    integrity_sha256: str


@dataclass(frozen=True)
class ConditionedFuture(mapping.CanonicalFuture):
    capsule: tuple = ()


def _binding_digest(raw_native, raw_jax, capsule, certificate, source_certificate):
    payload = [raw_native, raw_jax, capsule, asdict(certificate), asdict(source_certificate)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _check_binding(value):
    _saved_cure(dict(value.raw_jax))
    _saved_random_power(dict(value.raw_jax))
    _saved_residual_ties(dict(value.raw_jax))
    _saved_multihit(dict(value.raw_jax))
    _saved_delayed_accuracy(dict(value.raw_jax))
    _saved_lock_fatigue(dict(value.raw_jax))
    _saved_item_pick(dict(value.raw_jax))
    _saved_quick_claw(dict(value.raw_jax))
    _saved_held_extra(dict(value.raw_jax))
    _saved_crit_third(dict(value.raw_jax))
    _last_item(dict(value.raw_jax))
    _saved_conversion_type(dict(value.raw_jax))
    _saved_bounce_accuracy(dict(value.raw_jax))
    if (value.integrity_sha256 != _binding_digest(value.raw_native, value.raw_jax,
            value.capsule, value.certificate, value.source_certificate)
            or value.certificate.input_fields != value.raw_jax
            or _from_data(dict(value.raw_jax)) != value.capsule):
        raise ValueError("SUSPENSION_BINDING_CHANGED")


def _leaves(value):
    if isinstance(value, tuple):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _capsule(values):
    """Validate every typed coordinate without casting or replacing its value."""
    if set(values) != {*CAPSULE_FIELDS, "version", "schema"}:
        raise ValueError("CAPSULE_FIELDS_MISMATCH")
    if type(values["version"]) is not int or values["version"] != 1 or values["schema"] != "pokezero.suspended-turn":
        raise ValueError("CAPSULE_SCHEMA_MISMATCH")
    result = {}
    for field in CAPSULE_FIELDS:
        value = mapping._freeze(values[field])
        if mapping._shape(value) != mapping.SHAPES[field]:
            raise ValueError("CAPSULE_FIELD_SHAPE: " + field)
        wanted = bool if field in _BOOLEANS else int
        if any(type(v) is not wanted for v in _leaves(value)):
            raise ValueError("CAPSULE_FIELD_TYPE: " + field)
        result[field] = value
    for field in ("replacement_count", "turn", "keys"):
        if any(not 0 <= v < 2**32 for v in _leaves(result[field])):
            raise ValueError("CAPSULE_FIELD_RANGE: " + field)
    if result["queued_actor"] not in (-1, 0, 1):
        raise ValueError("INVALID_QUEUED_ACTOR")
    if any(not 0 <= v < 4 for v in result["queued_actions"]):
        raise ValueError("INVALID_QUEUED_SLOT")
    if result["queued_stall"] != (0, 0):
        raise ValueError("UNSUPPORTED_QUEUED_STALL")
    if any(not 0 <= v < bound for row in result["residual_draws"] for v, bound in zip(row, _DRAW_BOUNDS, strict=True)):
        raise ValueError("INVALID_SAVED_ORDINARY_DRAW")
    for field, bound in (("phazing_draws", 60), ("secondary_draws", 100), ("sleep_talk_draws", 60)):
        if any(not 0 <= v < bound for v in result[field]):
            raise ValueError("INVALID_SAVED_DRAW: " + field)
    return tuple((name, result[name]) for name in CAPSULE_FIELDS)


def _from_data(data):
    return _capsule({**{name: data[name] for name in CAPSULE_FIELDS},
                     "version": 1, "schema": "pokezero.suspended-turn"})


def suspended_input_from_jax(state, index, metadata, *, certificate, module=None, native_successor=None):
    """Bind an explicit suspension to retained original constructor provenance.

    This verifies physical construction and capsule types. The native API then
    checks its narrow mechanic/replacement domain before executing a transition.
    The ordinary constructor and ordinary canonicalizers continue to refuse
    suspended states. No pending field is cleared to get through their guards.
    """
    raw = ()
    native_wire = None
    try:
        data = mapping._sample(state, index)
        raw = mapping._freeze(data)
        _saved_cure(data)
        _saved_random_power(data)
        _saved_residual_ties(data)
        _saved_multihit(data)
        _saved_delayed_accuracy(data)
        _saved_lock_fatigue(data)
        _saved_item_pick(data)
        _saved_quick_claw(data)
        _saved_held_extra(data)
        _saved_crit_third(data)
        _last_item(data)
        _saved_conversion_type(data)
        if not isinstance(certificate, mapping.Certificate):
            raise ValueError("SUSPENSION_PROVENANCE_REQUIRED")
        required_static = {f"{side}.pokemon[{p}]" for side in mapping.SIDE_NAMES for p in range(6)}
        if set(dict(certificate.static_native)) != required_static or not certificate.input_fields:
            raise ValueError("INCOMPLETE_SUSPENSION_PROVENANCE")
        expected, gaps, static, last, damage = mapping._prepare(
            data, metadata, certificate, boundary="suspended")
        if (last, damage) != (certificate.conditional_last, certificate.conditional_damage):
            gaps.append(mapping.Gap("moves", "CONDITIONAL_MECHANICS_CHANGED", "Original constructor tracking context differs"))
        if gaps:
            return mapping.Refused(tuple(gaps), raw)
        capsule = _from_data(data)
        # The native successor is the crate's oracle input; it implements the champion's rules only (search_world).
        require_native_oracle_revision('conditioned_future.suspended_input_from_jax')
        module = import_module("poke_engine") if module is None else module
        if native_successor is not None:
            if not isinstance(native_successor, ConditionedFuture) or native_successor.capsule != capsule:
                raise ValueError("NATIVE_SUCCESSOR_CAPSULE_MISMATCH")
            if (native_successor.certificate.static_native != certificate.static_native
                    or native_successor.certificate.metadata_sha256 != certificate.metadata_sha256):
                raise ValueError("NATIVE_SUCCESSOR_PROVENANCE_MISMATCH")
            native_wire = native_successor.raw_native
        else:
            native_wire = mapping._construct_native(expected, module).to_string()
        if type(native_wire) is not str:
            raise ValueError("NATIVE_WIRE_REQUIRED")
        physical = mapping._native_wire(native_wire)
        _pending_context(physical, capsule)
        alive = [any(mon["hp"] > 0 for mon in physical[side]["pokemon"]) for side in mapping.SIDE_NAMES]
        done = not all(alive)
        # Gen 3 batch W17: the root's party order is a declared external carry; the native wire has no such field. A bound
        # native successor's own order is checked against it below (NATIVE_SUCCESSOR_KEY_MISMATCH).
        physical[mapping.PARTY_ORDER_FIELD] = expected[mapping.PARTY_ORDER_FIELD]
        physical.update(derived_done=done,
            derived_winner=-1 if not done else 0 if alive[0] else 1 if alive[1] else 2,
            conditional_last=last, conditional_damage=damage)
        differences = mapping.field_differences(tuple(mapping._flat(expected)), tuple(mapping._flat(physical)))
        if differences:
            return mapping.Refused((mapping.Gap("native", "CONSTRUCTION_NOT_LOSSLESS", repr(differences)),), raw, native_wire)
        policies = dict(certificate.field_policies)
        paths = dict(certificate.field_native_paths)
        for name in CAPSULE_FIELDS:
            policies[name] = "active suspended-turn capsule; retained exactly"
            paths[name] = ("CONDITIONED_CAPSULE:" + name,)
        bound_certificate = replace(certificate, field_policies=tuple(sorted(policies.items())),
            field_native_paths=tuple(sorted(paths.items())), input_fields=raw,
            static_native=static, inactive_addresses=())
        if native_successor is not None:
            complete = _complete_key(mapping.CanonicalFuture(tuple(mapping._flat(expected)),
                bound_certificate, raw, native_wire), capsule, _saved_block(data), _saved_cure(data),
                _saved_random_power(data), saved_residual_ties=_saved_residual_ties(data),
                saved_multihit=_saved_multihit(data), saved_delayed_accuracy=_saved_delayed_accuracy(data),
                saved_lock_fatigue=_saved_lock_fatigue(data), saved_item_pick=_saved_item_pick(data),
                saved_quick_claw=_saved_quick_claw(data), saved_held_extra=_saved_held_extra(data),
                saved_crit_third=_saved_crit_third(data), last_item=_last_item(data),
                saved_conversion_type=_saved_conversion_type(data),
                saved_bounce_accuracy=_saved_bounce_accuracy(data))
            if complete.key != native_successor.key:
                raise ValueError("NATIVE_SUCCESSOR_KEY_MISMATCH")
        digest = _binding_digest(native_wire, raw, capsule, bound_certificate, certificate)
        return SuspendedNativeInput(native_wire, raw, capsule, bound_certificate, certificate, digest)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        return mapping.Refused((mapping.Gap("suspension", "SUSPENSION_INPUT_REFUSED", str(error)),), raw, native_wire)


def _complete_key(physical, capsule, saved_block, saved_cure, saved_random_power, *, saved_residual_ties, saved_multihit,
                  saved_delayed_accuracy, saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,
                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy):
    if isinstance(physical, mapping.Refused):
        return physical
    # Complete physical state and all future-reused/external carry participate.
    # No capsule field can disappear merely because physical HP agrees.
    # Gen 3 batch W03b amendment: saved_random_power is required (no default), so a caller that predates the saved copy
    # fails loudly instead of keying a suspended future without it.
    # Gen 3 wave-1 integration (W13 binding): saved_residual_ties is a REQUIRED KEYWORD-ONLY argument (no default; the five
    # positional arguments above are unchanged), validated here again so no caller can key a malformed or partial bank.
    # Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q3): saved_multihit likewise, after saved_residual_ties: REQUIRED
    # KEYWORD-ONLY (no default), re-validated here; all forty cells join the key, dormant columns included.
    # Gen 3 batch W08 (wave-3 integration): saved_delayed_accuracy likewise, after saved_multihit.
    saved_residual_ties = _saved_residual_ties({SAVED_RESIDUAL_TIES: saved_residual_ties})
    saved_multihit = _saved_multihit({SAVED_MULTIHIT: saved_multihit})
    saved_delayed_accuracy = _saved_delayed_accuracy({SAVED_DELAYED_ACCURACY: saved_delayed_accuracy})
    # Gen 3 batch W06: saved_lock_fatigue is a fourth REQUIRED KEYWORD-ONLY argument (no default, no silent zero), after
    # saved_delayed_accuracy, re-validated the same way.
    saved_lock_fatigue = _saved_lock_fatigue({SAVED_LOCK_FATIGUE: saved_lock_fatigue})
    # Gen 3 batch W19 (wave 6): saved_item_pick likewise, after saved_lock_fatigue: REQUIRED KEYWORD-ONLY (no default, no
    # silent zero bank), re-validated here and appended to the key's saved banks.
    saved_item_pick = _saved_item_pick({SAVED_ITEM_PICK: saved_item_pick})
    # Gen 3 batch W21 (P8, P9): both I4 leaves likewise: REQUIRED KEYWORD-ONLY, re-validated, every cell in the key.
    saved_quick_claw = _saved_quick_claw({SAVED_QUICK_CLAW: saved_quick_claw})
    saved_held_extra = _saved_held_extra({SAVED_HELD_EXTRA: saved_held_extra})
    # Gen 3 batch W18 (G8): saved_crit_third is likewise a REQUIRED KEYWORD-ONLY argument (no default), validated again.
    saved_crit_third = _saved_crit_third({SAVED_CRIT_THIRD: saved_crit_third})
    # Gen 3 batch W24 (review fix 3): the persistent last_item, a REQUIRED KEYWORD-ONLY argument (no default),
    # validated the same way and keyed under "persistent" (it is no saved chance copy).
    last_item = _last_item({LAST_ITEM: last_item})
    # Gen 3 batch W26 (P7b): saved_conversion_type likewise: REQUIRED KEYWORD-ONLY, re-validated here.
    saved_conversion_type = _saved_conversion_type({SAVED_CONVERSION_TYPE: saved_conversion_type})
    # Gen 3 batch W27 (G9): saved_bounce_accuracy likewise: REQUIRED KEYWORD-ONLY, re-validated here.
    saved_bounce_accuracy = _saved_bounce_accuracy({SAVED_BOUNCE_ACCURACY: saved_bounce_accuracy})
    # Gen 3 batch W17 (G1): both sides' party order is part of the physical key (future_state), suspended or completed. A
    # physical key without all twelve entries is not a complete future.
    if sum(name.startswith(mapping.PARTY_ORDER_FIELD + "[") for name, _ in physical.key) != 12:
        raise ValueError("PARTY_ORDER_UNAVAILABLE")
    return ConditionedFuture(tuple(sorted((*physical.key,
        *mapping._flat({"capsule": dict(capsule), "saved": {SAVED_BLOCK: saved_block,SAVED_CURE: saved_cure,
                                                            SAVED_RANDOM_POWER: saved_random_power,
                                                            SAVED_RESIDUAL_TIES: saved_residual_ties,
                                                            SAVED_MULTIHIT: saved_multihit,
                                                            SAVED_DELAYED_ACCURACY: saved_delayed_accuracy,
                                                            SAVED_LOCK_FATIGUE: saved_lock_fatigue,
                                                            SAVED_ITEM_PICK: saved_item_pick,
                                                            SAVED_QUICK_CLAW: saved_quick_claw,
                                                            SAVED_HELD_EXTRA: saved_held_extra,
                                                            SAVED_CRIT_THIRD: saved_crit_third,
                                                            SAVED_CONVERSION_TYPE: saved_conversion_type,
                                                            SAVED_BOUNCE_ACCURACY: saved_bounce_accuracy},
                        "persistent": {LAST_ITEM: last_item}})))),
        physical.certificate, physical.raw_jax, physical.raw_native, capsule)


def _pending_context(physical, capsule):
    """Validate physical pending flags and exact queued identity together."""
    c = dict(capsule)
    sides = [physical[side] for side in mapping.SIDE_NAMES]
    forced = tuple(side["force_switch"] for side in sides)
    baton = tuple(side["baton_passing"] for side in sides)
    if not c["pending_residual"] or forced != c["forced_switch"] or baton != c["baton_pass"] or sum(forced) not in (1, 2):
        raise ValueError("SUSPENSION_FLAGS_MISMATCH")
    replacing = forced.index(True)
    active = sides[replacing]["pokemon"][int(sides[replacing]["active_index"])]
    direct = sum(forced) == 1 and baton == forced and c["replacement_count"] == 0 and active["hp"] > 0
    chain = (not any(baton) and 0 <= c["replacement_count"] <= 5 and c["queued_actor"] == -1
        and all(not requested or (side["pokemon"][int(side["active_index"])]["hp"] == 0
            and any(p["hp"] > 0 for p in side["pokemon"])) for side, requested in zip(sides, forced)))
    if not (direct or chain):
        raise ValueError("UNSUPPORTED_SUSPENSION_QUEUE")
    if c["queued_actor"] == -1:
        if c["queued_actions"] != (0, 0) or any(side["switch_out_move_second_saved_move"] != "none" for side in sides):
            raise ValueError("UNSUPPORTED_EMPTY_QUEUE_CONTEXT")
    else:
        actor = c["queued_actor"]
        if sum(forced) != 1 or actor != 1-replacing or sides[replacing]["switch_out_move_second_saved_move"] != "none":
            raise ValueError("UNSUPPORTED_SUSPENSION_QUEUE")
        waiter = sides[actor]
        move = waiter["pokemon"][int(waiter["active_index"])]["moves"][c["queued_actions"][actor]]["id"]
        if waiter["switch_out_move_second_saved_move"] != move:
            raise ValueError("QUEUED_COMMITMENT_MISMATCH")


def canonical_resumed_jax(state, index, metadata, *, native_input):
    if not isinstance(native_input, SuspendedNativeInput):
        return mapping.Refused((mapping.Gap("suspension", "INPUT_NOT_BOUND", "Suspended input required"),))
    try:
        _check_binding(native_input)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        return mapping.Refused((mapping.Gap("suspension", "SUSPENSION_BINDING_CHANGED", str(error)),),
            native_input.raw_jax, native_input.raw_native)
    try:
        data = mapping._sample(state, index)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        return mapping.Refused((mapping.Gap("suspension", "INVALID_SUCCESSOR", str(error)),))
    if data["pending_residual"]:
        try:
            expected, gaps, _, last, damage = mapping._prepare(data, metadata,
                native_input.certificate, boundary="suspended")
            if (last, damage) != (native_input.certificate.conditional_last, native_input.certificate.conditional_damage):
                raise ValueError("CONDITIONAL_MECHANICS_CHANGED")
            if gaps:
                return mapping.Refused(tuple(gaps), mapping._freeze(data))
            physical = mapping.CanonicalFuture(tuple(mapping._flat(expected)),
                native_input.certificate, mapping._freeze(data))
        except (ValueError, TypeError, KeyError, IndexError) as error:
            return mapping.Refused((mapping.Gap("suspension", "UNSUPPORTED_PENDING_SUCCESSOR", str(error)),),mapping._freeze(data))
    else:
        physical = mapping.canonical_jax_future(state, index, metadata, certificate=native_input.certificate)
    try:
        sampled = mapping._sample(state, index)
        resumed_last = _last_item(sampled)
        if resumed_last != _last_item(dict(native_input.raw_jax)):
            return mapping.Refused((*getattr(physical, "gaps", ()), mapping.Gap("suspension", LAST_ITEM_RESUMED_UNREPRESENTED,
                "An item was eaten or used in the resumed step; the native successor has no lastItem to carry it")),
                physical.raw_jax)
        return _complete_key(physical, _from_data(sampled), _saved_block(sampled), _saved_cure(sampled),
            _saved_random_power(sampled), saved_residual_ties=_saved_residual_ties(sampled),
            saved_multihit=_saved_multihit(sampled), saved_delayed_accuracy=_saved_delayed_accuracy(sampled),
            saved_lock_fatigue=_saved_lock_fatigue(sampled), saved_item_pick=_saved_item_pick(sampled),
            saved_quick_claw=_saved_quick_claw(sampled), saved_held_extra=_saved_held_extra(sampled),
            saved_crit_third=_saved_crit_third(sampled), last_item=resumed_last,
            saved_conversion_type=_saved_conversion_type(sampled),
            saved_bounce_accuracy=_saved_bounce_accuracy(sampled))
    except (ValueError, TypeError, KeyError, IndexError) as error:
        return mapping.Refused((mapping.Gap("capsule", "INVALID_SUCCESSOR_CAPSULE", str(error)),),
            physical.raw_jax)


def _resume_installations(native_input, replacement):
    """Gen 3 batch W17: the resumed step's installation evidence per side, from the bound request and suspended root.

    A requested side installs its named replacement. The queued actor is the only move user, so only it can drag, and only
    with a move of its own active (Sleep Talk calls its own moves). No Pursuit can stop a replacement."""
    from .party_order import InstallEvidence
    root = dict(native_input.capsule)
    physical = mapping._native_wire(native_input.raw_native)
    forced, actor = root["forced_switch"], root["queued_actor"]
    drag = False
    if actor in (0, 1):
        side = physical[mapping.SIDE_NAMES[actor]]
        drag = bool(mapping.DRAG_MOVES & {move["id"] for move in side["pokemon"][int(side["active_index"])]["moves"]})
    named = (replacement,) * 2 if type(replacement) is int else tuple(replacement)
    if any(forced[side] and named[side] is None for side in range(2)):
        raise ValueError("INVALID_REPLACEMENT_INDICES")
    return tuple(InstallEvidence(named[side] if forced[side] else None, drag and actor == 1 - side) for side in range(2))


def native_successors(native_input, replacement, entry_ties, *, module=None, rules=None):
    """Return every positive successor, or a refusal for the entire request.

    The replacement is supplied by the caller; this function chooses no action.
    Unsupported native context is never retried with ordinary enumeration.
    """
    if not isinstance(native_input, SuspendedNativeInput):
        return mapping.Refused((mapping.Gap("suspension", "INPUT_NOT_BOUND", "Suspended input required"),))
    try:
        request = mapping._freeze({"replacement_index": replacement, "entry_ties": entry_ties})
    except (ValueError, TypeError):
        request = (("replacement_index", repr(replacement)), ("entry_ties", repr(entry_ties)))
    offending = None
    def refuse(code, detail):
        if offending is not None:
            detail = json.dumps({"reason": detail, "offending_successor": offending}, sort_keys=True)
        return mapping.Refused((mapping.Gap("suspension", code, detail),),
            native_input.raw_jax, native_input.raw_native, raw_actions=request)
    try:
        if type(replacement) is int:
            if not 0 <= replacement < 6:
                raise ValueError("INVALID_REPLACEMENT_INDEX")
            choices = None
        else:
            choices = mapping._freeze(replacement)
            if (not isinstance(choices, tuple) or len(choices) != 2
                    or any(v is not None and (type(v) is not int or not 0 <= v < 6) for v in choices)):
                raise ValueError("INVALID_REPLACEMENT_INDICES")
        ties = mapping._freeze(entry_ties)
        if not isinstance(ties, tuple) or len(ties) != 2 or any(type(v) is not int or v not in (0, 1) for v in ties):
            raise ValueError("INVALID_ENTRY_TIES")
        _check_binding(native_input)
        require_native_oracle_revision('conditioned_future.native_successors', rules)
        module = import_module("pokezero_search") if module is None else module
        if getattr(module, "CONDITIONED_ORACLE_ENABLED", False) is not True:
            raise ValueError("CONDITIONED_ORACLE_REQUIRED")
        capsule = dict(native_input.capsule, version=1, schema="pokezero.suspended-turn")
        installations = _resume_installations(native_input, replacement if choices is None else choices)
        resumed_block = _saved_block(dict(native_input.raw_jax))
        resumed_random_power = _saved_random_power(dict(native_input.raw_jax))
        # Gen 3 wave-1 integration: the resumed step's saved residual_ties copy, carried by the same save rule.
        resumed_residual_ties = _saved_residual_ties(dict(native_input.raw_jax))
        # Gen 3 batch W05 (wave-2 refit): and its saved multihit copy. A successor still suspended keeps exactly this
        # copy (the engine re-saves the replayed bank on a repeated suspension); a completed successor carries all zero.
        resumed_multihit = _saved_multihit(dict(native_input.raw_jax))
        # Gen 3 batch W08 (wave-3 integration): and its saved delayed_accuracy copy, by the same save rule.
        resumed_delayed_accuracy = _saved_delayed_accuracy(dict(native_input.raw_jax))
        # Gen 3 batch W06: and its saved lock_fatigue copy (the original draw through repeated suspension).
        resumed_lock_fatigue = _saved_lock_fatigue(dict(native_input.raw_jax))
        # Gen 3 batch W19 (wave 6): and the saved item_pick copy, by the same save rule.
        resumed_item_pick = _saved_item_pick(dict(native_input.raw_jax))
        # Gen 3 batch W21: the saved held_extra copy by the same rule; quick_claw_draw is kept by every resumed step
        # (held_extra.turn_quick_claw_draw), completed or not.
        resumed_quick_claw = _saved_quick_claw(dict(native_input.raw_jax))
        resumed_held_extra = _saved_held_extra(dict(native_input.raw_jax))
        # Gen 3 batch W18 (G8): and its saved crit_third copy, the original block through every repeated pause.
        resumed_crit_third = _saved_crit_third(dict(native_input.raw_jax))
        # Gen 3 batch W24: the persistent last_item, the bound input's on every branch (pending or not).
        resumed_last_item = _last_item(dict(native_input.raw_jax))
        # Gen 3 batch W26: and the saved conversion_type copy, by the same rule (kept while still suspended, else 0).
        resumed_conversion_type = _saved_conversion_type(dict(native_input.raw_jax))
        # Gen 3 batch W27: and the saved bounce_accuracy copy, by the same rule (kept while still suspended, else 0).
        resumed_bounce_accuracy = _saved_bounce_accuracy(dict(native_input.raw_jax))
        if choices is None:
            report = json.loads(module.conditioned_resume(native_input.raw_native, json.dumps(capsule), replacement, ties))
        else:
            report = json.loads(module.conditioned_resume_joint(native_input.raw_native, json.dumps(capsule), choices, ties))
        if set(report) != {"version", "branches"} or report["version"] != 1 or not isinstance(report["branches"], list):
            raise ValueError("INVALID_CONDITIONED_REPORT")
        results = []
        for branch in report["branches"]:
            offending = branch
            mass = branch["percentage"]
            if type(mass) not in (int, float) or not math.isfinite(mass) or mass <= 0:
                raise ValueError("INVALID_CONDITIONAL_MASS")
            try:
                carry = _capsule(branch["capsule"])
                if dict(carry)["pending_residual"]:
                    _pending_context(mapping._native_wire(branch["state"]), carry)
                    physical = mapping._canonical_native_future(branch["state"],
                        native_input.certificate, boundary="suspended", installations=installations)
                else:
                    physical = mapping.canonical_native_future(branch["state"], native_input.certificate,
                        installations=installations)
            except (ValueError, TypeError, KeyError, IndexError) as error:
                return refuse("UNSUPPORTED_POSITIVE_SUCCESSOR", str(error))
            if isinstance(physical, mapping.Refused):
                return refuse("UNSUPPORTED_POSITIVE_SUCCESSOR", repr(physical.gaps))
            if any(dict(carry)["baton_pass"]) and not dict(carry)["pending_residual"]:
                return refuse("UNSUPPORTED_POSITIVE_SUCCESSOR", "Successor is still suspended")
            results.append((mass / 100, _complete_key(physical, carry,
                resumed_block if dict(carry)["pending_residual"] else _NO_BLOCK,
                _saved_cure(dict(native_input.raw_jax)) if dict(carry)["pending_residual"] else (0,0),
                resumed_random_power if dict(carry)["pending_residual"] else (0, 0),
                saved_residual_ties=resumed_residual_ties if dict(carry)["pending_residual"] else _NO_RESIDUAL_TIES,
                saved_multihit=resumed_multihit if dict(carry)["pending_residual"] else _NO_MULTIHIT,
                saved_delayed_accuracy=(resumed_delayed_accuracy if dict(carry)["pending_residual"]
                                        else _NO_DELAYED_ACCURACY),
                saved_lock_fatigue=(resumed_lock_fatigue if dict(carry)["pending_residual"]
                                    else _NO_LOCK_FATIGUE),
                saved_item_pick=(resumed_item_pick if dict(carry)["pending_residual"]
                                 else _NO_ITEM_PICK),
                saved_quick_claw=resumed_quick_claw,
                saved_held_extra=resumed_held_extra if dict(carry)["pending_residual"] else _NO_HELD_EXTRA,
                saved_crit_third=resumed_crit_third if dict(carry)["pending_residual"] else _NO_CRIT_THIRD,
                last_item=resumed_last_item,
                saved_conversion_type=resumed_conversion_type if dict(carry)["pending_residual"] else _NO_CONVERSION_TYPE,
                saved_bounce_accuracy=resumed_bounce_accuracy if dict(carry)["pending_residual"] else _NO_BOUNCE_ACCURACY)))
        if not results or abs(math.fsum(mass for mass, _ in results) - 1) > 1e-6:
            raise ValueError("CONDITIONAL_MASS_NOT_ONE")
        return tuple(results)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        return refuse("CONDITIONED_CONTINUATION_REFUSED", str(error))
