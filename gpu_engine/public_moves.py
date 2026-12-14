"""Device move-reveal/PP and active last-move consumers for public inputs.

Running Pressure and Transform flags must come from public ability/Transform
consumers, never the sampled opponent's physical state. The raw protocol adapter
and those consumers remain required before production encoder admission. This
ports reveal/PP/last-used fields only: move-triggered choice/item inference,
sleep clocks, team cures, damage attribution and tendencies remain separate.
"""
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Mapping, NamedTuple

import jax
import jax.numpy as jnp
from . import encoder_numeric as en
import numpy as np

from pokezero.belief import (_CALLER_MOVES, _NEVER_PRESSURED_POOL_MOVES, REGISTERED_SIMULATOR_REVISIONS,
                             SimulatorRevisionError, _called_move_source)
from pokezero.category_vocab import normalize_category_value
from pokezero.dex import normalize_id
from pokezero import showdown as reference

from . import public_belief, public_mon_state, replay_rules_device


SCHEMA = "pokezero.public_moves.v1"
NONE, SLEEP_TALK, RANDOM_CALLER, LOCKED_MOVE, OTHER_FROM = range(5)
# Focus Punch's start-of-turn `-singleturn|X|move: Focus Punch` preparation: a reveal of the user's own set with no
# PP charge and no selection (its |move| line, which a faint or lost focus can pre-empt, pays and selects).
PREPARATION = 5
LAST_UNKNOWN, LAST_SWITCH, LAST_MOVE = range(3)
CAPACITY = 32

# The public PP ledger replays one world, so it is bound to that world's EFFECTIVE simulator revision: the
# Showdown checkout a protocol stream comes from, or the engine's own mechanics revision for an engine battle.
# The registered revisions (REGISTERED_SIMULATOR_REVISIONS) are the replay-rule registry's described revisions, and
# the charge each applies is the registry's pressure_extra_pp, read only in record_move from the compiled record.


class UnregisteredSimulatorRevision(SimulatorRevisionError):
    """A missing or unregistered simulator revision; the public PP ledger has no default rule."""

    def __init__(self, revision):
        # A forged or malformed record may not render itself: show its type then.
        try:
            shown = tuple.__repr__(revision) if isinstance(revision, tuple) else repr(revision)
        except Exception:
            shown = f'<{type(revision).__name__}>'
        super().__init__(f'public PP ledger refuses simulator revision {shown}: '
                         f'exactly one of {REGISTERED_SIMULATOR_REVISIONS} is required')


def ledger_rules(simulator_revision):
    """The only constructor of a ledger's rules: the replay-rule registry's compiled record (a static
    replay_rules_device.CompiledRules, no leaves) for an exact str naming one registered simulator revision.

    It rides in MoveTables through jit closures and tree maps without adding an operand or a constant, and its
    identity is part of every compile-cache key, so two revisions never share a program.
    """
    from pokezero.replay_rules import described_rules
    return replay_rules_device.compiled(described_rules(_registered_revision(simulator_revision)))


def require_ledger_rules(rules):
    """rules itself if it is exactly one of the registry's interned compiled records, else refuse
    (UnregisteredSimulatorRevision)."""
    try:
        return replay_rules_device.require_compiled(rules)
    except replay_rules_device.ReplayRuleError:
        raise UnregisteredSimulatorRevision(rules) from None


def _registered_revision(value):
    if type(value) is not str or value not in REGISTERED_SIMULATOR_REVISIONS:
        raise UnregisteredSimulatorRevision(value)
    return value


def checkout_simulator_revision(root) -> str:
    """The effective simulator revision of a Showdown checkout: HEAD of the resolved root, registered or refused."""
    import subprocess
    from pathlib import Path
    head = subprocess.run(['git', '-C', str(Path(root).resolve(strict=True)), 'rev-parse', 'HEAD'],
                          check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    return _registered_revision(head)


class SimulatorRevisionMismatch(ValueError):
    """A registered simulator revision bound to a world that replays a different one."""

    def __init__(self, revision, expected, world):
        super().__init__(f'public PP ledger bound to simulator revision {revision!r} cannot replay {world}, '
                         f'whose simulator revision is {expected!r}')


def require_simulator_revision(rules, expected, *, world) -> None:
    """Refuse ledger rules (exactly a registry compiled record) whose revision is not the world's own."""
    revision = require_ledger_rules(rules).revision
    if revision != _registered_revision(expected):
        raise SimulatorRevisionMismatch(revision, expected, world)


def is_ledger_rules(value) -> bool:
    """For immutable-holder checks: True only for exactly one of the registry's compiled records."""
    try:
        require_ledger_rules(value)
    except UnregisteredSimulatorRevision:
        return False
    return True


# The pinned engine holder checks (engine_lifecycle_event_device._immutable, engine_public_events) admit MoveTables'
# static field by these two names; they now name the registry's compiled record and its exact check.
PressureLedgerRule = replay_rules_device.CompiledRules
is_pressure_rule = is_ledger_rules


class MoveTables(NamedTuple):
    predicate: jax.Array            # [M], set-source predicate namespace
    max_pp: jax.Array               # [M], catalog rule floor(base PP*8/5)
    foe_targeted: jax.Array         # source's Pressure rule, not wire target
    struggle: jax.Array
    last_category: jax.Array        # exact checkpoint vocabulary rows
    switch_category: jax.Array      # ordinary / Baton Pass sentinel
    source_binding: jax.Array       # [8] source/predicate contract
    binding: jax.Array              # [8] complete move/vocabulary contract
    # The replayed world's rules (ledger_rules): the registry's compiled record, a static node, not a leaf, and
    # deliberately outside `binding`, so each revision's compiled program is byte-identical to its own unconditional encoder.
    rules: object


@dataclass(frozen=True)
class MoveCatalog:
    names: tuple[str, ...]
    ids: Mapping[str, int]
    device: MoveTables

    def move_id(self, name: str) -> int:
        key = normalize_id(name)
        if not key or key not in self.ids:
            raise ValueError("move is outside the frozen public move namespace")
        return self.ids[key]


def lexical_move_tags(raw_line: str) -> tuple[int, bool]:
    """Translate source lexical tags, keeping two deliberately distinct facts.

    Python's belief caller parser scans for '[from]' anywhere, while its current
    last-move parser tests startswith on trailing pipe fields. Do not collapse
    those tests: leading whitespace can distinguish them on an off-script line.
    This maps wire strings only; the device decides reveal/charge eligibility.
    """
    if not isinstance(raw_line, str):
        raise ValueError("public move input must be a protocol string")
    parts = raw_line.split("|")
    if len(parts) < 4 or parts[:2] != ["", "move"]:
        raise ValueError("expected a move protocol line")
    caller = _called_move_source(raw_line)
    code = (NONE if caller is None else SLEEP_TALK if caller == "sleeptalk" else
            RANDOM_CALLER if caller in _CALLER_MOVES else
            LOCKED_MOVE if caller == "lockedmove" else OTHER_FROM)
    return code, any(part.startswith("[from]") for part in parts[4:])


def _static_category(vocabulary, label):
    """Pure vocabulary lookup; compiling unused OOV rows is not observed drift.

    Reuse the vocabulary's resolved alias index and exact source hash formula.
    Runtime encode() remains the authority in the independent parity tests.
    """
    key = normalize_category_value(label)
    if not key:
        return 0
    row = vocabulary._index.get(key)
    if row is not None:
        return row
    value = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")
    return 1 + len(vocabulary.tokens) + value % vocabulary.oov_buckets


def compile_moves(source, dex, vocabulary, *, simulator_revision) -> MoveCatalog:
    """Freeze one move-ID namespace, derived source predicates and policy rows.

    simulator_revision is the effective simulator revision of the world this ledger replays; it has no default
    and must be one of REGISTERED_SIMULATOR_REVISIONS.
    """
    rules = ledger_rules(simulator_revision)
    names = ("",) + tuple(sorted(({normalize_id(name) for name in dex.moves} |
        {normalize_id(m) for rows in source.variants for variant in rows for m in variant.moves} |
        {"struggle", "sleeptalk", "snore", "metronome", "mirrormove", "assist", "naturepower", "copycat"}) - {""}))
    ids = {name: index for index, name in enumerate(names) if index}
    predicate, max_pp, foe, struggle, categories = [], [], [], [], []
    for name in names:
        info = dex.move_info(name)
        predicate.append(source.predicate_id("move", name) if name else 0)
        max_pp.append(info.max_pp if info is not None else 0)
        foe.append(bool(name) and name not in _NEVER_PRESSURED_POOL_MOVES)
        struggle.append(name == "struggle")
        categories.append(_static_category(vocabulary, f"move:{name}") if name else 0)
    switch = [_static_category(vocabulary, label) for label in (
        reference.LAST_USED_MOVE_SWITCH_SENTINEL, reference.LAST_USED_MOVE_BATON_PASS_SENTINEL)]
    contract = dict(schema=SCHEMA, names=names, predicate=predicate, max_pp=max_pp,
        foe_targeted=foe, struggle=struggle, last_category=categories, switch_category=switch,
        source_binding=np.asarray(source.device.binding).tolist(),
        caller_moves=sorted(_CALLER_MOVES), never_pressured=sorted(_NEVER_PRESSURED_POOL_MOVES),
        vocabulary_tokens=vocabulary.tokens, oov_buckets=vocabulary.oov_buckets,
        vocabulary_aliases=dict(vocabulary.aliases), capacity=CAPACITY,
        **({"vocabulary_extension": vocabulary.extension} if vocabulary.extension else {}))
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).digest()
    binding = np.frombuffer(digest, dtype=">u4").astype(np.uint32)
    return MoveCatalog(names, MappingProxyType(ids), MoveTables(
        jnp.asarray(predicate, jnp.int32), jnp.asarray(max_pp, jnp.int32),
        jnp.asarray(foe, jnp.bool_), jnp.asarray(struggle, jnp.bool_),
        jnp.asarray(categories, jnp.int32), jnp.asarray(switch, jnp.int32),
        source.device.binding, jnp.asarray(binding), rules))


class MoveState(NamedTuple):
    binding: jax.Array              # [B,8], immutable across continuations
    move_ids: jax.Array             # [B,2,6,32], first-reveal order, 0 empty
    uses: jax.Array                 # same shape, persistent real-set PP charges
    last_kind: jax.Array            # [B,2], current active's last-used state
    last_id: jax.Array              # [B,2], move namespace, not vocabulary rows


class MoveUpdate(NamedTuple):
    state: MoveState
    beliefs: public_belief.BeliefState
    admitted: jax.Array
    revealed: jax.Array
    charge: jax.Array
    doubled_despite_wire: jax.Array


def initialize(batch: int, tables: MoveTables) -> MoveState:
    if type(batch) is not int or batch <= 0:
        raise ValueError("positive public move batch required")
    return MoveState(jnp.broadcast_to(tables.binding, (batch, 8)),
        jnp.zeros((batch, 2, 6, CAPACITY), jnp.int32),
        jnp.zeros((batch, 2, 6, CAPACITY), jnp.int32),
        jnp.zeros((batch, 2), jnp.int32), jnp.zeros((batch, 2), jnp.int32))


def _bool(value):
    result = jnp.asarray(value)
    if result.dtype != jnp.bool_:
        raise ValueError("public move flags must be boolean without coercion")
    return result


def arrive(state: MoveState, tables: MoveTables, *, side, valid=True):
    """Reset only the active last-move sentinel; real-set PP survives switching."""
    side = public_mon_state._int32(side)
    rows = jnp.arange(state.last_kind.shape[0])
    seat = jnp.clip(side, 0, 1)
    admitted = (side >= 0) & (side < 2) & jnp.all(state.binding == tables.binding, axis=-1) & _bool(valid)
    return state._replace(last_kind=public_mon_state._write(state.last_kind, (rows, seat), LAST_SWITCH, admitted),
        last_id=public_mon_state._write(state.last_id, (rows, seat), 0, admitted)), admitted


def record_move(state: MoveState, beliefs: public_belief.BeliefState, mons: public_mon_state.MonState,
                tables: MoveTables, source_tables: public_belief.DeviceTables, *,
                side, slot, encounter, move_id, caller=NONE, has_from=False,
                transformed=False, opposing_pressure=False, wire_target_side=-1, valid=True) -> MoveUpdate:
    """Apply source reveal/charge rules with public context supplied by its consumers.

    The ledger follows the replay rules bound in tables.rules (compile_moves' revision argument): the registry's
    pressure_extra_pp, read here at trace time; anything but a registry compiled record refuses. Each value traces
    exactly its own body below, so the compiled program for one revision never carries the other's charge.
    """
    body = (_record_move_sleep_talk_caller_charged if require_ledger_rules(tables.rules).pressure_extra_pp == 'charged_to_pp_bearing_caller'
            else _record_move_sleep_talk_caller_uncharged)
    return body(state, beliefs, mons, tables, source_tables, side=side, slot=slot, encounter=encounter,
                move_id=move_id, caller=caller, has_from=has_from, transformed=transformed,
                opposing_pressure=opposing_pressure, wire_target_side=wire_target_side, valid=valid)


# pressure_extra_pp == 'charged_to_called_move': Sleep Talk itself is never charged for its callee. This body is the
# unconditional record_move that preceded the caller-charge rule, unchanged, so its program is unchanged.
def _record_move_sleep_talk_caller_uncharged(state: MoveState, beliefs: public_belief.BeliefState, mons: public_mon_state.MonState,
                tables: MoveTables, source_tables: public_belief.DeviceTables, *,
                side, slot, encounter, move_id, caller=NONE, has_from=False,
                transformed=False, opposing_pressure=False, wire_target_side=-1, valid=True) -> MoveUpdate:
    """Apply source reveal/charge rules with public context supplied by its consumers.

    A full sparse ledger or int32 counter overflow is an explicit refusal, never
    a truncated reveal or a wrapped PP count. The event-fold caller must reject
    the whole chunk on refusal. No transformed/called move can become a real-set
    reveal except Sleep Talk's own-set callee, exactly as in Python.
    """
    p = public_mon_state
    rows, seat, target, address_ok = p._address(mons, side, slot)
    encounter, move_id, caller, wire_target_side = (p._int32(x) for x in
        (encounter, move_id, caller, wire_target_side))
    has_from, transformed, opposing_pressure, valid = (_bool(x) for x in
        (has_from, transformed, opposing_pressure, valid))
    known_move = (move_id > 0) & (move_id < tables.predicate.shape[0])
    safe_move = jnp.clip(move_id, 0, tables.predicate.shape[0] - 1)
    context_ok = (encounter > 0) & (mons.encounter[rows, seat, target] == encounter) & (
        mons.active[rows, seat] == target) & ~mons.fainted[rows, seat, target]
    source_ok = jnp.all(tables.source_binding == source_tables.binding) & jnp.all(
        state.binding == tables.binding, axis=-1) & (
        beliefs.species[rows, 1 - seat, target] == mons.source_species[rows, seat, target])
    reveal = ~transformed & ~tables.struggle[safe_move] & (caller != RANDOM_CALLER) & (caller != LOCKED_MOVE)
    charged = reveal & (caller != SLEEP_TALK) & (caller != PREPARATION)
    charge = jnp.where(charged, 1 + (opposing_pressure & tables.foe_targeted[safe_move]).astype(jnp.int32), 0)
    address = rows, seat, target
    ids = state.move_ids[address]
    seen = jnp.any(ids == move_id[..., None], axis=-1)
    empty = jnp.any(ids == 0, axis=-1)
    index = jnp.argmax(jnp.where(seen[..., None], ids == move_id[..., None], ids == 0), axis=-1)
    old_uses = state.uses[address][rows, index]
    room = ~reveal | seen | empty
    fits_counter = ~charged | (old_uses <= jnp.iinfo(jnp.int32).max - charge)
    admitted = address_ok & context_ok & source_ok & known_move & (caller >= NONE) & (caller <= PREPARATION) & (
        wire_target_side >= -1) & (wire_target_side <= 1) & room & fits_counter & valid
    reveal &= admitted
    charge = jnp.where(admitted, charge, 0)
    full_address = rows, seat, target, index
    next_state = state._replace(
        move_ids=p._write(state.move_ids, full_address, move_id, reveal),
        uses=p._write(state.uses, full_address, old_uses + charge, reveal),
        last_kind=p._write(state.last_kind, (rows, seat), LAST_MOVE, admitted & ~has_from),
        last_id=p._write(state.last_id, (rows, seat), move_id, admitted & ~has_from))
    # A move by side s narrows the other observer's belief about that encounter.
    slots = (jnp.arange(2)[None, :, None] == (1 - seat)[:, None, None]) & (
        jnp.arange(6)[None, None, :] == target[:, None, None])
    next_beliefs, _ = public_belief.add_evidence(beliefs, source_tables,
        jnp.broadcast_to(tables.predicate[safe_move], (rows.shape[0],))[:, None, None],
        valid=slots & reveal[:, None, None])
    return MoveUpdate(next_state, next_beliefs, admitted, reveal, charge,
        admitted & (charge == 2) & (wire_target_side != 1 - seat))

# pressure_extra_pp == 'charged_to_pp_bearing_caller': a pressured foe-targeted Sleep Talk callee also charges Sleep Talk +1 PP.
def _record_move_sleep_talk_caller_charged(state: MoveState, beliefs: public_belief.BeliefState, mons: public_mon_state.MonState,
                tables: MoveTables, source_tables: public_belief.DeviceTables, *,
                side, slot, encounter, move_id, caller=NONE, has_from=False,
                transformed=False, opposing_pressure=False, wire_target_side=-1, valid=True) -> MoveUpdate:
    """Apply source reveal/charge rules with public context supplied by its consumers.

    A full sparse ledger or int32 counter overflow is an explicit refusal, never
    a truncated reveal or a wrapped PP count. The event-fold caller must reject
    the whole chunk on refusal. No transformed/called move can become a real-set
    reveal except Sleep Talk's own-set callee, exactly as in Python.
    """
    p = public_mon_state
    rows, seat, target, address_ok = p._address(mons, side, slot)
    encounter, move_id, caller, wire_target_side = (p._int32(x) for x in
        (encounter, move_id, caller, wire_target_side))
    has_from, transformed, opposing_pressure, valid = (_bool(x) for x in
        (has_from, transformed, opposing_pressure, valid))
    known_move = (move_id > 0) & (move_id < tables.predicate.shape[0])
    safe_move = jnp.clip(move_id, 0, tables.predicate.shape[0] - 1)
    context_ok = (encounter > 0) & (mons.encounter[rows, seat, target] == encounter) & (
        mons.active[rows, seat] == target) & ~mons.fainted[rows, seat, target]
    source_ok = jnp.all(tables.source_binding == source_tables.binding) & jnp.all(
        state.binding == tables.binding, axis=-1) & (
        beliefs.species[rows, 1 - seat, target] == mons.source_species[rows, seat, target])
    reveal = ~transformed & ~tables.struggle[safe_move] & (caller != RANDOM_CALLER) & (caller != LOCKED_MOVE)
    charged = reveal & (caller != SLEEP_TALK) & (caller != PREPARATION)
    pressured_direct = opposing_pressure & tables.foe_targeted[safe_move]
    direct_charge = jnp.where(charged, 1 + pressured_direct.astype(jnp.int32), 0)
    address = rows, seat, target
    ids = state.move_ids[address]
    seen = jnp.any(ids == move_id[..., None], axis=-1)
    empty = jnp.any(ids == 0, axis=-1)
    index = jnp.argmax(jnp.where(seen[..., None], ids == move_id[..., None], ids == 0), axis=-1)
    old_uses = state.uses[address][rows, index]
    # Gen 3 Pressure + Sleep Talk under the registry's charged_to_pp_bearing_caller (data/mods/gen3/scripts.ts callerMoveForPressure):
    # a foe-targeted move called by Sleep Talk deducts +1 extra PP from Sleep Talk (the preceding untagged move).
    caller_id = state.last_id[rows, seat]
    caller_seen = (state.last_kind[rows, seat] == LAST_MOVE) & (caller_id > 0) & jnp.any(
        ids == caller_id[..., None], axis=-1)
    caller_index = jnp.argmax(ids == caller_id[..., None], axis=-1)
    caller_extra = reveal & (caller == SLEEP_TALK) & pressured_direct & caller_seen
    old_caller_uses = state.uses[address][rows, caller_index]
    charge = direct_charge + caller_extra.astype(jnp.int32)
    room = ~reveal | seen | empty
    i32max = jnp.iinfo(jnp.int32).max
    fits_counter = (~charged | (old_uses <= i32max - direct_charge)) & (
        ~caller_extra | (old_caller_uses <= i32max - 1))
    admitted = address_ok & context_ok & source_ok & known_move & (caller >= NONE) & (caller <= PREPARATION) & (
        wire_target_side >= -1) & (wire_target_side <= 1) & room & fits_counter & valid
    reveal &= admitted
    direct_charge = jnp.where(admitted, direct_charge, 0)
    caller_extra &= admitted
    charge = jnp.where(admitted, charge, 0)
    full_address = rows, seat, target, index
    next_uses = p._write(state.uses, full_address, old_uses + direct_charge, reveal)
    next_uses = p._write(next_uses, (rows, seat, target, caller_index), old_caller_uses + 1, caller_extra)
    next_state = state._replace(
        move_ids=p._write(state.move_ids, full_address, move_id, reveal),
        uses=next_uses,
        last_kind=p._write(state.last_kind, (rows, seat), LAST_MOVE, admitted & ~has_from),
        last_id=p._write(state.last_id, (rows, seat), move_id, admitted & ~has_from))
    # A move by side s narrows the other observer's belief about that encounter.
    slots = (jnp.arange(2)[None, :, None] == (1 - seat)[:, None, None]) & (
        jnp.arange(6)[None, None, :] == target[:, None, None])
    next_beliefs, _ = public_belief.add_evidence(beliefs, source_tables,
        jnp.broadcast_to(tables.predicate[safe_move], (rows.shape[0],))[:, None, None],
        valid=slots & reveal[:, None, None])
    pressured = (direct_charge == 2) | caller_extra
    return MoveUpdate(next_state, next_beliefs, admitted, reveal, charge,
        admitted & pressured & (wire_target_side != 1 - seat))


def bucket_pp(state: MoveState, tables: MoveTables, bucket_move_ids):
    """Return fraction, revealed-validity and per-battle contract admission.

    Padding ID0 is allowed. Malformed IDs or a changed catalog refuse the whole
    battle's projection rather than silently reinterpret the persisted ledger.
    """
    ids = public_mon_state._int32(bucket_move_ids)
    if ids.ndim != 4 or ids.shape[:3] != state.move_ids.shape[:3]:
        raise ValueError("move PP buckets require B×2×6×K move IDs")
    admitted = jnp.all(state.binding == tables.binding, axis=-1) & jnp.all(
        (ids >= 0) & (ids < tables.max_pp.shape[0]), axis=tuple(range(1, ids.ndim)))
    in_range = (ids > 0) & (ids < tables.max_pp.shape[0])
    matches = (state.move_ids[..., None, :] == ids[..., :, None]) & (state.move_ids[..., None, :] > 0)
    seen = jnp.any(matches, axis=-1) & in_range
    uses = jnp.sum(jnp.where(matches, state.uses[..., None, :], 0), axis=-1)
    maximum = tables.max_pp[jnp.clip(ids, 0, tables.max_pp.shape[0] - 1)]
    fraction = jnp.where(seen & (maximum > 0), en.ratio(jnp.maximum(0, maximum - uses), maximum, limit=64), 0)
    mask = admitted.reshape((admitted.shape[0],) + (1,) * (ids.ndim - 1))
    return jnp.where(mask, fraction, 0).astype(jnp.float32), seen & mask, admitted


def last_move_categories(state: MoveState, tables: MoveTables, arrived_by_baton):
    """Project move versus ordinary/Baton switch sentinel through actual vocab."""
    baton = jnp.broadcast_to(_bool(arrived_by_baton), state.last_kind.shape)
    good_id = (state.last_id > 0) & (state.last_id < tables.last_category.shape[0])
    valid = (state.last_kind >= LAST_UNKNOWN) & (state.last_kind <= LAST_MOVE) & jnp.where(
        state.last_kind == LAST_MOVE, good_id, state.last_id == 0)
    value = jnp.where(state.last_kind == LAST_SWITCH, tables.switch_category[baton.astype(jnp.int32)],
        jnp.where(state.last_kind == LAST_MOVE,
                  tables.last_category[jnp.clip(state.last_id, 0, tables.last_category.shape[0] - 1)], 0))
    bound = jnp.all(state.binding == tables.binding, axis=-1) & jnp.all(valid, axis=-1)
    return jnp.where(bound[:, None], value, 0), bound
