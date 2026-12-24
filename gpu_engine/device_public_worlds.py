"""Public source -> two declared Arm-D fixture plans, without a live-world donor.

This is the source-sampling boundary, not a current BattleState constructor or
teacher. It never reads a private opponent cell, generates a team, folds wire,
or runs a model/transition. A later consumer must map these original sampler
fixtures and the retained current PUBLIC facts into a hypothetical state. It
must not fill missing clocks/conditions from the real opponent. Until then the
current-world unknown mass is one and D remains unavailable.
"""
from dataclasses import dataclass, replace
import copy
import hashlib
import json
import random
from types import MappingProxyType

import jax.numpy as j
import numpy as np

from pokezero import v5_contract as contract
from pokezero.dex import normalize_id
from pokezero.determinization import (
    _fixture_from_variant_payload, _sample_gender, _sample_hidden_backline,
    _normalize_species_id,
)
from pokezero.randbat import Gen3RandbatSource
from pokezero.v5_gumbel import Recipe
from . import engine_device_trackers as public
from . import engine_device_public_port as public_port


SCHEMA = 'pokezero.device-public-source-world-plans.v1'
# Only these indexed owner cells leave the actual root. In particular no full
# state host copy, opposing request/constructor, shared queued actions or random
# draw capsules are retained. Global field facts come from the public readout.
OWN_MON_FIELDS = (
    'species', 'level', 'hidden_power_type', 'hidden_power_power', 'happiness',
    'gender', 'types', 'base_types', 'stats', 'hp', 'max_hp', 'status',
    'status_counter', 'sleep_skipped', 'rest_origin', 'moves', 'pp', 'disabled',
    'choice_move', 'last_move', 'encore_move', 'encore_counter', 'charge_move',
    'charge_counter', 'item', 'ability', 'base_ability', 'boosts', 'volatile',
    'confusion_counter', 'protect_counter', 'substitute_hp', 'trap_source',
    'truant_loaf', 'fury_cutter_mult', 'fury_cutter_turns',
)
OWN_SIDE_FIELDS = (
    'active', 'last_action_kind', 'last_action_index', 'entry_pending',
    'active_turns', 'trapped', 'forced_switch', 'baton_pass', 'wish_counter',
    'wish_amount',
    # Transform's per-side leaves (gpu_engine/state.py): our active's flag, donor species and the revert's saves. The
    # copy's hidden donor facts are rebuilt per world (device_public_world_state), never carried from the actual root.
    'transformed', 'transform_species', 'transform_stats', 'transform_moves', 'transform_pp',
    'transform_hidden_power',
    # Our own side's current party order (gpu_engine/party_order.py). The opposing side's private order is never read:
    # Root.foe_order is its public replay.
    'party_order',
)


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if hasattr(value, 'shape'):
        result = np.array(value, copy=True)
        result.flags.writeable = False
        return result
    return value


@dataclass(frozen=True)
class LawSource:
    """The shared set-posterior law the device worlds draw revealed variants from (set_posterior_law 2 or 3): per
    canonical species key, the source-order validity (P1 > 0) and LOGP rows of the frozen K1 prior."""
    version: int
    prior_sha256: str
    rows: object   # species key -> (valid tuple[bool], logp tuple[int | None])


@dataclass(frozen=True)
class Source:
    source_hash: str
    source_rows_sha256: str
    binding_sha256: str
    vocabulary: object
    original: Gen3RandbatSource
    # The declared law (LawSource), None when off: revealed variants are then drawn uniformly as before.
    law: object = None
    # The verified pin of another search table's world source (search_world_source.WorldPin), None for the default.
    pin: object = None


def law_of_tables(observation_tables):
    """The set_posterior_law (2, 3 or None) compiled into a device runtime's observation tables (belief tables' law)."""
    belief = getattr(observation_tables, 'belief', None)
    law = None if belief is None else getattr(belief, 'law', None)
    return None if law is None else int(np.asarray(law))


def compile_source(source, metadata, *, expected_source_hash,
                   expected_source_rows_sha256, set_posterior_law=None, law_prior=None, world_pin=None):
    """Freeze the genuine original source once, independently of any game pool.

    The existing source census binds the ordered variant axis; a copied source
    preserves the original species order used by the hidden-backline sampler.
    No pool argument exists and no sampled constructor rows can become a prior.

    set_posterior_law (2 or 3; None off): revealed variants are drawn from the law's weights over its support, with
    the frozen K1 prior (set_posterior_tables.k1_prior; `law_prior` replaces it only for a literal test source). The
    law joins the binding when declared, so an off binding is unchanged. world_pin (a search_world_source.WorldPin claim,
    from search_world_source.bind) joins it the same way and is sealed onto the source (search_world_source.seal); a known
    non-default pin's source without it is refused.
    """
    from .search_world_source import check_compile
    check_compile(source, expected_source_hash, world_pin)
    census = contract.source_variant_census(source)
    if (source.metadata.source_hash != expected_source_hash or
            census['source_rows_sha256'] != expected_source_rows_sha256 or
            census['species_over_capacity']):
        raise ValueError('original public source identity/ordered capacity differs')
    vocabulary = metadata['vocabulary']
    for name in ('species', 'moves', 'abilities', 'items', 'types'):
        values = vocabulary[name]
        if (not isinstance(values, (list, tuple)) or not values or
                any(type(item) is not str for item in values) or
                len(set(values)) != len(values)):
            raise ValueError('exact engine namespace required: ' + name)
    # No caller-owned mutable maps survive startup. Original frozen variant
    # objects and metadata are retained; nested source facts are copied/frozen.
    copied = Gen3RandbatSource.from_payload(copy.deepcopy(source.to_payload()))
    copied = replace(copied, universes=MappingProxyType(dict(copied.universes)),
        move_metadata=_freeze(dict(copied.move_metadata)),
        species_metadata=_freeze(dict(copied.species_metadata)))
    namespaces = {name: list(vocabulary[name]) for name in
        ('species', 'moves', 'abilities', 'items', 'types')}
    law = None
    if set_posterior_law is not None:
        from pokezero import posterior_law_flag, set_posterior_law as LAW, set_posterior_tables as T
        version = posterior_law_flag.check(set_posterior_law, context='device public worlds')
        from .declared_device_source import declared, refuse_prior_override
        name = declared(expected_source_hash)
        if name is not None and law_prior is not None:   # a declared source draws under its lineage's K1 prior only
            refuse_prior_override(name, context='device public worlds')
        prior = T.k1_prior(copied) if law_prior is None else {k: tuple(v) for k, v in law_prior.items()}
        rows = {}
        for key, universe in copied.universes.items():
            row = prior.get(key)
            if row is None or len(row) != len(universe.variants):
                raise ValueError('law prior row missing or misaligned for ' + key)
            rows[key] = (tuple(p > 0 for p in row), LAW.logp_row(row))
        law = LawSource(version, LAW.prior_sha256(prior), MappingProxyType(rows))
    document = (SCHEMA, expected_source_hash, expected_source_rows_sha256, namespaces)
    if law is not None:
        document += (('set_posterior_law', law.version, law.prior_sha256),)
    # A non-default search-table pin joins the binding, so its worlds, ranges and AOT keys never coincide with the default's;
    # the default binding is unchanged.
    if world_pin is not None:
        if law is not None or census['source_rows_sha256'] != world_pin.source_rows_sha256:
            raise ValueError('a world pin binds its own verified source rows, without a compiled device law')
        document += (('search_tables', sorted(world_pin.identity().items())),)
    binding = hashlib.sha256(json.dumps(document, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    if world_pin is not None:   # sealed against trusted values; it records this binding and holds this frozen original
        from .search_world_source import seal
        world_pin = seal(world_pin, original=copied, census=census, binding_sha256=binding)
    return Source(expected_source_hash, expected_source_rows_sha256, binding,
        _freeze(namespaces), copied, law, world_pin)


@dataclass(frozen=True)
class Root:
    address: contract.DecisionAddress
    own: object                    # Only own indexed private cells, never foe.
    view: object                   # Host snapshot of safe public readout.
    public: object                 # Owner-safe REDACTED carry; rebase foe cursor.
    source_binding_sha256: str
    reply_private_history_available: bool = False
    owning_wire: tuple[str, str] | None = None  # Battle ID and literal prefix digest from a joint-enabled B2 capture.
    # The opposing side's current party order in public encounter numbering (0 the lead, then first-appearance order),
    # replayed from its public installations. None: this root has no complete installation history, and its worlds are
    # refused (PARTY_ORDER_UNAVAILABLE). The identity _redact_peer_private seeds is a shape filler, never this evidence.
    foe_order: tuple[int, ...] | None = None


def _foe_order(tracked, public_order, foe):
    """Root.foe_order from a carry whose hooks replay every installation (engine_device_trackers.public_order_install)."""
    if not tracked:
        return None
    return tuple(int(v) for v in np.asarray(public_order)[0, foe])


def _redact_law(fold, owner):
    """The law-3 fold (engine_device_law.Fold) a root detached for `owner` may carry.

    Fold[:, owner] is the peer's belief about the owner's mons. Its damage evidence is the peer's private knowledge:
    D7 (owner's hit on the peer's active) is judged from the peer's exact HP and defending stats, and D8 (the peer's
    hit from a shown 100%) from the peer attacker's exact stats. It restarts at the fold's empty state: evid and
    previous all ones, loglik 0, conflict False (sticky, it mixes public and private causes). Only the law's public
    hard facts stay: hard (H3b, H5), original (H3b) and stay_move (H5). fresh_sub[:, foe] marks the peer's active's own
    fresh Substitute, which only feeds the peer's D7 interval fit into Fold[:, owner]; it is cleared with that evidence
    (a later strike on it is then refused as hit-substitute, never fitted). Fold[:, foe], the owner's own belief, is
    kept whole. The measurement-only truth table and counters (None outside a measurement harness) are dropped."""
    if fold is None:
        return None
    from .engine_device_law import ALL
    foe = 1-owner
    return fold._replace(
        evid=fold.evid.at[:, owner].set(j.uint32(ALL)),
        loglik=fold.loglik.at[:, owner].set(0),
        conflict=fold.conflict.at[:, owner].set(False),
        previous=fold.previous.at[:, owner].set(j.uint32(ALL)),
        fresh_sub=fold.fresh_sub.at[:, foe].set(False),
        truth=None, stats=None)


def _redact_peer_private(cloned, owner):
    """Preserve learner readout, without preserving another owner's knowledge.

    These are NOT generic zeros meaning known history. The unavailable halves
    cannot feed a reply policy until the explicit history-availability contract
    is met. The real foe's private coordinate assignment is never a world map.
    """
    foe = 1-owner
    history = cloned.damage_history
    if history is not None:
        # Shown losses are public. Exact victim losses belong only to that
        # victim's owner: learner dealt measures the peer's private HP, while
        # peer dealt measures the learner's own HP. The unavailable halves are
        # declared unknown-zero, not reconstructed past sampled-world history.
        history = history._replace(hp=history.hp.at[:, foe].set(0),
            maximum=history.maximum.at[:, foe].set(0),
            taken=history.taken.at[:, foe, 1].set(0),
            dealt=history.dealt.at[:, owner, 1].set(0))
    # public_order is public and never redacted. A carry built without it (a
    # live B2 root) is seeded as identity; nothing reads it during live search.
    order = cloned.public_order
    if order is None:
        order = j.broadcast_to(j.arange(6, dtype=j.int32), (cloned.error.shape[0], 2, 6))
    return cloned._replace(
        public_order=order,
        law=_redact_law(getattr(cloned, 'law', None), owner),
        damage_history=history,
        public_port=public_port.redact_for_owner(cloned.public_port,owner),
        physical_to_public=cloned.physical_to_public.at[:, foe].set(-1),
        active_physical=cloned.active_physical.at[:, foe].set(-1),
        own_order=cloned.own_order.at[:, foe].set(-1),
        damage_exact_taken=None if cloned.damage_exact_taken is None else
            cloned.damage_exact_taken.at[:, foe].set(0),
        damage_exact_dealt=None if cloned.damage_exact_dealt is None else
            cloned.damage_exact_dealt.at[:, owner].set(0))


def detach_root(context, source, *, row, owner, enable_device_worlds=False):
    """Detach an actual RootContext through the allowed owner/public boundary.

    The returned object contains no RootContext or live BattleState reference.
    Indexing happens BEFORE host conversion. Both later worlds share this
    root-public clone; neither may initialize trackers from sampled private data.
    """
    from .search_world_source import refuse_device
    refuse_device(source)
    from .v5_device_rollout import RootContext
    if (enable_device_worlds is not True or type(context) is not RootContext
            or type(source) is not Source):
        raise ValueError('explicit actual device root context required')
    if (type(row) is not int or type(owner) is not int or owner not in (0, 1)
            or not 0 <= row < len(context.streams)):
        raise ValueError('actual root row and owner0/1 required')
    cloned = public.clone_for_worlds(context.public, j.asarray([row], j.int32))
    view = public.readout(cloned, j.asarray([owner], j.int32))
    own = {name: getattr(context.state, name)[row, owner]
        for name in OWN_MON_FIELDS + OWN_SIDE_FIELDS}
    address = contract.DecisionAddress(int(context.streams[row]),
        int(context.frames[row]), owner)
    snapshot = _freeze({**dict(view._asdict()),
        'hp_percent': cloned.hp_percent[:, 1-owner]})
    # Original opponent-own materialization admits the full-health birth only
    # when no prior private HP/status history is needed. An actual frame0 is
    # that boundary. Later unknown exact-damage history is not fabricated from
    # displayed fractions or read from the live foe's supplemental arrays.
    history_available = (address.frame == 0 and
        not np.any(np.asarray(view.error)) and
        np.all(np.asarray(view.hp_fraction)[np.asarray(view.present)] == 1) and
        not np.any(np.asarray(view.status)[np.asarray(view.present)]))
    tracked = getattr(cloned, 'public_order', None)
    return Root(address, _freeze(own), snapshot, _redact_peer_private(cloned, owner),
        source.binding_sha256, bool(history_available), foe_order=_foe_order(tracked is not None, tracked, 1-owner))


_DETACH = []


def _detach_device():
    """detach_root's data movement for a batch of (row, owner) pairs as ONE jitted program: per-row
    clone, own-field gathers and the original one-row redaction mapped over rows. Gathers, selects
    and scatters of constants only: no arithmetic, so compilation cannot change a value."""
    if not _DETACH:
        import jax
        def run(carry, state, streams, frames, r, o):
            cloned = public.clone_for_worlds(carry, r)
            own = {name: value[r, o] for name, value in state.items()}
            hp_percent = cloned.hp_percent[j.arange(len(r)), 1-o]
            # The original redaction, row by row: each row is redacted as the one-row carry it would be.
            single = lambda row, owner: _redact_peer_private(jax.tree.map(lambda x: x[None], row), owner)
            redacted = jax.tree.map(lambda x: x[:, 0], jax.vmap(single)(cloned, o))
            return cloned, redacted, own, hp_percent, streams[r], frames[r]
        _DETACH.append(jax.jit(run))
    return _DETACH[0]


def _skeleton(value):
    """A pytree's container structure with dict insertion order kept (jax's tree utilities, and so
    device_get, rebuild dicts with sorted keys)."""
    if isinstance(value, dict):return {key: _skeleton(item) for key, item in value.items()}
    if isinstance(value, tuple) and hasattr(value, '_fields'):return type(value)(*map(_skeleton, value))
    if isinstance(value, (tuple, list)):return type(value)(map(_skeleton, value))
    return None


def _ordered(value, like):
    """value with every dict rebuilt in the key order of `like` (a _skeleton)."""
    if isinstance(like, dict):return {key: _ordered(value[key], item) for key, item in like.items()}
    if isinstance(like, tuple) and hasattr(like, '_fields'):return type(value)(*(_ordered(v, l) for v, l in zip(value, like)))
    if isinstance(like, (tuple, list)):return type(value)(_ordered(v, l) for v, l in zip(value, like))
    return value


def _row(value, i):
    """Row i (kept as a batch of one) of every array in a host pytree, dict key order preserved."""
    if isinstance(value, dict):return {key: _row(item, i) for key, item in value.items()}
    if isinstance(value, tuple) and hasattr(value, '_fields'):return type(value)(*(_row(item, i) for item in value))
    if isinstance(value, (tuple, list)):return type(value)(_row(item, i) for item in value)
    if value is None:return None
    assert isinstance(value, np.ndarray), type(value)   # an unknown container must not pass as a leaf
    return np.ascontiguousarray(value[i:i+1])


def detach_roots(context, source, *, rows, owners, enable_device_worlds=False):
    """detach_root for many roots of one context in ONE batched pass (the D3 frame path).

    The same primitive sequence as detach_root runs once over all requested rows (every step is
    row-independent: per-row clone, per-lane readout, per-row redaction), followed by ONE device->host
    copy (the batch is padded to a power-of-two bucket so executables are reused across frames;
    padding rows are discarded). The data movement (clone, own gathers, redaction) is one jitted
    program; the readout, the only float arithmetic, stays eager exactly as in detach_root, so no
    fusion can reorder it (eager and jitted `percent / 100.0` are probed equal on CPU and GPU, both
    folding the literal to a reciprocal multiply, but the readout is kept out of fusion regardless).
    Each returned Root equals detach_root(context, source, row=rows[i],
    owner=owners[i])'s byte for byte (dict key order included), except that its redacted public
    carry holds read-only host numpy views of the batch rather than device arrays: these roots are
    for the host preparation path (FramePricer(host_prep=True), states.materialize_host), not the
    serial teacher. This replaces thousands of one-row dispatches and transfers per frame.
    """
    from .search_world_source import refuse_device
    refuse_device(source)
    import jax
    from .v5_device_rollout import RootContext
    if (enable_device_worlds is not True or type(context) is not RootContext
            or type(source) is not Source):
        raise ValueError('explicit actual device root context required')
    rows, owners = tuple(rows), tuple(owners)
    if len(rows) != len(owners) or any(type(r) is not int or type(o) is not int or o not in (0, 1)
            or not 0 <= r < len(context.streams) for r, o in zip(rows, owners)):
        raise ValueError('actual root row and owner0/1 required')
    if not rows:
        return ()
    # Pad to a power-of-two bucket (repeating the first root; padding rows are dropped below) so frames
    # of varying root counts reuse one compiled program and one set of eager executables per bucket.
    count = len(rows);bucket = max(64, 1 << (count-1).bit_length())
    r = j.asarray(rows + (rows[0],) * (bucket-count), j.int32)
    o = j.asarray(owners + (owners[0],) * (bucket-count), j.int32)
    state = {name: getattr(context.state, name) for name in OWN_MON_FIELDS + OWN_SIDE_FIELDS}
    cloned, redacted, own, hp_percent, streams, frames = _detach_device()(context.public, state, context.streams, context.frames, r, o)
    view = public.readout(cloned, o)
    order = _skeleton((redacted, view))
    host = jax.device_get((redacted, view, own, hp_percent, streams, frames))
    for leaf in jax.tree.leaves(host):
        if isinstance(leaf, np.ndarray):leaf.flags.writeable = False   # per-root views share these buffers
    redacted, view, own, hp_percent, streams, frames = host
    redacted, view = _ordered((redacted, view), order)
    tracked = getattr(context.public, 'public_order', None) is not None
    result = []   # rows past `count` are bucket padding and are never read
    for i, (row, owner) in enumerate(zip(rows, owners)):
        view_i = _row(view, i)
        address = contract.DecisionAddress(int(streams[i]), int(frames[i]), owner)
        snapshot = _freeze({**dict(view_i._asdict()), 'hp_percent': _row(hp_percent, i)})
        history_available = (address.frame == 0 and
            not np.any(np.asarray(view_i.error)) and
            np.all(np.asarray(view_i.hp_fraction)[np.asarray(view_i.present)] == 1) and
            not np.any(np.asarray(view_i.status)[np.asarray(view_i.present)]))
        redacted_i = _row(redacted, i)
        result.append(Root(address, _freeze({name: own[name][i] for name in OWN_MON_FIELDS + OWN_SIDE_FIELDS}), snapshot,
            redacted_i, source.binding_sha256, bool(history_available),
            foe_order=_foe_order(tracked, redacted_i.public_order, 1-owner)))
    return tuple(result)


@dataclass(frozen=True)
class Start:
    world: int
    seed: int
    opponent_fixtures: tuple | None
    # Each revealed slot keeps the original full source variant index.
    revealed_source_indices: tuple
    refusals: tuple[str, ...]


@dataclass(frozen=True)
class Plans:
    root: Root
    selected: bool
    starts: tuple
    source_hash: str
    source_rows_sha256: str
    source_fixture_unknown_mass: float
    # Source fixture availability is deliberately not current-world readiness.
    current_world_unknown_mass: float = 1.0
    device_branch_ready: bool = False
    teacher_ready: bool = False
    next_consumer: str = ('Map source fixtures plus retained public current '
        'HP/status/PP/conditions and own exact cells to hypothetical BattleState; '
        'use original latent treatment or explicit refusal for unavailable '
        'clocks, then SAME device_public_leaf and completed-Q consumer.')
    joint_diagnostic: object = None


def _array(view, name, shape, dtype):
    value = view.get(name)
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
        raise ValueError('public field unavailable/malformed: ' + name)
    return value


def _name(source, kind, value, *, absent=False):
    names = source.vocabulary[kind]
    if not 0 <= int(value) < len(names) or (not absent and int(value) == 0):
        raise ValueError('public namespace unavailable: ' + kind)
    return None if int(value) == 0 else names[int(value)]


def _revealed(root, source, *, law=False, experimental_public_level_worlds=False):
    """Join hard source bits to current public facts, never private set labels.

    law: the declared set-posterior law decides each revealed slot's support (_law_rows, the encoder's ladder), whose
    pool rung covers an empty hard support. A zero public mask or no source-consistent variant is then that fallback,
    not a refusal; the remaining malformed-view checks still refuse."""
    from .public_opponent_levels import check_mode
    check_mode(experimental_public_level_worlds)
    view = root.view
    if np.any(_array(view, 'error', (1,), np.dtype('int32'))):
        raise ValueError('public tracker input error')
    species = _array(view, 'species', (1, 6), np.dtype('int32'))[0]
    present = _array(view, 'present', (1, 6), np.dtype('bool'))[0]
    masks = _array(view, 'belief_mask', (1, 6, 2), np.dtype('uint32'))[0]
    moves = _array(view, 'revealed_moves', (1, 6, 4), np.dtype('int32'))[0]
    ability = _array(view, 'ability', (1, 6), np.dtype('int32'))[0]
    item = _array(view, 'item', (1, 6), np.dtype('int32'))[0]
    gender = _array(view, 'gender', (1, 6), np.dtype('int32'))[0]
    level = _array(view, 'level', (1, 6), np.dtype('int32'))[0]
    features = view.get('mon_features')
    # Fidelity M1: the original sampler excludes a mutated current item (determinization: item_mutated ->
    # revealed_item None), B2's per-mon ledger flag `item_mutated`. The seat's per-stint `item_swapped`
    # (an arrival resets it) implies a mutation, so a root carry without the ledger (e.g. a live root that
    # does not import it) still excludes its Trick receipt as before.
    swapped = None
    for key in ('item_mutated', 'item_swapped'):
        flag = None if features is None else features.get(key)
        if flag is None:continue
        if flag.shape != (1, 6) or flag.dtype not in (np.dtype('int32'), np.dtype('bool')):
            raise ValueError('public item mutation facts malformed')
        swapped = (flag != 0) if swapped is None else swapped | (flag != 0)
    result, seen = [], set()
    for slot in range(6):
        if not present[slot]:
            if species[slot] != 0 or np.any(masks[slot]):
                raise ValueError('unrevealed slot exposes source identity')
            continue
        name = _name(source, 'species', species[slot])
        universe = source.original.universe_for(name)
        if universe is None or not universe.variants:
            raise ValueError('revealed species has no original public source')
        key = universe.species
        if key in seen:
            raise ValueError('duplicate public species cannot fill distinct randbat slots')
        seen.add(key)
        count = len(universe.variants)
        raw = int(masks[slot, 0]) | int(masks[slot, 1]) << 32
        if count > 64 or raw >> count:
            raise ValueError('public variant bits outside original source axis')
        if not raw and not law:
            raise ValueError('zero current public variant mass; no retry/fallback prior')
        shown_moves = tuple(_name(source, 'moves', value) for value in moves[slot] if value)
        # The tracker stores one opaque HP representative in the engine
        # namespace. Its alias spelling is NOT a publicly revealed HP type.
        # Original belief also excludes the forced pseudo-move Struggle.
        revealed_moves = tuple('hiddenpower' if normalize_id(name).startswith('hiddenpower')
            else name for name in shown_moves if normalize_id(name) != 'struggle')
        if experimental_public_level_worlds and not 1 <= int(level[slot]) <= 100:
            raise ValueError('public opponent level outside 1..100')
        known_ability = _name(source, 'abilities', ability[slot], absent=True)
        known_item = _name(source, 'items', item[slot], absent=True)
        if known_item is not None and swapped is None:
            raise ValueError('current item is known but original-item mutation state unavailable')
        if swapped is not None and swapped[0, slot]:
            known_item = None  # Original sampler excludes mutated current items.
        eligible = tuple((index, variant) for index, variant in enumerate(universe.variants)
            if raw & (1 << index) and variant.matches(revealed_moves=revealed_moves,
                revealed_ability=known_ability, revealed_item=known_item)
            and (experimental_public_level_worlds or variant.level == int(level[slot])))
        if not eligible and not law:
            raise ValueError('current public facts have no source-consistent variant mass')
        if gender[slot] not in (-1, 0, 1, 2):
            raise ValueError('public gender namespace malformed')
        shown_gender = {-1: None, 0: 'N', 1: 'M', 2: 'F'}[int(gender[slot])]
        result.append((slot, universe, eligible, shown_gender, name))
    return tuple(result)


def _law_rows(root, source, revealed):
    """slot -> (support tuple[bool], weights tuple[float]) under the declared law, from the root view: the support
    ladder of engine_device_belief.project (hard [and law 3's law_hard] restricted to valid, then law 3's evidence bits;
    a contradiction falls back to hard and valid; never-generated is the hard support and pool the empty one, both
    uniform) and set_posterior_law.weights with the K1 LOGP and law 3's loglik."""
    from pokezero import set_posterior_law as LAW
    from pokezero.randbat import canonical_gen3_randbat_species_id
    law, view = source.law, root.view
    masks = _array(view, 'belief_mask', (1, 6, 2), np.dtype('uint32'))[0]
    fold = None
    if law.version == 3:
        if view.get('law_evid') is None:
            raise ValueError('a law-3 root view needs the device fold (law_hard, law_evid, law_loglik)')
        fold = (_array(view, 'law_hard', (1, 6, 2), np.dtype('uint32'))[0],
                _array(view, 'law_evid', (1, 6, 2), np.dtype('uint32'))[0],
                _array(view, 'law_loglik', (1, 6, 64), np.dtype('int32'))[0])
    words = lambda w:int(w[0]) | int(w[1]) << 32
    rows = {}
    for slot, universe, _, _, name in revealed:
        n = len(universe.variants)
        valid, logp = law.rows[canonical_gen3_randbat_species_id(universe.species)]
        bits = lambda raw:tuple(bool(raw >> v & 1) for v in range(n))
        hard = bits(words(masks[slot]))
        if fold is not None:
            hard = tuple(h and x for h, x in zip(hard, bits(words(fold[0][slot]))))
        hv = tuple(h and v for h, v in zip(hard, valid))
        loglik = (0,) * n
        if fold is not None:
            supported = tuple(a and e for a, e in zip(hv, bits(words(fold[1][slot]))))
            hv = supported if any(supported) else hv
            loglik = tuple(int(x) for x in fold[2][slot][:n])
        if any(hv):
            support = hv
            weights = LAW.weights(support, tuple(l if s else 0 for l, s in zip(loglik, support)), logp)
        else:
            support = hard if any(hard) else (True,) * n
            weights = LAW.uniform(support)
        rows[slot] = (support, weights)
    return rows


def _law_draw(candidates, support, weights, rng):
    """One weighted draw over the (index, variant) candidates in the law's support (source order, one rng.random()
    call); None when the two are disjoint. plan_starts passes every source variant of the species, so the draw's support
    is the law's, the one the encoder shows the actor (engine_device_belief.project), on every rung of the ladder."""
    pool = [(index, variant, weights[index]) for index, variant in candidates if support[index] and weights[index] > 0]
    if not pool:
        return None
    total = sum(w for _, _, w in pool)
    point = rng.random() * total
    for index, variant, w in pool:
        point -= w
        if point < 0:
            return index, variant
    return pool[-1][0], pool[-1][1]


def plan_starts(root, source, recipe, *, joint_plan=None, public_root=None,
                joint_session=None, lines=None, dex=None):
    """Original recipe address selection and two shared source fixture draws.

    The canonical sampler's revealed draw order is gender then uniform variant;
    hidden slots use its original without-replacement species/variant sampler.
    Source masks never become a synthetic generator-frequency prior. Refused
    slots are retained at weight1/2, never replaced or survivor-renormalized.

    This path does not apply set_posterior's damage-likelihood weights: Root
    retains an owner-safe snapshot and public carry, but no protocol prefix or
    historical own request for reconstructing strikes. The surviving revealed
    variants are therefore uniform even when the protocol constructor's
    set_posterior path would weight them differently. This affects callers in
    v5_device_teacher, v2_search_head_to_head and the D3 gates; their source
    draws are not evidence of parity with damage-weighted protocol worlds.
    Sharing those weights requires owner-safe strike history on the root (or
    a validated equivalent likelihood), with uniform draws preserving this
    RNG call. Missing history must not be recovered from private opponent data.
    """
    from .search_world_source import refuse_device
    refuse_device(source)   # this sampler reads B2 masks by position: never another pin's worlds
    if type(root) is not Root or type(source) is not Source or type(recipe) is not Recipe:
        raise ValueError('typed detached root, bound public source and original recipe required')
    if root.source_binding_sha256 != source.binding_sha256:
        raise ValueError('root public source/engine namespace binding differs')
    if not recipe.selected(root.address):
        return Plans(root, False, (), source.source_hash, source.source_rows_sha256, 0.0)
    if joint_plan is not None or joint_session is not None:
        if public_root is None or lines is None:
            raise ValueError('owning root evidence required for joint plan')
        if joint_session is not None:
            if dex is None:
                raise ValueError('dex required to prepare joint plan')
            joint_plan=joint_session.prepare(public_root.context,lines,dex=dex,
                seed=recipe.world_seed(root.address,0),count=2,binding=source.binding_sha256,address=root.address)
        from pokezero.joint_serving import validate_plan
        validate_plan(joint_plan, public_root, root, lines, source_hash=source.source_hash)
    diagnostic = dict(joint_plan.diagnostic) if joint_plan is not None else None
    try:
        revealed = _revealed(root, source, law=source.law is not None and joint_plan is None)
        pre_error = None
    except ValueError as error:
        revealed, pre_error = (), str(error)
    law_rows = None
    if source.law is not None and pre_error is None and joint_plan is None:
        try:
            law_rows = _law_rows(root, source, revealed)
        except ValueError as error:
            pre_error = str(error)
    starts = []
    for world in (0, 1):
        seed = recipe.world_seed(root.address, world)
        fixtures, indices, failure = [], [], pre_error
        rng = random.Random(seed)
        if failure is None and joint_plan is not None and joint_plan.teams is not None:
            from pokezero.joint_serving import opponent_team
            try:
                fixtures=list(opponent_team(joint_plan,world,context=public_root.context,source=source.original,rng=rng))
                from pokezero.randbat import canonical_gen3_randbat_species_id
                selected={m.species:m.variant_index for m in joint_plan.teams[world]}
                indices=[(slot,selected[canonical_gen3_randbat_species_id(name)])for slot,_,_,_,name in revealed]
            except ValueError as error:failure=str(error)
        elif failure is None:
            for slot, universe, candidates, shown_gender, shown_species in revealed:
                gender = shown_gender or _sample_gender(shown_species,
                    set_source=source.original, rng=rng)
                if joint_plan is not None:
                    from pokezero import set_posterior
                    post=joint_plan.posts[set_posterior.species_key(shown_species)]
                    index=set_posterior.draw(set_posterior.restrict(post,[i for i,_ in candidates]),rng)
                    variant=next(v for i,v in candidates if i==index)
                elif law_rows is not None:
                    # The shared set-posterior law: the law's weights over its support (PREREG P6, device route),
                    # drawn from the species' source variants (the encoder's support, never the legacy candidates).
                    drawn = _law_draw(tuple(enumerate(universe.variants)), *law_rows[slot], rng)
                    if drawn is None:
                        failure = 'law support has no source-consistent revealed variant'
                        break
                    index, variant = drawn
                else:index, variant = candidates[rng.randrange(len(candidates))]
                fixture = _fixture_from_variant_payload(variant.to_summary(),
                    fallback_species=shown_species, set_source=source.original, gender=gender)
                if fixture is None:
                    failure = 'original revealed fixture spread unavailable'
                    break
                fixtures.append(fixture)
                indices.append((slot, index))
            if failure is None:
                hidden = _sample_hidden_backline(source.original,
                    used_species={_normalize_species_id(row.species) for row in fixtures},
                    count=6-len(fixtures), rng=rng)
                if hidden is None:
                    failure = 'original hidden species/variant source unavailable'
                else:
                    fixtures.extend(hidden)
        starts.append(Start(world, seed, None if failure else tuple(fixtures),
            tuple(indices), () if failure is None else (failure,)))
    return Plans(root, True, tuple(starts), source.source_hash, source.source_rows_sha256,
        sum(start.opponent_fixtures is None for start in starts) / 2,joint_diagnostic=diagnostic)
