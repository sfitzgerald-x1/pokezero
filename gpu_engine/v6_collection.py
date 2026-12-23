"""The v6 collection boundary: selected decisions in, v6 blocks and sampled actions out.

``V6Collector`` binds one admitted declaration and one ``gpu_engine.v6_model.Actor``. ``decide`` takes the FULL arrays of
one rollout step (a ``Step``) and a bool ``trainable`` mask, and selects rows ONCE, inside, with one index array that
every per-decision input goes through: producers, observers, addresses, observation, belief species and volatile flags.
So a producer row cannot be paired with another decision's address by a second selection (the W5 requirement of
docs/v6_assembly.md). That row i of the FULL arrays describes one decision is the caller's statement.

**Upstream.** A ``Step`` carries what the public observation encoder said about its rows (``Upstream``): schemas, category
and label vocabulary identities, view, set-source binding, and each row's admission and error. ``observed_step`` reads
all of it from one ``v5_observation.Observation`` and its adapter. ``decide`` refuses a step stated under other
identities or for another view than PUBLIC, and refuses, before it samples anything, a selected row that is not admitted
or has an error. A caller that means to leave such a row out clears it in ``trainable``; the collector never does. An
error of the driver that feeds the encoder (a refused fold, for example) is not in an ``Observation``: the driver has to
put it in ``Upstream.error``.

**Values.** Every check of a value is made on the host, on the selected rows only, and before an int64 is narrowed to the
device's int32: a row that is not selected can hold anything. After the forward, non-finite logits or values are refused
before the sample.

It writes the side timers and the belief slots, and holds the writer call of the volatile overflow, whose block the
admission gate does not admit today. A declared block it has no writer call for is refused when the collector is built,
never written as zeros.

The v5 scan collector (``v5_device_rollout``) is not changed and does not call this: ``decide`` is one step's boundary, not
a rollout loop.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from pokezero import v5_contract, v6_bags, v6_slot
from pokezero import v6_admission as gate
from pokezero.randbat import canonical_gen3_randbat_species_id
from pokezero.v5_model import MODEL_INPUTS, require_v5_bindings
from pokezero.v6_model import observation_blocks
from pokezero.v6_rows import frozen_array
from . import public_active, public_belief, v6_model
from .v6_observation import V6Assembler

WRITES = ('slot.v1', 'state.side_timers.v1', 'bag.overflow.v1')
WRITER_REFUSAL = 'the v6 collector has no writer call for a declared block'
COUNTER_REFUSAL = 'a side-condition counter is an int32 [games, 2] engine leaf'
UPSTREAM_REFUSAL = 'a selected decision has an unresolved upstream observation error'
VIEW_REFUSAL = 'the v6 collector reads the public view only'
SOURCE_REFUSAL = 'slot facts are read only from the set source the model\'s label vocabulary names'
INTEGER_REFUSAL = 'ids are exact int32 or int64 arrays'
RANGE_REFUSAL = 'an id outside its range is refused, never wrapped, clipped or read as missing'
FLOAT_REFUSAL = 'weights and numeric features are finite float32'
ACTOR_REFUSAL = 'the actor returned a non-finite logit or value'
ROLES = 16   # rows of v5's token-type embedding


def _ids(value, what, high):
    """int32 copy of a host integer array, after checking its exact dtype and that every value is in ``[0, high)``."""
    value = np.asarray(value)
    if value.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise TypeError(f'{INTEGER_REFUSAL}: {what} is {value.dtype}')
    if value.size and (int(value.min()) < 0 or int(value.max()) >= high):
        bad = int(value.min()) if int(value.min()) < 0 else int(value.max())
        raise ValueError(f'{RANGE_REFUSAL}: {what} holds {bad}, not 0..{high - 1}')
    return value.astype(np.int32)


def _floats(value, what):
    value = np.asarray(value)
    if value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f'{FLOAT_REFUSAL}: {what}')
    return value


def _flags(value, what):
    value = np.asarray(value)
    if value.dtype != np.bool_:
        raise ValueError(f'a bool array is required: {what} is {value.dtype}')
    return value


def _digest(binding):
    """The hex form of an eight-word uint32 device binding."""
    return np.asarray(binding).astype('>u4').tobytes().hex()


def side_condition_producers(state):
    """The two side-condition producer arrays of an engine state, int32 ``[games, 2, 2]`` per absolute side. Each engine
    leaf must already be int32: it is checked here, at the engine's own field, before any conversion."""
    def pair(*names):
        leaves = []
        for name in names:
            leaf = getattr(state, name)
            if np.dtype(leaf.dtype) != np.dtype(np.int32) or leaf.ndim != 2 or leaf.shape[1] != 2:
                raise TypeError(f'{COUNTER_REFUSAL}: {name} is {leaf.dtype} {tuple(leaf.shape)}')
            leaves.append(np.asarray(leaf))
        return np.stack(leaves, axis=-1)
    return {'screens': pair('reflect_counter', 'light_screen_counter'),
            'team_guards': pair('safeguard_counter', 'mist_counter')}


class Upstream(NamedTuple):
    """What the public observation encoder states about the rows of a step."""
    schema: str                        # v5's training-contract schema
    observation_schema: str
    category_vocabulary_sha256: str
    label_vocabulary_sha256: str
    view: str                          # 'PUBLIC'
    source_sha256: str                 # the compiled set source's binding (public_belief.DeviceTables.binding), in hex
    admitted: object                   # bool [rows]
    error: object                      # int32 [rows], 0 for none


class Step(NamedTuple):
    """One rollout step, one row per possible decision, every field aligned."""
    producers: dict          # {source name: int32 [rows, 2, n]} (side_condition_producers, repeated per observer)
    observers: object        # int32 [rows], the deciding side
    addresses: object        # int64 [rows, 3], (stream, frame, owner)
    inputs: dict             # v5's five actor inputs [rows, 1, 29, ...]
    legal: object            # bool [rows, 9]
    species: object          # int32 [rows, 6], the public belief species of each opposing slot
    posterior: object        # float32 [rows, 6, 64]
    prior: object            # float32 [rows, 6, 64]
    volatiles: object        # bool [rows, 12, names], public volatile flags in token order; read by bag.overflow.v1 only
    upstream: Upstream


def observed_step(observation, adapter, *, producers, observers, addresses, species, volatiles=None):
    """The ``Step`` of a real ``v5_observation.Observation`` and the live adapter it was made with. The actor inputs, legal
    mask, lane weights, identities, admission and errors are all read from those two. That ``species`` (the public belief
    species of the same rows) and the engine's arrays describe the same decisions is the caller's statement."""
    from . import v5_observation
    catalog = v5_observation.check_adapter(adapter)
    stated = v5_observation.actor_inputs(observation, adapter)
    upstream = Upstream(*(stated[name] for name in Upstream._fields[:5]), _digest(catalog.source.device.binding),
                        observation.admitted, observation.error)
    return Step(producers, observers, addresses, {name: stated[name] for name in MODEL_INPUTS},
                observation.legal_action_mask, species, observation.posterior_weights, observation.prior_weights,
                volatiles, upstream)


class Decisions(NamedTuple):
    selection: object        # int64 [n], the step rows taken, in order
    addresses: object        # int64 [n, 3]
    blocks: dict             # {block key: array} for the carrier: float32, or int64 name rows
    actions: object          # int32 [n]
    probabilities: object    # float32 [n], of the sampled action
    values: object           # float32 [n]


def _checked_source(source, labels):
    """The compiled set source, refused unless its species, their order and every variant row in order are the ones the
    label vocabulary is bound to (the digest ``v5_contract.source_variant_census`` and ``v5_observation`` compute)."""
    if type(source) is not public_belief.SourceTables:
        raise ValueError(f'{SOURCE_REFUSAL}: a compiled public_belief.SourceTables is required')
    names = tuple(canonical_gen3_randbat_species_id(name) for name in source.species_names[1:])
    counts = tuple(len(lanes) for lanes in source.variants)
    rows = tuple((name, tuple(variant.to_summary() for variant in lanes))
                 for name, lanes in zip(names, source.variants[1:]))
    digest = v5_contract._sha(dict(source_hash=source.source_hash, format_id='gen3randombattle', generation=3,
                                   source_ordered_variants=rows))
    if (source.species_names[0] != '' or counts[0] != 0 or len(counts) != len(names) + 1
            or labels.species_variants != tuple(zip(names, counts[1:])) or labels.source_binding_sha256 != digest):
        raise ValueError(f'{SOURCE_REFUSAL}: named {labels.source_binding_sha256}, given {digest}')
    return source


class V6Collector:
    """``source`` is the run's compiled public set source, given exactly when ``slot.v1`` is declared. Every lookup table is
    derived here, from the source, the public tracker's own name tuple and the vocabulary the actor's configuration
    holds, and is read-only; none is taken from the caller."""

    def __init__(self, actor, *, source=None):
        if type(actor) is not v6_model.Actor:
            raise ValueError('a v6 actor from load_actor is required')
        declaration = gate.require(actor.config.admission, *gate.PURPOSES)
        self._keys = tuple(b.v6_key for b in observation_blocks(declaration))
        unwritten = [key for key in self._keys if key not in WRITES]
        if unwritten:
            raise ValueError(f'{WRITER_REFUSAL}: {unwritten}')
        if ('slot.v1' in self._keys) != (source is not None):
            raise ValueError('a set source is given exactly when slot.v1 is declared')
        vocabulary = actor.config.vocabulary
        self._actor, self._lane_rows, self._volatile_rows = actor, None, None
        if source is not None:
            _checked_source(source, actor.config.base.label_vocabulary)
            self._source_sha256 = _digest(source.device.binding)
            self._lane_rows = frozen_array(v6_slot.lane_rows(source.variants, vocabulary.index))
            self._lane_counts = frozen_array(np.array([len(lanes) for lanes in source.variants], np.int64))
        if 'bag.overflow.v1' in self._keys:
            self._volatile_rows = vocabulary.volatile_rows(public_active.NAMES)
        self._assembler = V6Assembler(declaration)
        self._forward = jax.jit(lambda v5, v6, table, inputs, blocks: v6_model.forward(
            actor._replace(v5=v5, v6=v6, property_table=table), inputs, blocks))

    def _check_stated(self, upstream):
        """The identities a step is stated under, which hold for all of its rows."""
        if type(upstream) is not Upstream:
            raise ValueError('a Step carries the Upstream statement of its observations')
        if type(upstream.view) is not str or upstream.view != 'PUBLIC':
            raise ValueError(f'{VIEW_REFUSAL}, not {upstream.view!r}')
        require_v5_bindings(upstream._asdict(), self._actor.config.base)
        if self._lane_rows is not None and upstream.source_sha256 != self._source_sha256:
            raise ValueError(f'{SOURCE_REFUSAL}: collector {self._source_sha256}, step {upstream.source_sha256}')

    def _check_rows(self, upstream, rows):
        admitted, error = _flags(upstream.admitted, 'upstream admission'), np.asarray(upstream.error)
        if error.dtype != np.int32 or error.ndim != 1 or admitted.ndim != 1:
            raise ValueError('upstream admission is bool [rows] and its error int32 [rows]')
        refused = ~admitted[rows] | (error[rows] != 0)
        if refused.any():
            raise ValueError(f'{UPSTREAM_REFUSAL}: step rows {rows[refused].tolist()}, '
                             f'errors {error[rows][refused].tolist()}')

    def _inputs(self, step, rows):
        """The five actor inputs of the selected rows, checked on the host; int32 ids."""
        cats, numeric, roles, attention, history = (np.asarray(step.inputs[name])[rows] for name in MODEL_INPUTS)
        return dict(zip(MODEL_INPUTS, (
            _ids(cats, 'categorical_ids', self._actor.config.base.category_vocab_size),
            _floats(numeric, 'numeric_features'), _ids(roles, 'token_type_ids', ROLES),
            _flags(attention, 'attention_mask'), _flags(history, 'history_mask'))))

    def _slots(self, step, rows, categories):
        """``slot.v1`` of the selected rows. A species index outside the source, or weight on a lane its species does not
        have, is refused: neither may read as an unknown species."""
        species = _ids(np.asarray(step.species)[rows], 'belief species', len(self._lane_counts))
        weights = [_floats(np.asarray(value)[rows], name) for name, value in (('posterior', step.posterior),
                                                                              ('prior', step.prior))]
        shape = (len(rows), 6, v6_slot.LANES)
        if species.shape != shape[:2] or any(value.shape != shape for value in weights):
            raise ValueError('belief species are [rows, 6] and lane weights [rows, 6, 64]')
        absent = np.arange(v6_slot.LANES) >= self._lane_counts[species][..., None]
        if any((value < 0).any() or value[absent].any() for value in weights):
            raise ValueError(f'{SOURCE_REFUSAL}: a lane weight is negative or on a variant its species does not have')
        buckets = categories[:, 0, 7:13][:, :, list(v6_slot.BELIEF_COLUMNS)]
        return v6_slot.slot_weights(self._lane_rows, species, buckets, *weights)

    def _blocks(self, step, rows, categories):
        take = lambda value: np.asarray(value)[rows]
        written = {}
        observers, addresses = take(step.observers), take(step.addresses)
        assembled = self._assembler.assemble({name: take(value) for name, value in step.producers.items()}, observers,
                                             addresses, batch=len(rows))
        if np.asarray(assembled.bad).any():
            raise ValueError('a selected decision has a state count outside its declared range')
        if 'state.side_timers.v1' in self._keys:
            if set(step.producers) != {'screens', 'team_guards'}:
                raise ValueError('the side timers read both side-condition producers')
            written['state.side_timers.v1'] = np.asarray(assembled.blocks['state.side_timers.v1'])
        if 'slot.v1' in self._keys:
            written['slot.v1'] = self._slots(step, rows, categories)
        if 'bag.overflow.v1' in self._keys:
            written['bag.overflow.v1'] = v6_bags.overflow_rows(take(step.volatiles), self._volatile_rows,
                                                               vocabulary_rows=self._actor.config.vocabulary.size)
        return {key: written[key] for key in self._keys}, assembled.addresses

    def decide(self, step, trainable, key):
        """The ``Decisions`` of the rows where the bool array ``trainable`` is true, in row order; None when there is
        none. ``key`` is the JAX random key of this step's action sample."""
        gate.require(self._actor.config.admission, *gate.PURPOSES)
        if type(step) is not Step:
            raise ValueError('a Step is required')
        self._check_stated(step.upstream)
        trainable = np.asarray(trainable)
        count = len(np.asarray(step.observers))
        aligned = [step.addresses, step.legal, *step.producers.values(), *(step.inputs[name] for name in MODEL_INPUTS),
                   step.upstream.admitted, step.upstream.error]
        aligned += [step.species, step.posterior, step.prior] if 'slot.v1' in self._keys else []
        aligned += [step.volatiles] if 'bag.overflow.v1' in self._keys else []
        if (trainable.dtype != np.bool_ or trainable.shape != (count,)
                or any(len(value) != count for value in aligned)):
            raise ValueError('every field of a Step, and the trainable mask, has one row per possible decision')
        rows = np.flatnonzero(trainable)   # THE one selection
        if not len(rows):
            return None
        self._check_rows(step.upstream, rows)
        checked = self._inputs(step, rows)
        blocks, addresses = self._blocks(step, rows, checked['categorical_ids'])
        size = self._actor.config.base.category_vocab_size
        inputs = {name: j.asarray(value) for name, value in checked.items()}
        device = {name: j.asarray(_ids(value, name, size) if value.dtype.kind == 'i' else _floats(value, name))
                  for name, value in blocks.items()}
        output = self._forward(self._actor.v5, self._actor.v6, self._actor.property_table, inputs, device)
        legal = np.asarray(step.legal)[rows]
        if legal.dtype != np.bool_ or legal.shape != (len(rows), 9) or not legal.any(axis=1).all():
            raise ValueError('every selected decision has a bool legal mask with a legal action')
        if not np.asarray(output.valid).all():
            raise ValueError(f'v6 inputs refused for step rows {rows[~np.asarray(output.valid)].tolist()}')
        finite = np.isfinite(np.asarray(output.policy_logits)).all(axis=1) & np.isfinite(np.asarray(output.value))
        if not finite.all():
            raise ValueError(f'{ACTOR_REFUSAL}: step rows {rows[~finite].tolist()}')
        logits = j.where(j.asarray(legal), output.policy_logits, -j.inf)
        actions = jax.random.categorical(key, logits, axis=-1)
        chosen = j.take_along_axis(jax.nn.softmax(logits, axis=-1), actions[:, None], axis=-1)[:, 0]
        return Decisions(rows, addresses, blocks, np.asarray(actions, np.int32), np.asarray(chosen, np.float32),
                         np.asarray(output.value, np.float32))
