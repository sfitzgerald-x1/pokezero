"""Device collection for a run declaring a set-source mixture.

Each format owns its admitted backend and supplies tables and truth as runtime inputs.
Compatible formats share numerical executables. A round runs format by format on the same device:

1. ``SetSourceMixture.assign(stream id)`` fixes every game's format. It reads the declaration alone, so a resumed or
   re-sharded run draws the same format for the same game.
2. Each active format builds the rank's roster and plays only the games assigned to it. Packed pools supply
   the assigned lanes in stream order and fill unused lanes from the same segment before selection
   (``v2_collector.select_games``). All its array shapes are the round's, so a format's kernels compile once, whatever
   its share of a round.
3. ``merge_stores`` joins the finalized rows. GAE runs inside one game, so it never crosses formats, and a row's game
   index is its position in the round, so it needs no renumbering. The learner sees one ordinary ``RowStore``.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import partial
import json
import time
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import jax
import jax.numpy as j
import numpy as np

from pokezero import set_source_mixture as mixtures, v5_run as runs
from . import encoder_numeric, request_view, transition, v2_collector as v2, v5_device_rollout as rollout
from .v5_device_backend import RuntimeBackend


class FormatBackend(RuntimeBackend):
    """One format's constructor backend. It is bound to the run's mixture plan instead of a single-source plan: the
    pool, source and own label axis are the format's, and the category rows and learner labels are the shared ones.

    With a segment manifest (``pool_segments``), ``device.pool`` is only the anchor the tables were built from. Each batch
    then plays from the segment holding its team rows, and one segment is held at a time."""
    segments = None   # the format's segment manifest
    loaded = None     # the index of the segment ``pool`` holds
    progress = None
    packed = None   # (sampling seed, weights, block games, format index, shared offsets by batch stream start)

    def __init__(self, device: Any, shared: Any):
        super().__init__(device.prepared, device.pool, gender_policy=device.gender_policy)
        self.device, self.shared, self.segments = device, shared, device.segments

    def check_plan(self, plan):
        from pokezero.mixture_runtime import check_plan
        from pokezero.set_source import lineage
        from pokezero.v5_contract import source_variant_census
        from .mechanics_guard import (refuse_regression_fixture_world, require_admitted_prepared,
                                      require_engine_mechanics_revision, require_prepared_pool)
        context = f'mixture format {self.device.format_id!r}'
        refuse_regression_fixture_world(plan, self.prepared, context=context)
        require_admitted_prepared(self.prepared, context=context)
        require_prepared_pool(self.prepared, self.pool if self.segments is None else self.device.pool, context=context)
        if (self.prepared is not self.device.prepared
                or self.prepared.source.metadata.source_hash != lineage(self.device.set_source).source_hash):
            raise ValueError(f'{context}: prepared tables differ from the declared set source')
        mixture = check_plan(plan, context=context)
        require_engine_mechanics_revision(plan.mechanics_revision, context=context)
        version = getattr(plan, 'set_posterior_law', None)
        masks = getattr(self.prepared.catalog, 'masks', None)
        if getattr(masks, 'set_posterior_law', None) != version or getattr(masks, 'set_posterior_narrowing', False):
            raise ValueError(f'{context}: prepared encoder law differs')
        if version is not None:
            from gpu_engine.v2_engine_eval_runner import _refuse_law_prior_override
            _refuse_law_prior_override(self.prepared.source.metadata.source_hash)
            if self.declaration_sha256 is None:
                from dataclasses import replace
                from pokezero.live_protocol_actor import ActorContract
                from pokezero.mixture_runtime import check_prepared_law
                base = ActorContract.for_set_source(self.device.set_source, plan.mechanics_revision)
                check_prepared_law(self.prepared, replace(base, self_moves=True, set_posterior_law=version))
        if self.declaration_sha256 is not None:
            if runs._sha(plan.manifest()) != self.declaration_sha256:
                raise ValueError(f'{context}: one worker plan required')
            return
        if (self.device.format_id, self.device.set_source) not in {(x.format_id, x.set_source) for x in mixture.formats}:
            raise ValueError(f'{context}: not a format of the plan\'s mixture')
        if bool(getattr(masks, 'self_moves', False)) != bool(getattr(plan, 'self_moves', False)):
            raise ValueError(f'{context}: prepared encoder self_moves differs from the plan declaration')
        if (self.prepared.category_sha256, self.prepared.category_size) != (
                plan.model.category_vocabulary_sha256, plan.model.category_vocab_size):
            raise ValueError(f'{context}: the prepared tables are not on the shared category vocabulary')
        own = self.device.source_labels
        if source_variant_census(self.prepared.source)['source_rows_sha256'] != own.source_binding_sha256:
            raise ValueError(f'{context}: the label axis is not the format\'s own source')
        if self.shared.labels != plan.model.label_vocabulary:
            raise ValueError(f'{context}: the plan\'s label axes are not the shared ones')
        self.shared.admit_labels(own)
        labels = rollout.compile_labels(json.loads(self.prepared.metadata_json), self.shared.labels)
        # The format's species index -> the shared one. The last entry keeps "no species" (-1) as it is.
        self.species_rows = j.asarray((*self.shared.species_rows(own.species), -1), j.int32)
        self.labels = labels
        self.model_sha256 = runs._sha(plan.model.metadata())
        # RuntimeBackend._construct matches constructor truth against the source's own axis, read from here.
        self._plan = SimpleNamespace(model=SimpleNamespace(label_vocabulary=own))
        self.declaration_sha256 = runs._sha(plan.manifest())

    def _use_segment(self, start, stop):
        """Hold the segment of the batch's rows. The rows alone decide it, so a resumed run needs no saved position."""
        from . import pool_segments
        context = f'mixture format {self.device.format_id!r}'
        index = pool_segments.segment_at(self.segments, start, stop, context=context)
        if index == self.loaded:
            return
        begin = time.perf_counter()
        self.pool = self.gender_policy = self.loaded = None   # let go of the old segment before reading the next
        self.pool, self.gender_policy = pool_segments.load(self.prepared, self.segments, index, context=context)
        segment = self.segments['segments'][index]
        self.material_address = (segment['pool']['sha256'], segment['row_start'])
        self.loaded = index
        if self.progress is not None:
            self.progress('MIXTURE_POOL_SEGMENT', format=self.device.format_id, segment=index, row_start=segment['row_start'],
                          team_rows=segment['team_rows'], pool_sha256=segment['pool']['sha256'],
                          seconds=time.perf_counter() - begin)

    def _construct(self, batch):
        if self.packed is not None:
            from pokezero.mixture_schedule import lanes
            seed, weights, block_games, index, offsets = self.packed
            stream, count = batch.games.stream_start, len(batch.games)
            active = lanes(seed, weights, stream, count, block_games)[index]
            start = offsets[stream][index]
            if active:
                self._use_segment(start, start + 2 * len(active))
            elif self.loaded is None:
                self._use_segment(0, 2)
            # Preserve full-block constructor RNG and gender roots before rank slicing.
            # Inactive lanes use valid filler from this file and never enter select_games.
            indices = np.empty((count, 2), np.int32)
            base = self.material_address[1]
            indices[:] = (base, base + 1)
            if active:
                indices[list(active)] = np.arange(start, start + 2 * len(active), dtype=np.int32).reshape(-1, 2)
            carry = super()._construct(batch, team_indices=indices)
        else:
            if self.segments is not None:
                start = batch.games.team_start
                self._use_segment(start, start + 2 * len(batch.games))
            carry = super()._construct(batch)
        # -1 indexes the last entry; a known species is always inside the format's own axis.
        return carry._replace(truth=carry.truth._replace(species=self.species_rows[carry.truth.species]))


def round_formats(mixture: mixtures.SetSourceMixture, streams: Any) -> list:
    """The ``FormatAssignment`` of every game of a round, in roster order."""
    return [mixture.assign(int(stream)) for stream in np.asarray(streams)]


def format_rows(mixture: mixtures.SetSourceMixture, shared: Any, assignments: Any) -> np.ndarray | None:
    """The vocabulary row each game's observations carry, or None for a mixture that does not condition."""
    if not mixture.condition:
        return None
    return np.asarray([shared.format_row(item.conditioning_id) for item in assignments], np.int32)


def _host_rows(store: v2.RowStore, name: str) -> np.ndarray:
    # Slice on the host so the actual row count never specializes a JAX slice.
    return np.asarray(jax.device_get(store.arrays[name]))[:store.n]


def merge_stores(parts: Any) -> v2.RowStore:
    """One learner store from the formats' stores: the same namespaces, no repeated (stream, frame, owner), no game in
    two formats. Row order is format order; ``v2_distributed`` puts rows in canonical order before training."""
    parts = tuple(parts)
    if not parts:
        raise ValueError('mixture merge needs at least one collected format')
    first = parts[0]
    if any(type(part) is not v2.RowStore or part.binding != first.binding or set(part.arrays) != set(first.arrays)
           for part in parts):
        raise ValueError('mixture merge needs row stores on one shared vocabulary and contract')
    for name, value in first.arrays.items():
        if any(part.arrays[name].dtype != value.dtype or part.arrays[name].shape[1:] != value.shape[1:] for part in parts):
            raise ValueError(f'mixture merge: {name} differs in type or row shape between formats')
    keys = [part.keys() for part in parts]
    streams = np.concatenate([np.unique(key[:, 0]) for key in keys])
    joined = np.concatenate(keys)
    if len(np.unique(streams)) != len(streams) or len(np.unique(joined, axis=0)) != len(joined):
        raise ValueError('mixture merge: a game or decision was collected by two formats')
    if len(parts) == 1:
        if all(isinstance(value, jax.Array) for value in first.arrays.values()):
            return first
        arrays = {name: j.asarray(_host_rows(first, name)) for name in first.arrays}
        jax.block_until_ready(arrays)
        return v2.RowStore(arrays, first.n, first.binding, first.stats)
    arrays = {name: j.asarray(np.concatenate([_host_rows(part, name) for part in parts], axis=0))
              for name in first.arrays}
    jax.block_until_ready(arrays)
    stats = {}
    for part in parts:
        for name, value in part.stats.items():
            if type(value) is dict:
                held = stats.setdefault(name, {})
                for key, count in value.items():
                    held[key] = held.get(key, 0) + count
            else:
                stats[name] = stats.get(name, 0) + value
    return v2.RowStore(arrays, sum(part.n for part in parts), dict(first.binding), stats)


def merge_records(parts: Any, streams: Any) -> dict:
    """The formats' per-game terminal records in the round's roster order; every game exactly once."""
    parts = tuple(parts)
    records = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    streams = np.asarray(streams)
    place = {int(stream): row for row, stream in enumerate(records['streams'])}
    if len(place) != len(records['streams']) or set(place) != set(map(int, streams)):
        raise ValueError('mixture records: the formats did not play every round game exactly once')
    order = np.asarray([place[int(stream)] for stream in streams])
    return {name: value[order] for name, value in records.items()}


def merge_run_stats(parts: Any) -> dict:
    """The formats' ``RunResult.stats`` as one: counters and times add up (formats run one after another)."""
    parts = tuple(parts)
    out = dict(parts[0])
    for name in ('row_segments', 'kernel_seconds', 'ticks', 'live_lane_steps', 'physical_lane_steps', 'requested_views',
                 'calc_calls', 'calc_overflow', 'request_law_refused_boundaries', 'not_ended', 'rows'):
        out[name] = sum(part[name] for part in parts)
    for name in ('tail_seconds', 'tail_ticks'):
        values = [part[name] for part in parts if part[name] is not None]
        out[name] = sum(values) if values else None
    ends = [part['queue_exhausted'] for part in parts if part['queue_exhausted'] is not None]
    out['queue_exhausted'] = dict(seconds=sum(end['seconds'] for end in ends),
                                  ticks=sum(end['ticks'] for end in ends)) if ends else None
    out['levels'] = [entry for part in parts for entry in part['levels']]
    out['compactions'] = [entry for part in parts for entry in part['compactions']]
    out['calc_shared'] = [entry for part in parts for entry in part['calc_shared']]
    out['occupancy'] = out['live_lane_steps'] / max(1, out['physical_lane_steps'])
    return out


_LEXICAL = {'ability': ('ability_category', 'trapper'), 'item': ('item_category',),
            'move': ('move_category', 'max_pp')}


def _lexical_widths(tables):
    return {kind: max((len(getattr(t.observation.belief, fields[0])) for t in tables
                       if t.observation.belief is not None), default=0)
            for kind, fields in _LEXICAL.items()}


def _pad_lexical(tables, widths):
    """Only extend lexical ID ranges. Zero is the empty bucket. No source
    variants, engine vocabulary rows, priors or valid counts are extended.
    The first-occurrence scatter cannot select an appended ID, so extra
    buckets are false and sort after all present IDs.
    """
    belief = tables.observation.belief
    if belief is None:
        return tables
    changes = {}
    for kind, fields in _LEXICAL.items():
        size = len(getattr(belief, fields[0]))
        if size == widths[kind]:
            continue
        if not 0 < size < widths[kind]:
            raise ValueError(f'invalid {kind} lookup width')
        for prefix in ('variant_', 'engine_'):
            ids = np.asarray(getattr(belief, prefix + kind))
            if ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= size)):
                raise ValueError(f'{kind} ID outside original lookup')
        for field in fields:
            array = getattr(belief, field)
            if array.shape != (size,):
                raise ValueError(f'unaligned lexical table {field}')
            changes[field] = j.pad(array, (0, widths[kind] - size))
    if not changes:
        return tables
    return tables._replace(observation=tables.observation._replace(belief=belief._replace(**changes)))


@jax.jit
def _initialize(state, engine, belief, numeric):
    with encoder_numeric.bind_tables(numeric):
        return transition.initialize_with_public(state, engine, belief_tables=belief)


class ExecutableSignature(NamedTuple):
    static: tuple
    tree: object
    leaves: tuple
    platform: tuple
    placement: tuple

    def stagger_key(self):
        # Ranks on the same host use different local device ordinals.
        return self.static, self.tree, self.leaves, self.platform


def _signature(collector, params):
    roster = collector.roster
    tables = collector._tables
    features = tables.observation.features
    law = getattr(tables.observation.belief, 'law', None)
    static = (roster.games, roster.groups, len(roster.actor_archives), collector.min_lanes,
              tuple((level.layout, level.refill) for level in collector.levels),
              runs._sha(collector.model_config.metadata()), roster.bindings.category_sha256,
              roster.bindings.label_vocabulary.sha256,
              request_view.switch_legality_of(tables.observation),
              bool(getattr(features, 'stats_enabled', False)), None if law is None else int(law),
              collector.bind_calc(params), collector.max_requests, collector.chunk_steps,
              collector.rows_per_game, collector.row_capacity(), collector.donate, collector.emit_frames,
              collector.telemetry, collector.calc_gate, collector.skip_dead_actors, collector.skip_diagnostics)
    arrays, tree = jax.tree.flatten((params, roster.device, tables, collector._numeric))
    leaves = tuple((x.shape, str(x.dtype), x.weak_type) for x in map(jax.typeof, arrays))
    device = jax.config.jax_default_device or jax.local_devices()[0]
    placement = tuple((getattr(x, 'committed', False), getattr(x, 'sharding', None)) for x in arrays)
    return ExecutableSignature(static, tree, leaves, (device.platform, device.device_kind), (device, placement))


class ExecutableCache:
    """Worker-local AOT programs only. Never cache a backend or a bound kernel here."""

    def __init__(self):
        self._programs = {}
        self.chunk_compilations = 0

    def bind(self, collector, params, compile_guard, threads):
        key = _signature(collector, params)
        if key in self._programs:
            collector._exe = self._programs[key].copy()
            return None
        # A rebound roster can have different parameter or device signatures.
        collector._exe.clear()
        collector._jit.clear()
        collector.compile_seconds.clear()
        guard = compile_guard(key)
        with guard if guard is not None else nullcontext():
            timings = dict(collector.compile(params, threads=threads))
        if guard is not None:
            timings['stagger'] = guard.report
        self._programs[key] = collector._exe.copy()
        self.chunk_compilations += len(collector.levels)
        return timings


class MixtureCollector:
    """Every format's backend and refill collector for one run."""

    def __init__(self, plan, shared, router, *, lanes, collector_options=None, progress=None, compile_threads=None,
                 compile_guard=None):
        from pokezero.mixture_runtime import check_plan
        self.mixture = check_plan(plan, context='mixture collector')
        if router.mixture.sha256 != self.mixture.sha256:
            raise ValueError('mixture collector: the format tables are for another mixture')
        self.plan, self.shared, self.router = plan, shared, router
        self.lanes, self.options, self.progress = lanes, dict(collector_options or {}), progress
        self.backends = {item.format_id: FormatBackend(router.for_format(item.format_id), shared)
                         for item in self.mixture.formats}
        if getattr(plan, 'pool_addressing', 'global') == 'packed':
            from pokezero.mixture_runtime import require_coverage
            manifests = [backend.segments for backend in self.backends.values()]
            if any(m is None for m in manifests):
                raise ValueError('packed addressing requires segment manifests')
            prefixes = require_coverage(plan, manifests, context='mixture collector')
            starts = (b.games.stream_start for batches in plan.iterations for b in batches)
            offsets = dict(zip(starts, prefixes[:-1], strict=True))
            weights = tuple(f.weight for f in self.mixture.formats)
            for index, backend in enumerate(self.backends.values()):
                backend.packed = (self.mixture.sampling_seed, weights, self.mixture.block_games, index, offsets)
        admitted = {}
        self.bundle = getattr(router, 'calc_bundle', None)
        if getattr(plan, 'mixture_calc', None) is not None or self.bundle is not None:
            from pokezero.mixture_v5_calc import check_bundle
            check_bundle(self.bundle, self.mixture, plan.mechanics_revision, plan.v5_calc_sha256)
        for item in self.mixture.formats:
            name = item.format_id
            device = router.for_format(name)
            if device.format_id != name or device.set_source != item.set_source:
                raise ValueError(f'mixture format {name!r}: wrong format or set source')
            backend = self.backends[name]
            backend.check_plan(plan)
            backend.progress = progress
            admitted[name] = v2.FormatTables(device.prepared.engine_tables, device.prepared.observation_tables,
                                             backend.labels, None if self.bundle is None else
                                             jax.device_put(self.bundle.by_format[name].tables))
        # Retain an independent reference to the immutable device leaves. Compare by identity
        # on the hot path without transferring every host table again each round.
        self._fixed = {name: MappingProxyType(dict(tables.calculator)) for name, tables in admitted.items()
                       if tables.calculator is not None}
        widths = _lexical_widths(admitted.values())
        self._admitted = MappingProxyType(admitted)
        self._tables = MappingProxyType({name: _pad_lexical(tables, widths) for name, tables in admitted.items()})
        self.table_census = {}
        for name, tables in self._tables.items():
            self.backends[name].initialize = partial(_initialize, engine=tables.engine,
                belief=tables.observation.belief, numeric=encoder_numeric.numeric_tables())
            original = dict(jax.tree_util.tree_leaves_with_path(admitted[name]))
            census = {}
            for path, value in jax.tree_util.tree_leaves_with_path(tables):
                aval = jax.typeof(value)
                census[jax.tree_util.keystr(path)] = dict(shape=aval.shape, dtype=str(aval.dtype),
                    original_shape=jax.typeof(original[path]).shape, bytes=aval.size * aval.dtype.itemsize)
            self.table_census[name] = census
            if progress:
                progress('MIXTURE_TABLE_CENSUS', format=name, leaves=len(census),
                         bytes=sum(x['bytes'] for x in census.values()),
                         padded={k: x for k, x in census.items() if x['original_shape'] != x['shape']})
        self.executables = ExecutableCache()
        self.compile_threads, self.compile_guard = compile_threads, compile_guard or (lambda key: None)
        self.collectors: dict[str, tuple] = {}   # format id -> (layout key, collector)

    def _collector(self, format_id, roster, layout_counts, params):
        """(collector, compile timings): the format's collector rebound to ``roster`` when only the games changed (no
        timings), or a new one when the actor groups, round size or lane layout did."""
        device = self.router.for_format(format_id).prepared
        backend = self.backends[format_id]
        original = self._admitted[format_id]
        if (device.engine_tables is not original.engine or device.observation_tables is not original.observation
                or backend.labels is not original.labels):
            raise ValueError(f'mixture format {format_id!r}: admitted tables changed')
        key = (roster.groups, roster.games, len(roster.actor_archives), tuple(layout_counts),
               self.options.get('min_lanes', 128))
        held = self.collectors.get(format_id)
        backend.check_plan(self.plan)
        if getattr(self.plan, 'set_posterior_law', None) is not None and backend.device.prepared is not device:
            raise ValueError('mixture prepared handle changed')
        if held is not None and held[0] == key:
            collector = held[1].rebind(roster)
        else:
            collector = v2.RefillCollector(device.engine_tables, device.observation_tables, self.plan.model,
                                           backend.labels, roster, lanes=self.lanes,
                                           max_requests=self.plan.max_requests, layout_counts=layout_counts, **self.options)
            collector._tables = self._tables[format_id]
        if (collector._tables is not self._tables[format_id] or collector.engine_tables is not original.engine
                or collector.observation_tables is not original.observation or collector.labels is not original.labels):
            raise ValueError(f'mixture format {format_id!r}: collector tables changed')
        timings = self.executables.bind(collector, params, self.compile_guard, self.compile_threads)
        if self.progress:
            self.progress('MIXTURE_EXECUTABLE_REUSE', format=format_id, compile_cache_hit=timings is None,
                          lanes=[x.lanes for x in collector.levels],
                          chunk_compilations=0 if timings is None else len(collector.levels),
                          total_chunk_compilations=self.executables.chunk_compilations)
        self.collectors[format_id] = (key, collector)
        return collector, timings

    def collect(self, build_roster, params_for, *, streams, layout_counts=None, cap_as_tie=False):
        """Play one round of declared rank-local ``streams``. ``build_roster(prepared, backend)`` returns the whole
        round's (roster, *rest) in one format's pool; ``params_for(roster)`` returns the actor parameters in its archive order; ``layout_counts(roster, *rest)``
        gives the planned games per actor group. Returns a namespace: ``store``, ``records``, ``stats``, ``loops``,
        ``formats`` (per-format counts), ``assignments``, ``roster`` (the last one, for its archive order), ``rest``,
        ``compile_timings`` (of the formats compiled now), ``row_capacity`` and ``phase_seconds``."""
        stores, records, stats, loops, report, rest = [], [], [], [], {}, None
        groups = None
        compiled, capacity = {}, 0
        phase = dict.fromkeys(('construct', 'collector_compile', 'collect', 'finalize'), 0.)
        clock = time.perf_counter()

        def mark(name):
            nonlocal clock
            now = time.perf_counter()
            phase[name] += now - clock
            clock = now
        streams = np.asarray(streams)
        assignments = round_formats(self.mixture, streams)
        active_formats = {a.index for a in assignments}
        source_indices = []
        if not active_formats:
            raise ValueError('mixture round needs at least one stream')
        rows = format_rows(self.mixture, self.shared, assignments)
        for index, item in enumerate(self.mixture.formats):
            if index not in active_formats:
                report[item.format_id] = dict(games=0, rows=0, hidden_unknown=0, hidden_live=0)
                continue
            device = self.router.for_format(item.format_id)
            roster, *extra = build_roster(device.prepared, self.backends[item.format_id])
            if groups is None:
                groups, rest = (roster.groups, roster.actor_archives), extra
            if not np.array_equal(roster.streams, streams) or (roster.groups, roster.actor_archives) != groups:
                raise ValueError('mixture round: roster differs from planned streams or actor groups')
            active = np.asarray([a.index == index for a in assignments])
            report[item.format_id] = dict(
                games=int(active.sum()), rows=0,
                hidden_unknown=sum(a.index == index and a.conditioning_id == mixtures.UNKNOWN_FORMAT for a in assignments),
                hidden_live=sum(a.index == index and a.conditioning_id == mixtures.LIVE_FORMAT for a in assignments))
            params = params_for(roster)
            if self.bundle is not None:
                from pokezero.v5_calc_model import TABLE_PREFIX, PARAM_PREFIX, parameter_shapes
                member = self.bundle.members[index]
                tables = self._tables[item.format_id].calculator
                if (member.format_id != item.format_id or member.set_source != item.set_source
                        or not v2.tables_identical(tables, self._fixed[item.format_id])):
                    raise ValueError('active calculator tables changed')
                shapes = parameter_shapes(self.plan.model.width)
                for actor in params:
                    if (any(k.startswith(TABLE_PREFIX) for k in actor)
                            or {k: v.shape for k, v in actor.items() if k.startswith(PARAM_PREFIX)} != shapes
                            or any(actor[k].dtype != j.float32 for k in shapes)):
                        raise ValueError('expected unbound learned calculator blocks')
                fixed = {TABLE_PREFIX + k: v for k, v in tables.items()}
                params = tuple({**actor, **fixed} for actor in params)
            # Without a planner's expectation, spread the lanes by group count alone: a layout that follows one round's
            # draws would recompile the next round.
            counts = [1] * len(roster.groups) if layout_counts is None else layout_counts(roster, *extra)
            selected = v2.select_games(roster, active, format_rows=rows)
            mark('construct')
            collector, timings = self._collector(item.format_id, selected, [max(1., float(c)) for c in counts], params)
            if timings is not None:
                compiled[item.format_id] = timings
            capacity = max(capacity, collector.row_capacity())
            mark('collector_compile')
            result = collector.run(params)
            mark('collect')
            store = v2.finalize(result, loss_config=self.plan.loss, discount=self.plan.discount, cap_as_tie=cap_as_tie)
            if self.bundle is not None:
                if not np.isin(_host_rows(store, 'streams'), streams[active]).all():
                    raise ValueError('collector emitted a stream outside the active source')
                source_indices.append(np.full(store.n, index, np.int32))
            records.append(v2.game_records(result))
            stats.append(result.stats)
            loops.append(v2.loop_summary(result))
            # finalize borrows fields from segments. Keep the device store when
            # no other format needs capacity on this rank.
            result.segments.clear()
            del result
            if len(active_formats) > 1:
                for name in store.arrays:
                    store.arrays[name] = _host_rows(store, name).copy()
            stores.append(store)
            mark('finalize')
            report[item.format_id].update(rows=store.n, dispositions=store.stats['dispositions'])
            if self.progress is not None:
                self.progress('MIXTURE_FORMAT_COLLECTED', format=item.format_id, **report[item.format_id])
        merged = SimpleNamespace(store=merge_stores(stores), records=merge_records(records, streams),
                                 stats=merge_run_stats(stats), loops=v2.combine_loops(loops), formats=report,
                                 assignments=assignments, roster=roster, rest=rest, compile_timings=compiled or None,
                                 row_capacity=capacity, phase_seconds=phase)
        if self.bundle is not None:
            # merge_stores concatenates the active collectors in this order. The learner
            # independently checks these labels against the global stream assignments.
            merged.source_index = np.concatenate(source_indices)
            merged.source_index.setflags(write=False)
        mark('finalize')
        return merged

    def close(self):
        for backend in self.backends.values():
            backend.close()
