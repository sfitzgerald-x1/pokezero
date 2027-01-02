"""Canonical global batches over disjoint V2 collector shards.

Rows are exchanged once per round, not once per optimizer step. Each learner segment retains the size
of its original construction block. Each global batch is split contiguously
across ranks, including zero-weight tails. Masked-loss denominators and PPO
advantage moments are global; gradients are summed before clipping/AdamW.
This is different from averaging independently normalized rank-local losses.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import time

import numpy as np

from . import set_source_mixture as mixtures, v2_trainer as v2

SOURCE_ROUTE_VERSION = 'pokezero.v2_source_route.v1'
PADDING_SOURCE = -1


def recipe_train(reference, recipe):
    """Explicit S0 recipe package; preserve every other direct-reference control."""
    recipes = dict(R5=(512, 5), R2=(2048, 2), R2x1=(2048, 1), R1=(4096, 1))
    if recipe not in recipes or reference.batch_size != 512 or reference.epochs != 5:
        raise ValueError('R5/512x5 reference and explicit R5/R2/R2x1/R1 recipe required')
    batch, epochs = recipes[recipe]
    return replace(reference, batch_size=batch, epochs=epochs,
        learning_rate=reference.learning_rate * batch / 512)


def shard_bounds(games, rank, world_size):
    if (type(games) is not int or games <= 0 or type(world_size) is not int or world_size <= 0
            or games % world_size or type(rank) is not int or not 0 <= rank < world_size):
        raise ValueError('positive game count divisible into nonempty rank shards required')
    return games * rank // world_size, games * (rank + 1) // world_size


@dataclass(frozen=True)
class Layout:
    destinations: np.ndarray  # rank for each input row (input ranks concatenated)
    slots: np.ndarray         # padded local output slot for each input row
    counts: tuple            # true global row count in each optimizer batch
    segments: tuple          # padded local segment lengths
    digest: str              # canonical keys, independent of collection partition
    local_batch: int


_MIX_INCREMENT = 0x9E3779B97F4A7C15


def _mix64(values):
    """SplitMix64 finalizer on a uint64 array (wrapping arithmetic, platform independent)."""
    values = values ^ (values >> np.uint64(30))
    values = values * np.uint64(0xBF58476D1CE4E5B9)
    values = values ^ (values >> np.uint64(27))
    values = values * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def row_permutation_keys(keys, seed, iteration):
    """Seeded hash of (seed, round, stream) for every row: the global shuffle sort key.

    A function of the row's global address only, so every rank (and any world size) derives the same order.
    """
    from .multimeta_trunk import check_seed
    check_seed(seed)
    if type(iteration) is not int or not 0 <= iteration < 2**63:
        raise ValueError('nonnegative integer row permutation round required')
    keys = np.asarray(keys, dtype=np.int64)
    with np.errstate(over='ignore'):
        hashed = _mix64(np.full(len(keys), seed, dtype=np.uint64) + np.uint64(_MIX_INCREMENT))
        for index, value in enumerate((np.full(len(keys), iteration, dtype=np.int64), keys[:, 0]), start=1):
            hashed = _mix64((hashed + np.uint64(_MIX_INCREMENT) * np.uint64(index)) ^ value.astype(np.uint64))
    return hashed


def layout_batch_stats(keys, layout):
    """Rows, games and frames per global optimizer batch (descriptive; identical on every rank)."""
    keys = np.asarray(keys, dtype=np.int64)
    batch = layout.slots // layout.local_batch   # a rank-local slot // local batch is the global batch index
    if len(keys) != len(batch):
        raise ValueError('one layout slot per input row required')
    count = len(layout.counts)
    # Count runs of equal (batch, stream) without a structured-array unique sort.
    order = np.lexsort((keys[:, 0], batch))
    batches, streams = batch[order], keys[order, 0]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (batches[1:] != batches[:-1]) | (streams[1:] != streams[:-1])
    games = np.bincount(batches[first], minlength=count)
    frames = np.bincount(batch, weights=keys[:, 1].astype(np.float64), minlength=count) / np.maximum(
        np.bincount(batch, minlength=count), 1)
    return dict(batches=count, rows_min=int(min(layout.counts)), rows_last=int(layout.counts[-1]),
                segments=len(layout.segments), games_min=int(games.min()), games_p10=float(np.percentile(games, 10)),
                games_median=float(np.median(games)), games_mean=float(games.mean()), games_max=int(games.max()),
                batches_under_300_games=int((games < 300).sum()), frame_mean_min=float(frames.min()),
                frame_mean_max=float(frames.max()), frame_mean_sd=float(frames.std()))


def learner_blocks(batches, mixture, permutation):
    """Interleave seeded source rosters proportionally, then cut at constructor boundaries."""
    if permutation is None or getattr(mixture, 'block_games', None) is None or len(batches) <= 1:
        return batches

    streams = np.asarray([stream for batch in batches for stream in batch], dtype=np.int64)
    keys = streams[:, None]
    sources = assigned_sources(keys, mixture)
    order = np.lexsort((streams, row_permutation_keys(keys, *permutation), sources))
    # Space each source's sorted streams evenly on [0, 1). Stable ties alternate
    # equal-sized sources exactly, even across a short final segment.
    _, starts, counts = np.unique(sources[order], return_index=True, return_counts=True)
    position = (np.arange(len(order)) - np.repeat(starts, counts) + 0.5) / np.repeat(counts, counts)
    mixed = streams[order[np.argsort(position, kind='stable')]]
    cuts = np.cumsum([len(batch) for batch in batches])[:-1]
    return [tuple(block.tolist()) for block in np.split(mixed, cuts)]


def _rank_block_stats(all_keys, layout, mixture, global_batch):
    # Count actual contributing sources, regardless of the displayed format token.
    batch = layout.slots // layout.local_batch
    count = len(layout.counts)
    width = len(mixture.formats)
    cells = np.bincount(batch * width + assigned_sources(all_keys, mixture), minlength=count * width)
    full = cells.reshape(count, width)[np.asarray(layout.counts) == global_batch]
    sources = np.count_nonzero(full, axis=1)
    low = np.full(count, np.iinfo(np.int64).max, np.int64)
    high = np.zeros(count, np.int64)
    np.minimum.at(low, batch, all_keys[:, 1])
    np.maximum.at(high, batch, all_keys[:, 1])
    inversions = low[1:] < high[:-1]
    # Segment lengths are padded local slots. Frames restart at each segment boundary.
    ends = np.cumsum(layout.segments)[:-1] // layout.local_batch
    inversions[ends - 1] = False
    return dict(full_batches=len(full), single_format_full_batches=int((sources == 1).sum()),
                min_formats_per_full_batch=int(sources.min()) if len(full) else None,
                frame_inversions=int(inversions.sum()))


def canonical_layout(keys, batches, global_batch, world_size, permutation=None):
    """Address rows by (block, frame, row-in-block, owner), never collection order.

    A seed shuffles streams within each frame, preserving block tails and temporal order.
    """
    if (type(global_batch) is not int or type(world_size) is not int or world_size < 1
            or global_batch <= 0 or global_batch % world_size):
        raise ValueError('global optimizer batch must divide exactly across ranks')
    keys = np.asarray(keys, dtype=np.int64)
    if keys.ndim != 2 or keys.shape[1] != 3 or not len(keys):
        raise ValueError('nonempty (stream, frame, owner) rows required')
    position = {}
    for block, streams in enumerate(batches):
        for row, stream in enumerate(streams):
            if stream in position:
                raise ValueError('duplicate declared game stream')
            position[int(stream)] = (block, row)
    # Search the small roster once per row, including sparse/nonmonotonic stream IDs.
    streams = np.asarray(sorted(position), dtype=np.int64)
    indices = np.searchsorted(streams, keys[:, 0])
    if np.any(indices == len(streams)) or not np.array_equal(streams[indices], keys[:, 0]):
        raise ValueError('row outside the declared global roster')
    if (keys[:, 1] < 0).any() or not np.isin(keys[:, 2], [0, 1]).all():
        raise ValueError('nonnegative frame and original owner required')
    blocks, rows = np.asarray([position[int(s)] for s in streams], np.int64).T
    block = blocks[indices]
    if permutation is None:
        order = np.lexsort((keys[:, 2], rows[indices], keys[:, 1], block))
    else:
        seed, iteration = permutation
        hashed = row_permutation_keys(streams[:, None], seed, iteration)[indices]
        order = np.lexsort((keys[:, 2], keys[:, 0], hashed, keys[:, 1], block))
    # Both total orders include owner, frame and a unique stream identifier
    # (even on hash collisions). Equal addresses are therefore adjacent.
    ordered = keys[order].astype('<i8', copy=False)
    if np.any(np.all(ordered[1:] == ordered[:-1], axis=1)):
        raise ValueError('duplicate global training row')
    digest = hashlib.sha256(ordered).hexdigest()
    del ordered
    groups = np.bincount(block, minlength=len(batches))
    local = global_batch // world_size
    destinations = np.empty(len(keys), np.int64); slots = np.empty(len(keys), np.int64)
    counts = []; segments = []; offset = 0; step = 0
    for n in groups:
        n = int(n)
        if not n:
            continue
        within = np.arange(n)
        selected = order[offset:offset + n]
        destinations[selected] = (within % global_batch) // local
        slots[selected] = (step + within // global_batch) * local + within % local
        batches_in_segment = (n + global_batch - 1) // global_batch
        counts.extend(min(global_batch, n - i * global_batch) for i in range(batches_in_segment))
        segments.append(batches_in_segment * local)
        offset += n; step += batches_in_segment
    return Layout(destinations, slots, tuple(counts), tuple(segments), digest, local)


def gather(value, runtime):
    if runtime.world_size == 1:
        return [value]
    import torch.distributed as dist
    values = [None] * runtime.world_size
    dist.all_gather_object(values, value, group=runtime.process_group)
    return values


def rank_rows(layout, offsets, rank):
    """(rows received from each rank, their global indices, their local slots, padded local rows) of one rank."""
    incoming = [np.flatnonzero(layout.destinations[a:b] == rank) + a for a, b in zip(offsets, offsets[1:])]
    indices = np.concatenate(incoming)
    return [len(i) for i in incoming], indices, layout.slots[indices], len(layout.counts) * layout.local_batch


# ---------------------------------------------------------------------------
# Source routing of a set-source mixture. A row's true source is a function of its game stream alone, so every rank
# rebuilds it from the gathered row addresses. It is never read from the observation: the conditioning token may be
# UNKNOWN or LIVE. It stays beside the store, never in ``tensors``: no model input, target or gradient ever carries it.


@dataclass(frozen=True)
class SourceRouting:
    """What a run routes by: its mixture and the canonical digest of its calculators' declaration."""
    mixture: mixtures.SetSourceMixture
    calc_sha256: str

    def __post_init__(self):
        if type(self.mixture) is not mixtures.SetSourceMixture or not mixtures._hex64(self.calc_sha256):
            raise ValueError('source routing needs a typed set-source mixture and its calculator digest')

    def roots(self):
        return dict(version=SOURCE_ROUTE_VERSION, mixture_sha256=self.mixture.sha256, calc_sha256=self.calc_sha256)


def _locked(array, dtype):
    """A read-only view of a private copy."""
    copy = np.array(array, dtype=dtype, order='C'); copy.setflags(write=False)
    return copy.view()


@dataclass(frozen=True, eq=False)
class SourceRoute:
    """The true source of every slot of one rank's row store, checked when made and at every ``check``.

    ``source``: int32 index into the mixture's formats, -1 on padding. ``valid``: the slots holding a real row (a
    zero-weight row is real). ``template_source``: the source of the row every padding slot copies; None without
    padding templates. ``identity``: the store-identity part, equal on every rank."""
    source: np.ndarray
    valid: np.ndarray
    template_source: int | None
    sources: int
    version: str
    mixture_sha256: str
    calc_sha256: str
    keys_sha256: str      # row addresses in the store's canonical order
    global_sha256: str    # global_route_digest: independent of rank count and row order
    local_keys_sha256: str  # received addresses by rank and slot, outside the shared identity
    local_sha256: str     # this rank's slots

    def __post_init__(self):
        source, valid = np.asarray(self.source), np.asarray(self.valid)
        if source.dtype != np.int32 or valid.dtype != np.bool_ or source.ndim != 1 or source.shape != valid.shape:
            raise ValueError('source route needs one int32 source and one valid flag per slot')
        object.__setattr__(self, 'source', _locked(source, np.int32))
        object.__setattr__(self, 'valid', _locked(valid, np.bool_))
        self.check()

    @property
    def rows(self):
        return len(self.source)

    @property
    def identity(self):
        return dict(version=self.version, mixture_sha256=self.mixture_sha256, calc_sha256=self.calc_sha256,
                    keys_sha256=self.keys_sha256, global_sha256=self.global_sha256)

    def check(self):
        if self.version != SOURCE_ROUTE_VERSION or any(not mixtures._hex64(value) for value in (
                self.mixture_sha256, self.calc_sha256, self.keys_sha256, self.global_sha256, self.local_keys_sha256)):
            raise ValueError('source route version or digests are malformed')
        if type(self.sources) is not int or self.sources < 1:
            raise ValueError('source route needs its source count')
        if (self.source < PADDING_SOURCE).any() or (self.source >= self.sources).any():
            raise ValueError('source route names a source outside the mixture')
        if not np.array_equal(self.source >= 0, self.valid):
            raise ValueError('source route sentinels differ from the real rows')
        if self.template_source is None:
            if not self.valid.all():
                raise ValueError('padding slots need the source of their template row')
        elif type(self.template_source) is not int or not 0 <= self.template_source < self.sources:
            raise ValueError('source route names a template source outside the mixture')
        if self.local_sha256 != _local_route_digest(self.source, self.valid, self.template_source, self.sources,
                                                     self.identity, self.local_keys_sha256):
            raise ValueError('source route content differs from its digest')
        return self


def _local_route_digest(source, valid, template_source, sources, identity, local_keys_sha256):
    digest = hashlib.sha256(v2._sha(dict(identity, rows=len(source), template_source=template_source,
                                         sources=sources, local_keys_sha256=local_keys_sha256)).encode())
    digest.update(source.astype('<i4').tobytes()); digest.update(valid.astype('u1').tobytes())
    return digest.hexdigest()


def assigned_sources(keys, mixture):
    """int32 source index of every (stream, frame, owner) row: ``mixture.assign`` once per distinct stream."""
    keys = np.asarray(keys, dtype=np.int64)
    streams, inverse = np.unique(keys[:, 0], return_inverse=True)
    index = np.asarray([mixture.assign(int(stream)).index for stream in streams], dtype=np.int32)
    return index[inverse.reshape(-1)]


def global_route_digest(keys, assignment, routing):
    """Digest of every row's address and source under the routing's roots.

    Rows are taken in address order, so every rank, rank count, collection partition and training order agrees."""
    keys = np.asarray(keys, dtype=np.int64); assignment = np.asarray(assignment)
    if keys.ndim != 2 or keys.shape[1] != 3 or assignment.shape != (len(keys),):
        raise ValueError('one source per (stream, frame, owner) row required')
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    digest = hashlib.sha256(v2._sha(dict(routing.roots(), rows=len(keys))).encode())
    rows = np.column_stack((keys, assignment.astype(np.int64, copy=False)))
    digest.update(np.ascontiguousarray(rows[order], dtype='<i8'))
    return digest.hexdigest()


def _local_keys_digest(rank, keys, slots):
    """Bind even all-padding ranks distinctly, independent of incoming sender order."""
    digest = hashlib.sha256(v2._sha(dict(rank=int(rank))).encode())
    rows = np.column_stack((slots, keys))
    digest.update(np.ascontiguousarray(rows[np.argsort(slots)], dtype='<i8'))
    return digest.hexdigest()


def _source_route(source, valid, template_source, routing, *, keys_sha256, local_keys_sha256, global_sha256):
    identity = dict(routing.roots(), keys_sha256=keys_sha256, global_sha256=global_sha256)
    sources = len(routing.mixture.formats)
    return SourceRoute(source=source, valid=valid, template_source=template_source, sources=sources, **identity,
                       local_keys_sha256=local_keys_sha256,
                       local_sha256=_local_route_digest(source, valid, template_source, sources, identity,
                                                        local_keys_sha256))


def reconstruct_source_route(all_keys, lengths, layout, rank, routing):
    """One rank's ``SourceRoute`` after ``canonical_layout``, from the gathered addresses (``lengths`` rows per rank).

    The padding template is the first row of the first nonempty rank, so its source is that row's own."""
    if type(routing) is not SourceRouting:
        raise ValueError('typed source routing required')
    all_keys = np.asarray(all_keys, dtype=np.int64)
    if (all_keys.ndim != 2 or all_keys.shape[1] != 3 or not len(all_keys)
            or not sum(lengths) == len(all_keys) == len(layout.slots) == len(layout.destinations) == sum(layout.counts)):
        raise ValueError('source route needs exactly the row addresses its layout was built from')
    assignment_index = assigned_sources(all_keys, routing.mixture)
    offsets = np.cumsum([0, *lengths])
    _, receive_indices, receive_slots, target_rows = rank_rows(layout, offsets, rank)
    if (len(np.unique(receive_slots)) != len(receive_slots)
            or ((receive_slots < 0) | (receive_slots >= target_rows)).any()):
        raise ValueError('received rows need distinct slots inside the padded store')
    valid = np.zeros(target_rows, dtype=np.bool_); valid[receive_slots] = True
    src = np.full(target_rows, PADDING_SOURCE, np.int32); src[receive_slots] = assignment_index[receive_indices]
    template_rank = next(i for i, n in enumerate(lengths) if n)
    return _source_route(src, valid, int(assignment_index[offsets[template_rank]]), routing, keys_sha256=layout.digest,
                         local_keys_sha256=_local_keys_digest(rank, all_keys[receive_indices], receive_slots),
                         global_sha256=global_route_digest(all_keys, assignment_index, routing))


def standalone_source_route(keys, routing, order=None):
    """The route of an unpadded single-process store. ``order``: the permutation its rows were put in, such as
    ``v2_fused.file_pipeline_order``'s (None: ``keys`` order)."""
    if type(routing) is not SourceRouting:
        raise ValueError('typed source routing required')
    keys = np.asarray(keys, dtype=np.int64)
    if keys.ndim != 2 or keys.shape[1] != 3 or not len(keys) or len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError('nonempty distinct (stream, frame, owner) rows required')
    order = np.arange(len(keys)) if order is None else np.asarray(order)
    if not np.array_equal(np.sort(order), np.arange(len(keys))):
        raise ValueError('source route order must be a permutation of the rows')
    keys = keys[order]; assignment = assigned_sources(keys, routing.mixture)
    keys_sha256 = hashlib.sha256(keys.astype('<i8').tobytes()).hexdigest()
    return _source_route(assignment, np.ones(len(keys), dtype=np.bool_), None, routing,
                         keys_sha256=keys_sha256, local_keys_sha256=keys_sha256,
                         global_sha256=global_route_digest(keys, assignment, routing))


def attach_source_route(store, route):
    """Bind a standalone store to its route (once), outside ``tensors`` and inside its identity."""
    if type(route) is not SourceRoute or route.check().rows != store.rows:
        raise ValueError('a source route for exactly the rows of this store required')
    if getattr(store, 'source_route', None) is not None:
        raise ValueError('the store already has a source route')
    store.standalone_keys_sha256 = route.keys_sha256
    store.source_route = route
    store.store_id = v2._sha(dict(original=store.store_id, source_route=route.identity))
    return store


def distribute_store(store, keys, batches, runtime, *, permutation=None, source_routing=None):
    """All-to-all real rows, then pad each rank's slice of each global batch.

    Only compact row addresses/statuses are replicated on the host. Feature
    tensors stay on the devices and are exchanged one column at a time. The
    input store is consumed to avoid holding two full copies after exchange.
    ``permutation`` is passed to ``canonical_layout`` (None: production order).
    ``source_routing`` (a ``SourceRouting``; None: nothing changes) gives the
    result a checked ``source_route`` and binds it into the store identity.
    """
    torch = v2._torch()
    if source_routing is not None and type(source_routing) is not SourceRouting:
        raise ValueError('typed source routing required')
    if runtime.v2_config.order != 'ordered' or not runtime.v2_config.distributed_rows:
        raise ValueError('explicit canonical distributed file order required')
    keys = np.asarray(keys, dtype=np.int64)
    if len(keys) != store.rows:
        raise ValueError('one original address per local training row required')
    status = store.terminal_status or ('UNKNOWN',) * store.rows
    metadata = dict(keys=keys, permutation=permutation, complete=np.asarray([s == 'COMPLETE' for s in status], bool), store_id=store.store_id,
        fields={k: (tuple(t.shape[1:]), str(t.dtype)) for k, t in store.tensors.items()}, bindings=store.bindings,
        source_routing=None if source_routing is None else source_routing.roots())
    gather_start = time.perf_counter()
    parts = gather(metadata, runtime)
    gathered = time.perf_counter()
    if any(p['source_routing'] != metadata['source_routing'] or p.get('permutation') != permutation for p in parts):
        raise ValueError('ranks disagree on the source routing (version, mixture or calculators)')
    if any(p['fields'] != metadata['fields'] or p['bindings'] != metadata['bindings']
            or p['store_id'] != metadata['store_id'] for p in parts):
        raise ValueError('all ranks must share row columns and namespace')
    lengths = [len(p['keys']) for p in parts]; offsets = np.cumsum([0, *lengths])
    all_keys = np.concatenate([p['keys'] for p in parts])
    batches = learner_blocks(batches, getattr(runtime, "set_source_mixture", None), permutation)
    layout = canonical_layout(all_keys, batches, runtime.train_config.batch_size, runtime.world_size,
                              permutation=permutation)
    layout_stats = layout_batch_stats(all_keys, layout)
    mixture = getattr(runtime, 'set_source_mixture', None)
    if permutation is not None and getattr(mixture, 'block_games', None) is not None:
        layout_stats.update(_rank_block_stats(all_keys, layout, mixture, runtime.train_config.batch_size))
    start, end = offsets[runtime.rank:runtime.rank + 2]
    local_dest = layout.destinations[start:end]
    send_indices = np.argsort(local_dest, kind='stable')
    send_counts = np.bincount(local_dest, minlength=runtime.world_size).tolist()
    receive_counts, receive_indices, receive_slots, target_rows = rank_rows(layout, offsets, runtime.rank)
    # Checked before any row moves.
    route = None if source_routing is None else reconstruct_source_route(all_keys, lengths, layout, runtime.rank,
                                                                         source_routing)
    # Empty tails on a rank still need a valid dummy input. Exchange one valid
    # row per field as a padding template; its training weight will be zero.
    template_rank = next(i for i, n in enumerate(lengths) if n)
    routed = time.perf_counter()
    sends = torch.as_tensor(send_indices, device=store.device)
    slots = torch.as_tensor(receive_slots, device=store.device)
    output = {}
    for name in sorted(list(store.tensors)):
        original = store.tensors.pop(name)
        template = original[:1].clone() if runtime.rank == template_rank else torch.empty(
            (1, *original.shape[1:]), dtype=original.dtype, device=store.device)
        if runtime.world_size > 1:
            import torch.distributed as dist
            dist.broadcast(template, template_rank, group=runtime.process_group)
        sent = original.index_select(0, sends).contiguous()
        received = torch.empty((sum(receive_counts), *original.shape[1:]), dtype=original.dtype, device=store.device)
        if runtime.world_size > 1:
            dist.all_to_all_single(received, sent, output_split_sizes=receive_counts,
                input_split_sizes=send_counts, group=runtime.process_group)
        else:
            received.copy_(sent)
        value = template.expand(target_rows, *template.shape[1:]).clone()
        value.index_copy_(0, slots, received)
        output[name] = value
        del original, sent, received, template
    valid = torch.zeros(target_rows, dtype=torch.bool, device=store.device); valid[slots] = True
    if route is not None and not np.array_equal(route.source >= 0, valid.cpu().numpy()):
        raise ValueError('source route differs from the exchanged rows')
    output['training_weights'] = torch.where(valid, output['training_weights'], 0.)
    complete = np.concatenate([p['complete'] for p in parts])
    status = np.full(target_rows, 'UNKNOWN', dtype=object)
    status[receive_slots] = np.where(complete[receive_indices], 'COMPLETE', 'UNKNOWN')
    output.update(store.bindings, terminal_status=tuple(status))
    result = v2.row_store(output, runtime.model_config, runtime.loss_config, segments=layout.segments,
        store_id=v2._sha(dict(original=store.store_id, keys=layout.digest, counts=layout.counts,
            global_batch=runtime.train_config.batch_size, world_size=runtime.world_size,
            **({} if route is None else dict(source_route=route.identity)))))
    if route is not None:
        result.local_keys_sha256 = _local_keys_digest(runtime.rank, all_keys[receive_indices], receive_slots)
        result.source_route = route
        layout_stats.update(source_route=route.identity)
    result.distributed_layout = layout
    # Local wall times must stay out of layout_stats (compared across ranks).
    result.exchange_seconds = dict(metadata_gather=gathered - gather_start, layout_and_route=routed - gathered,
                                   exchange_and_validate=time.perf_counter() - routed)
    result.layout_stats = dict(layout_stats, permutation=None if permutation is None else list(permutation))
    return result


class GlobalOrder(v2.BatchOrder):
    def __init__(self, store, runtime):
        layout = store.distributed_layout
        super().__init__(store.rows, store.segments, layout.local_batch,
            order='ordered', seed=runtime.train_config.seed, world_size=1)
        self.layout = layout; self.rank_count = runtime.world_size
        if self.steps_per_epoch != len(layout.counts):
            raise ValueError('padded row layout differs from global batch accounting')

    def describe(self):
        return dict(super().describe(), rank_count=self.rank_count, global_counts=list(self.layout.counts),
            global_keys_sha256=self.layout.digest, loss_reduction='global_weighted_terms_v1')

    def rank_batch(self, step, rank):
        return step

    def step_rows(self, step):
        return self.layout.counts[step]


class DistributedTrainer(v2.Trainer):
    """Synchronous data parallel update with globally normalized loss terms."""
    def __init__(self, runtime):
        if (not runtime.v2_config.distributed_rows or runtime.v2_config.order != 'ordered'
                or runtime.v2_config.mode == 'reference'
                or runtime.train_config.batch_size % runtime.world_size):
            raise ValueError('ordered distributed static loss and divisible global batch required')
        super().__init__(runtime)

    def _batch_order(self, store):
        if not hasattr(store, 'distributed_layout'):
            raise ValueError('canonical redistributed row store required')
        return GlobalOrder(store, self.runtime)

    def _batch(self, store, order, epoch, index, pad):
        batch, _, host = super()._batch(store, order, epoch, index, pad)
        n = max(0, min(order.batch_size, order.layout.counts[index] - self.runtime.rank * order.batch_size))
        return batch, n, host

    def _sum(self, value):
        if self.runtime.world_size > 1:
            import torch.distributed as dist
            dist.all_reduce(value, group=self.runtime.process_group)
        return value

    def _step(self, batch, store, host):
        torch = v2._torch(); w = batch['training_weights'].detach(); active = w > 0
        ppo = batch['ppo_advantage_mask'] & active
        zeros = torch.zeros_like(active)
        masks = dict(entropy=active,
            search_policy_loss=batch.get('search_policy_target_mask', zeros) & active,
            value_loss=(batch['ppo_value_target_mask'] | batch.get('search_value_target_mask', zeros)) & active)
        if self.runtime.model_config.treatment:
            masks.update(opponent_action_loss=batch['opponent_semantic_action_target_mask'] & active,
                hidden_species_loss=batch['hidden_set_target_mask'] & active[:, None],
                survival_loss=batch['pokemon_end_target_mask'] & active[:, None])
        names = v2.metric_names(self.runtime.model_config, self.runtime.loss_config)[:-1:2]
        pw = torch.where(ppo, w, 0.)
        # Identical masks use the same FP32 reduction. Keep every original
        # position in the collective, including the repeated denominators.
        sums = {name: torch.where(mask, w if mask.ndim == 1 else w[:, None], 0).sum()
                for name, mask in masks.items()}
        sums.update(policy_loss=pw.sum(), uniform_kl=sums['entropy'])
        if self.runtime.model_config.treatment:
            sums.update(hidden_variant_loss=sums['hidden_species_loss'], final_hp_loss=sums['survival_loss'])
        denominators = torch.stack([sums[n] for n in names])
        advantage = torch.where(ppo, batch['ppo_advantages'].detach(), 0.)
        combined = self._sum(torch.cat([denominators, torch.stack([ppo.sum(), (advantage * pw).sum()])]))
        denominators = combined[:len(names)]; count, numerator = combined[-2:]
        total = denominators[names.index('policy_loss')].clamp(min=torch.finfo(w.dtype).tiny)
        mean = numerator / total
        variance = self._sum((torch.where(ppo, (advantage - mean).square(), 0.) * pw).sum()) / total
        batch = dict(batch, _v2_global_denominators=torch.where(denominators > 0, denominators, 1.),
            _v2_global_advantage=torch.stack([count, mean, variance]))
        return super()._step(batch, store, host)

    def _all_reduce_gradients(self, participating):
        # Each local gradient already uses the GLOBAL term denominator.
        torch = v2._torch()
        gradients = [torch.zeros_like(p) if p.grad is None else p.grad for p in self._parameters]
        flat = self._sum(torch.cat([g.reshape(-1) for g in gradients])); offset = 0
        for p, g in zip(self._parameters, gradients):
            p.grad = flat[offset:offset + g.numel()].view_as(g); offset += g.numel()

    def _flush(self, pending):
        # Metrics are local contributions too. Reduce only metrics, not the
        # already-global gradient norm or rank participation/finite flags.
        values = self._buffer[:len(pending), :len(self._names)].contiguous()
        self._sum(values); self._buffer[:len(pending), :len(self._names)].copy_(values)
        return super()._flush(pending)
