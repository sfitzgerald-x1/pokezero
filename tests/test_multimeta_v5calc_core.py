"""Pure core of the mixture calculator: source routes, the calculator bundle, windowed features and packing, actor binding.

Everything runs on NumPy with a fake calculator whose output depends on the row and on the member's commitment. The Torch
classes repeat the packing and the exchange with the production operations where Torch is installed.
"""
import copy
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import functools
import hashlib
import importlib.util
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from pokezero import declared_binding, mixture_v5_calc as mc, posterior_law_flag, set_source, set_source_mixture as mixtures
from pokezero import v2_distributed as vd, v5_calc as v5, v5_calc_classes as vcl, v5_calc_model as cm

HAS_TORCH = importlib.util.find_spec('torch') is not None
REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
PINS = ('sets-24c80eef', 'sets-1d8968ac', 'sets-a83c88b8', 'sets-2079c747')
WIDTH = 8
S, P = cm.STORE_PREFIX, cm.PACK_PREFIX


@functools.lru_cache(maxsize=None)
def mixture_for():
    formats = tuple(mixtures.MixtureFormat(f'f{i}', pin, 1) for i, pin in enumerate(PINS))
    return mixtures.SetSourceMixture(formats, 42, 'a' * 64, 1813, 'b' * 64, 2500, 2500, True)


def layer_for(tables, pin, width=WIDTH):
    record = set_source.lineage(pin)
    k1 = dict(sha256=record.k1_tables_sha256, prior_sha256=record.k1_prior_sha256, source_hash=record.source_hash,
              declared=dict(Cd=6, Ca=6, Cs=4, pool=14), law=3, law_sha256=posterior_law_flag.run_declaration(3, pin)[1],
              held_column=v5.HELD_ITEM_COLUMN)
    calc = dict(version=v5.VERSION, rung=cm.RUNG_DEFAULT, normalisation_sha256=v5.normalisation_sha256(),
                tables_sha256=vcl.tables_sha256(tables), k1=k1, source=dict(showdown=REVISION))
    return cm.declaration(calc, width=width)


def tables_for(i, **shapes):
    shapes = dict(dict(cl_species=(1813,), var_exists=(2, 64), def_valid=(2, 6), atk_valid=(2, 14, 6), spe_valid=(2, 4)),
                  **shapes)
    tables = {cm.CLASS_PREFIX + name: np.zeros(shape, np.int32) for name, shape in shapes.items()}
    tables[cm.CLASS_PREFIX + 'cl_species'][1] = i + 1      # each member's tables differ
    tables.update({'rung.M': np.zeros(10, np.int32), 'rung.R': np.zeros(2, np.int32),
                   v5.LAW_HELD_KEY: np.zeros(v5.HELD_ITEM_COLUMN + 1, np.int32)})
    return tables


def calculators():
    out = {}
    for i, item in enumerate(mixture_for().formats):
        tables = tables_for(i)
        out[item.format_id] = (tables, layer_for(tables, item.set_source))
    return out


@functools.lru_cache(maxsize=None)
def bundle_for():
    return mc.admit_bundle(mixture_for(), calculators(), mechanics_revision=REVISION)


def routing_for():
    return vd.SourceRouting(mixture_for(), bundle_for().sha256)


# ------------------------------------------------------------------------------------------------------------ routes

BATCHES = [tuple(range(100, 109)), tuple(range(109, 113)), tuple(range(113, 120))]      # 27, 12 and 23 example rows
PERMUTATIONS = (None, (0, 3), (7, 3))       # file order, then seeded orders (seed 0 is a seed, not "off")
GLOBAL_BATCH = 8


def example_keys(seed=0):
    """Shuffled rows of BATCHES: collection order is never the training order."""
    keys = np.array([[s, f, o] for s in range(100, 120) for f in range(1 + s % 3) for o in (0, 1) if (s + f + o) % 4])
    return keys[np.random.default_rng(seed).permutation(len(keys))]


def partitions(n):
    return ((n,), (n // 4, n // 4, n // 4, n - 3 * (n // 4)), (0, n - 5, 0, 5), (n - 1, 0, 1, 0))


def routes_for(keys, lengths, permutation, batches=BATCHES):
    layout = vd.canonical_layout(keys, batches, GLOBAL_BATCH, len(lengths), permutation=permutation)
    return layout, [vd.reconstruct_source_route(keys, lengths, layout, rank, routing_for()) for rank in range(len(lengths))]


class RouteTests(unittest.TestCase):
    def test_route_hashes_match_original_little_endian_bytes(self):
        keys, routing = example_keys()[::-1], routing_for()
        assignment = vd.assigned_sources(keys, routing.mixture)
        rows = np.array(sorted((*key, source) for key, source in zip(keys, assignment)), dtype='<i8')
        header = vd.v2._sha(dict(routing.roots(), rows=len(keys))).encode()
        self.assertEqual(vd.global_route_digest(keys, assignment, routing),
                         hashlib.sha256(header + rows.tobytes()).hexdigest())
        for part in (keys, keys[:0]):
            slots = np.arange(len(part))[::-1]
            raw = np.column_stack((slots, part))[::-1].astype('<i8').tobytes()
            self.assertEqual(vd._local_keys_digest(2, part, slots),
                             hashlib.sha256(vd.v2._sha(dict(rank=2)).encode() + raw).hexdigest())

    def test_every_rank_rebuilds_the_true_source_in_both_orders(self):
        mixture, keys = mixture_for(), example_keys()
        draws = {int(s): mixture.assign(int(s)) for s in keys[:, 0]}
        self.assertTrue({d.conditioning_id for d in draws.values()} & set(mixtures.RESERVED_FORMATS))
        self.assertGreater(len({d.index for d in draws.values()}), 2)
        digests, tails = set(), set()
        for lengths in partitions(len(keys)):
            for permutation in PERMUTATIONS:
                with self.subTest(lengths=lengths, permutation=permutation):
                    layout, routes = routes_for(keys, lengths, permutation)
                    first = next(i for i, n in enumerate(lengths) if n)
                    template = draws[int(keys[sum(lengths[:first]), 0])].index
                    local = GLOBAL_BATCH // len(lengths)
                    for rank, route in enumerate(routes):
                        source = [-1] * (len(layout.counts) * local)
                        for g, (destination, slot) in enumerate(zip(layout.destinations, layout.slots)):
                            if destination == rank:
                                source[slot] = draws[int(keys[g, 0])].index
                        self.assertEqual(route.source.tolist(), source)
                        valid = [i < count - rank * local for count in layout.counts for i in range(local)]
                        self.assertEqual(route.valid.tolist(), valid)
                        self.assertEqual(route.template_source, template)
                        self.assertEqual(route.identity, routes[0].identity)
                        self.assertEqual(route.keys_sha256, layout.digest)
                        digests.add(route.global_sha256)
                    self.assertEqual(sum(int(route.valid.sum()) for route in routes), len(keys))
                    self.assertEqual(len(layout.segments), 3)
                    tails = {count for count in layout.counts if count < GLOBAL_BATCH}
        self.assertGreater(len(tails), 1)
        self.assertEqual(len(digests), 1)
        shuffled = example_keys(seed=5)
        self.assertEqual(vd.global_route_digest(shuffled, vd.assigned_sources(shuffled, mixture), routing_for()),
                         digests.pop())

    def test_a_rank_of_padding_only_keeps_its_sentinels_and_the_template_rows_source(self):
        stream = next(s for s in range(100, 120) if mixture_for().assign(s).index == 2)
        for permutation in PERMUTATIONS:
            _, routes = routes_for(np.array([[stream, 0, 0]]), (0, 1, 0, 0), permutation)
            self.assertEqual(routes[0].source.tolist(), [2, -1])
            self.assertEqual(len({r.local_keys_sha256 for r in routes}), len(routes))
            for route in routes[1:]:
                self.assertEqual(route.source.tolist(), [-1, -1])
                self.assertFalse(route.valid.any())
                self.assertEqual(route.template_source, 2)

    def test_standalone_file_order_is_the_one_rank_layout(self):
        keys = example_keys()
        place = {s: (block, row) for block, streams in enumerate(BATCHES) for row, s in enumerate(streams)}
        block, row = np.array([place[int(s)] for s in keys[:, 0]]).T
        order = np.lexsort((keys[:, 2], row, keys[:, 1], block))      # v2_fused.file_pipeline_order's rule
        alone = vd.standalone_source_route(keys, routing_for(), order)
        _, (route,) = routes_for(keys, (len(keys),), None)
        self.assertEqual(alone.source.tolist(), route.source[route.valid].tolist())
        self.assertEqual(alone.identity, route.identity)
        self.assertIsNone(alone.template_source)
        self.assertEqual(vd.standalone_source_route(keys, routing_for()).global_sha256, route.global_sha256)
        store = NS(rows=len(keys), store_id='x', tensors={})
        vd.attach_source_route(store, alone)
        self.assertIs(store.source_route, alone)
        self.assertNotEqual(store.store_id, 'x')
        self.assertEqual(store.tensors, {})
        with self.assertRaisesRegex(ValueError, 'already'):
            vd.attach_source_route(store, alone)
        with self.assertRaises(ValueError):
            vd.attach_source_route(NS(rows=3, store_id='x', tensors={}), alone)
        for bad in (order[:-1], np.zeros_like(order)):
            with self.assertRaisesRegex(ValueError, 'permutation'):
                vd.standalone_source_route(keys, routing_for(), bad)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            vd.standalone_source_route(keys[[0, 0]], routing_for())

    def test_duplicate_missing_and_foreign_rows_refuse(self):
        keys = example_keys()
        n = len(keys)
        for bad in (np.concatenate([keys, keys[:1]]), np.concatenate([keys, [[999, 0, 0]]])):
            for permutation in PERMUTATIONS:
                with self.assertRaises(ValueError):
                    routes_for(bad, (len(bad),), permutation)
        layout, _ = routes_for(keys, (n,), None)
        for rows, lengths in ((keys[:-1], (n - 1,)), (keys, (n - 1,)), (keys[:-1], (n,))):
            with self.assertRaisesRegex(ValueError, 'exactly the row addresses'):
                vd.reconstruct_source_route(rows, lengths, layout, 0, routing_for())
        for slots in (np.zeros_like(layout.slots), layout.slots + 1000, layout.slots - 1):
            with self.assertRaisesRegex(ValueError, 'distinct slots'):
                vd.reconstruct_source_route(keys, (n,), replace(layout, slots=slots), 0, routing_for())

    def test_a_route_is_immutable_and_a_changed_one_refuses(self):
        _, routes = routes_for(example_keys(), (len(example_keys()),), None)
        route = routes[0]
        for array in (route.source, route.valid):
            with self.assertRaises(ValueError):
                array[0] = 0
        with self.assertRaises(FrozenInstanceError):
            route.source = None
        a = int(np.flatnonzero(route.valid)[0])
        b = int(np.flatnonzero(route.valid & (route.source != route.source[a]))[0])
        hole = int(np.flatnonzero(~route.valid)[0])
        shuffled, sentinel = route.source.copy(), route.source.copy()
        shuffled[[a, b]] = shuffled[[b, a]]
        sentinel[[a, hole]] = sentinel[[hole, a]]
        with self.assertRaisesRegex(ValueError, 'digest'):
            replace(route, source=shuffled)
        with self.assertRaisesRegex(ValueError, 'sentinels'):
            replace(route, source=sentinel)
        for change in (dict(template_source=(route.template_source + 1) % 4), dict(calc_sha256='c' * 64),
                       dict(local_keys_sha256='e' * 64), dict(version='other'), dict(sources=1),
                       dict(template_source=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(route, **change)

    def test_ranks_that_disagree_on_the_routing_refuse_before_any_exchange(self):
        runtime = NS(v2_config=NS(order='ordered', distributed_rows=True), rank=0, world_size=2)
        mine = routing_for()
        others = (None, replace(mine, calc_sha256='c' * 64), replace(mine, mixture=replace(mixture_for(), sampling_seed=43)))
        for first, second in [(mine, other) for other in others] + [(None, mine)]:
            store = NS(rows=1, terminal_status=None, tensors={}, bindings={}, store_id='x', device='cpu')
            theirs = None if second is None else second.roots()
            with patch.object(vd.v2, '_torch', return_value=None), \
                    patch.object(vd, 'gather', side_effect=lambda value, _: [value, dict(value, source_routing=theirs)]), \
                    self.assertRaisesRegex(ValueError, 'ranks disagree'):
                vd.distribute_store(store, [[100, 0, 0]], BATCHES, runtime, source_routing=first)
        for mixture, digest in ((None, 'a' * 64), (mixture_for(), 'short'), (mixture_for(), None)):
            with self.assertRaises(ValueError):
                vd.SourceRouting(mixture, digest)


# ----------------------------------------------------------------------------------------------- features and packing

@functools.lru_cache(maxsize=None)
def calc_of(row, salt, empty):
    """The fake calculator's leaves for one row: a function of the row and of its source alone."""
    rng = np.random.default_rng([salt, row])
    half = lambda *shape: rng.standard_normal(shape).astype(np.float16)
    theirs, cell_theirs, desc = half(6, 4, 6, 3), rng.random((6, 4, 6)) < .5, half(12, 4, 7)
    mine, cell_mine = half(6, 4, 6, 2), rng.random((6, 4, 6)) < .5
    everything = empty or row % 7 == 3
    drop_theirs, drop_mine = rng.random((6, 4)) < .5, rng.random(6) < .4
    drop_theirs[0, 0] = drop_mine[0] = True
    if everything:
        drop_theirs[:] = drop_mine[:] = True
    theirs[drop_theirs] = 0; cell_theirs[drop_theirs] = False; desc[6:][drop_theirs] = 0
    mine[:, :, drop_mine] = 0; cell_mine[:, :, drop_mine] = False
    if not everything:      # units whose only nonzero bit is the sign of a zero
        theirs[0, 0, 0, 0] = mine[0, 0, 0, 0] = -0.
    leaves = dict(theirs=theirs, cell_theirs=cell_theirs, move_desc=desc, mine=mine, cell_mine=cell_mine, mon=half(12, 2))
    leaves.update({cm.INDEX_PREFIX + 'own_active': np.int32(rng.integers(6)),
                   cm.INDEX_PREFIX + 'has_own_active': np.bool_(rng.random() < .5)})
    return {S + name: value for name, value in leaves.items()}


def salt_of(commitment):
    return int(commitment[:8], 16)


def fake_chunks(c, x, tables, rung, *, chunk, stats, binding, empty=False, wrap=lambda value: value):
    """``jax_feature_chunks``'s contract, without JAX. A yielded chunk is overwritten before the next one."""
    commitment, layer = binding
    if rung is not None:
        raise AssertionError('a declared run passes no rung')
    declared_binding.check_calculator(tables, layer, commitment, context='fake')
    ids, numbers = np.asarray(c)[:, 0, 0, 0], np.asarray(x)[:, 0, 0, 0]
    if not np.array_equal(ids * .5, numbers):
        raise AssertionError('categorical and numeric rows differ')
    for start in range(0, len(ids), chunk):
        rows = [calc_of(int(i), salt_of(commitment), empty) for i in ids[start:start + chunk]]
        part = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        stats['chunks'] = stats.get('chunks', 0) + 1
        yield start, start + len(rows), {name: wrap(value) for name, value in part.items()}
        for value in part.values():
            value[...] = 1


def bits(value):
    value = np.ascontiguousarray(value)
    return value if value.dtype == np.bool_ else value.view(f'i{value.dtype.itemsize}')


class NumpyArrays:
    """``mc.TorchArrays`` and ``v5_calc_model``'s packing rules in NumPy."""
    def index(self, positions, like):
        return np.asarray(positions)

    def take(self, value, index):
        return value[index]

    def empty(self, rows, like):
        return np.ones((rows, *like.shape[1:]), like.dtype)      # a slot nobody wrote is not zero

    def put(self, target, index, value):
        target[index] = value

    def repeat(self, row, count):
        return np.broadcast_to(row, (count, *row.shape[1:]))

    def copy(self, value):
        return value.copy()

    def equal(self, value, row):
        return bool((value == row).all())

    def pack_chunk(self, flat):
        rows, blobs = dict(flat), {}
        desc = rows.pop(S + 'move_desc')
        rows[P + 'desc_own'] = desc[:, :6].copy()
        for unit, members in cm.PACKED.items():
            moved = {name: rows.pop(S + name).transpose(perm) for name, perm in members.items()}
            if unit == 'theirs':
                moved['desc_theirs'] = desc[:, 6:]
            axes = 1 + cm.UNIT_AXES[unit]
            live = np.any([(bits(v) != 0).reshape(*v.shape[:axes], -1).any(-1) for v in moved.values()], axis=0)
            rank = np.cumsum(live.reshape(len(live), -1), axis=1).reshape(live.shape) - 1
            rows[f'{P}{unit}.rank'] = np.where(live, rank, -1).astype(np.int8)
            rows[f'{P}{unit}.count'] = live.reshape(len(live), -1).sum(1).astype(np.int64)
            blobs.update({f'{unit}.{name}': value[live] for name, value in moved.items()})
        return rows, blobs

    def pack_store(self, rows, parts):
        rows = dict(rows)
        for unit in cm.PACKED:
            count = rows.pop(f'{P}{unit}.count')
            rows[f'{P}{unit}.base'] = np.cumsum(count) - count
        return rows, {name: np.concatenate([*v, np.zeros((1, *v[0].shape[1:]), v[0].dtype)]) for name, v in parts.items()}


def numpy_unpack(batch, blobs):
    batch = dict(batch)
    for unit, members in cm.PACKED.items():
        rank, base = batch.pop(f'{P}{unit}.rank').astype(np.int64), batch.pop(f'{P}{unit}.base')
        index = np.where(rank >= 0, base.reshape(-1, *(1,) * (rank.ndim - 1)) + rank, -1)       # -1: the zero unit
        for name, perm in members.items():
            batch[S + name] = blobs[f'{unit}.{name}'][index].transpose(np.argsort(perm))
        if unit == 'theirs':
            batch[S + 'move_desc'] = np.concatenate([batch.pop(P + 'desc_own'), blobs['theirs.desc_theirs'][index]], 1)
    return batch


class PackingTests(unittest.TestCase):
    """The windowed builder and packer against one-row-at-a-time expectations."""
    ops = NumpyArrays()
    wrap = staticmethod(lambda value: value)
    unpack = staticmethod(numpy_unpack)

    def store(self, rank=1, permutation=None, keys=None, lengths=None):
        """One rank's exchanged store: a slot's id is its row's global index + 1, a padding slot's the template row's."""
        keys = example_keys() if keys is None else keys
        lengths = (0, len(keys) - 5, 0, 5) if lengths is None else lengths
        layout, routes = routes_for(keys, lengths, permutation)
        ids = np.ones(routes[rank].rows, np.int64)      # the first nonempty rank's first row is global row 0
        mine = np.flatnonzero(layout.destinations == rank)
        ids[layout.slots[mine]] = mine + 1
        weights = routes[rank].valid.astype(np.float32)
        weights[np.flatnonzero(routes[rank].valid)[:2]] = 0      # real rows that train nothing
        c = np.broadcast_to(ids[:, None, None, None], (len(ids), 1, 2, 3)).copy()
        return NS(rows=len(ids), ids=ids, distributed_layout=layout, source_route=routes[rank],
                  local_keys_sha256=vd._local_keys_digest(rank, keys[mine], layout.slots[mine]),
                  tensors=dict(categorical_ids=self.wrap(c), numeric_features=self.wrap(c.astype(np.float32) * .5),
                               training_weights=self.wrap(weights)))

    def expected(self, store, empty=False):
        route = store.source_route
        commitments = [member.commitment for member in bundle_for().members]
        rows = [calc_of(int(i), salt_of(commitments[route.template_source if s < 0 else s]), empty)
                for i, s in zip(store.ids, route.source)]
        return {name: np.stack([row[name] for row in rows]) for name in rows[0]}

    def add(self, store, *, empty=False, **options):
        calculator = functools.partial(fake_chunks, empty=empty, wrap=self.wrap)
        mc.add_mixture_calc_features(store, bundle_for(), chunk_fn=calculator, arrays=self.ops, **options)
        return store

    def assert_bitwise(self, found, expected):
        found = {name: np.asarray(value) for name, value in found.items() if name.startswith(S)}
        self.assertEqual(set(found), set(expected))
        for name, value in expected.items():
            self.assertEqual((found[name].dtype, found[name].shape), (value.dtype, value.shape), name)
            self.assertTrue(np.array_equal(bits(found[name]), bits(value)), name)

    def assert_packed(self, store, expected):
        """Every gathered minibatch of a packed store is the dense rows, bit for bit."""
        n = store.rows
        rng = np.random.default_rng(1)
        for index in (np.arange(n), np.arange(n)[::-1].copy(), rng.integers(0, n, 3 * n), np.array([n - 1] * 3 + [0])):
            taken = self.ops.index(index, store.tensors['categorical_ids'])
            batch = {name: self.ops.take(value, taken) for name, value in store.tensors.items()}
            self.assert_bitwise(self.unpack(batch, store.v5_calc_packed), {k: v[index] for k, v in expected.items()})

    def test_dense_and_packed_stores_are_bitwise_each_rows_own_calculator(self):
        for permutation in PERMUTATIONS:
            for rank in range(4):
                expected = self.expected(self.store(rank, permutation))
                for window, chunk in ((1, 1), (3, 2), (8, 64), (1000, 3), (1000, 64)):
                    with self.subTest(permutation=permutation, rank=rank, window=window, chunk=chunk):
                        options = dict(window=window, chunk=chunk)
                        self.assert_bitwise(self.add(self.store(rank, permutation), packed=False, **options).tensors,
                                            expected)
                        self.assert_packed(self.add(self.store(rank, permutation), **options), expected)

    def test_packed_addresses_follow_slot_order_and_signed_zero_units_stay(self):
        store = self.store()
        expected = self.expected(store)
        self.add(store, window=3, chunk=2)
        for unit, (values, shape) in dict(
                theirs=([expected[S + 'theirs'], expected[S + 'cell_theirs'], expected[S + 'move_desc'][:, 6:]], (6, 4)),
                mine=([np.moveaxis(expected[S + 'mine'], 3, 1), np.moveaxis(expected[S + 'cell_mine'], 3, 1)], (6,))).items():
            live = np.any([(bits(v) != 0).reshape(store.rows, *shape, -1).any(-1) for v in values], axis=0)
            flat = live.reshape(store.rows, -1)
            base, rank = (np.asarray(store.tensors[f'{P}{unit}.{name}']) for name in ('base', 'rank'))
            self.assertEqual(base.dtype, np.int64)
            self.assertEqual(base.tolist(), [int(flat[:r].sum()) for r in range(store.rows)])
            self.assertEqual(rank.tolist(), np.where(live, (np.cumsum(flat, 1) - 1).reshape(live.shape), -1).tolist())
            self.assertEqual(store.v5_calc_packed[f'{unit}.{unit}'].shape[0], int(flat.sum()) + 1)
        negative = (expected[S + 'theirs'][:, 0, 0] == 0).all((1, 2)) & np.signbit(expected[S + 'theirs'][:, 0, 0, 0, 0])
        self.assertTrue(negative.any())
        rank = np.asarray(store.tensors[P + 'theirs.rank'])
        self.assertTrue((rank[negative, 0, 0] == 0).all())

    def test_a_store_without_any_live_unit_packs_to_the_zero_unit(self):
        store = self.store()
        self.add(store, window=3, chunk=2, empty=True)
        self.assertEqual({value.shape[0] for value in store.v5_calc_packed.values()}, {1})
        self.assert_packed(store, self.expected(store, empty=True))

    def test_padding_uses_the_template_rows_source_and_zero_weight_rows_their_own(self):
        stream = next(s for s in range(100, 120) if mixture_for().assign(s).index == 2)
        commitment = bundle_for().members[2].commitment
        store = self.store(rank=3, keys=np.array([[stream, 0, 0]]), lengths=(0, 1, 0, 0))
        self.assertFalse(store.source_route.valid.any())
        self.add(store, packed=False)
        want = calc_of(1, salt_of(commitment), False)
        self.assert_bitwise(store.tensors, {name: np.stack([value] * store.rows) for name, value in want.items()})
        store = self.store()
        weights = np.asarray(store.tensors['training_weights'])
        silent = np.flatnonzero(store.source_route.valid & (weights == 0))
        self.assertEqual(len(silent), 2)
        self.add(store, packed=False)
        for slot in silent:
            member = bundle_for().members[store.source_route.source[slot]]
            want = calc_of(int(store.ids[slot]), salt_of(member.commitment), False)[S + 'mon']
            self.assertTrue(np.array_equal(np.asarray(store.tensors[S + 'mon'])[slot], want))

    def test_intact_route_from_another_permutation_refuses(self):
        store = self.store(permutation=(0, 3))
        other = self.store(permutation=(7, 3))
        self.assertEqual(store.rows, other.rows)
        self.assertEqual(store.source_route.global_sha256, other.source_route.global_sha256)
        self.assertNotEqual(store.distributed_layout.digest, other.source_route.keys_sha256)
        store.source_route = other.source_route
        with self.assertRaisesRegex(mc.MixtureCalcError, 'row order'):
            self.add(store)

    def test_wrong_routes_padding_and_chunks_refuse(self):
        route = self.store().source_route

        def foreign(key):      # an intact route of another mixture or bundle, for the same rows
            identity = dict(route.identity, **{key: 'd' * 64})
            return replace(route, **{key: 'd' * 64}, local_sha256=vd._local_route_digest(
                route.source, route.valid, route.template_source, route.sources, identity, route.local_keys_sha256))
        for name, bad, message in (('none', None, 'checked source route'),
                                   ('mixture', foreign('mixture_sha256'), 'another mixture'),
                                   ('calculators', foreign('calc_sha256'), 'another mixture'),
                                   ('rows', vd.standalone_source_route(example_keys(), routing_for()), 'exactly')):
            store = self.store()
            store.source_route = bad
            with self.subTest(route=name), self.assertRaisesRegex(mc.MixtureCalcError, message):
                self.add(store)
        store = self.store(rank=3)
        hole = int(np.flatnonzero(~store.source_route.valid)[-1])
        store.tensors['categorical_ids'][hole] += 1
        store.tensors['numeric_features'][hole] += .5
        with self.assertRaisesRegex(mc.MixtureCalcError, 'template'):
            self.add(store)
        store = self.add(self.store())
        with self.assertRaisesRegex(mc.MixtureCalcError, 'already'):
            self.add(store)

        def short(*args, **kwargs):
            yield from list(fake_chunks(*args, **dict(kwargs, chunk=1), wrap=self.wrap))[:-1]
        with self.assertRaisesRegex(mc.MixtureCalcError, 'every row'):
            mc.add_mixture_calc_features(self.store(), bundle_for(), chunk_fn=short, arrays=self.ops)
        for options in (dict(window=0), dict(chunk=0), dict(window=True)):
            with self.assertRaisesRegex(mc.MixtureCalcError, 'positive'):
                self.add(self.store(), **options)
        for windows in ([], [(1, 2, {})]):
            with self.assertRaisesRegex(mc.MixtureCalcError, 'windows'):
                mc.pack_mixture_calc_store(windows, 2, arrays=self.ops)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TorchPackingTests(PackingTests):
    """The same expectations with the production tensor operations, ``pack_store`` and ``unpack_batch``."""
    ops = mc.TorchArrays()
    unpack = staticmethod(cm.unpack_batch)

    @staticmethod
    def wrap(value):
        import torch
        return torch.as_tensor(value)


def _swap_rank_routes(rank, rendezvous):
    import torch.distributed as dist
    import test_v2_distributed as distributed

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        model, loss, train, full, keys, batches = distributed.example()
        selected = np.arange(rank, full.rows, 2)
        local = vd.v2.row_store({**{k: t[selected] for k, t in full.tensors.items()}, **full.bindings,
                                 'terminal_status': tuple(full.terminal_status[i] for i in selected)},
                                model, loss, store_id='fixed')
        runtime = NS(v2_config=NS(order='ordered', distributed_rows=True), rank=rank, world_size=2,
                     train_config=train, model_config=model, loss_config=loss, process_group=dist.group.WORLD,
                     device=local.device, mixture_bundle=bundle_for())
        store = vd.distribute_store(local, keys[selected], batches, runtime, source_routing=routing_for())
        routes = vd.gather(store.source_route, runtime)
        if rank == 1:
            check = unittest.TestCase()
            check.assertIs(mc.bind_mixture_calc(store, runtime.mixture_bundle), store.source_route)
            check.assertEqual(routes[0].rows, store.rows)
            check.assertEqual(routes[0].identity, routes[1].identity)
            check.assertNotEqual(routes[0].local_keys_sha256, store.local_keys_sha256)
            store.source_route = routes[0].check()
            with check.assertRaisesRegex(mc.MixtureCalcError, 'rank-local'):
                mc.add_mixture_calc_features(store, runtime.mixture_bundle)
            with check.assertRaisesRegex(ValueError, 'rank-local'):
                vd.v2.Trainer._bind(NS(runtime=runtime), store, None)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class DistributeStoreTests(unittest.TestCase):
    def test_intact_route_from_another_rank_refused_by_features_and_trainer(self):
        from _bounded_spawn import spawn_bounded
        with TemporaryDirectory() as directory:
            spawn_bounded(self, _swap_rank_routes, args=((Path(directory) / 'rendezvous').as_uri(),),
                          nprocs=2, describe='cross-rank source route swap')

    def test_routing_adds_a_route_and_an_identity_but_no_column(self):
        import test_v2_distributed as distributed
        results = []
        for routing in (None, routing_for()):
            model, loss, train, store, keys, batches = distributed.example()
            store.tensors['training_weights'][3] = 0.
            runtime = NS(v2_config=NS(order='ordered', distributed_rows=True), rank=0, world_size=1, train_config=train,
                         model_config=model, loss_config=loss, process_group=None)
            results.append(vd.distribute_store(store, keys, batches, runtime, source_routing=routing))
        plain, routed = results
        self.assertFalse(hasattr(plain, 'source_route'))
        self.assertEqual(set(plain.tensors), set(routed.tensors))
        self.assertNotEqual(plain.store_id, routed.store_id)
        layout, route = routed.distributed_layout, routed.source_route
        self.assertEqual(route.source[layout.slots].tolist(), [mixture_for().assign(int(s)).index for s in keys[:, 0]])
        self.assertEqual(int(route.valid.sum()), len(keys))
        slot = int(layout.slots[3])
        self.assertEqual(float(routed.tensors['training_weights'][slot]), 0.)
        self.assertTrue(route.valid[slot])


# ------------------------------------------------------------------------------------------------- declaration, bundle

def edited(value, path, new):
    value = copy.deepcopy(value)
    target = value
    for key in path[:-1]:
        target = target[key]
    if new is KeyError:
        del target[path[-1]]
    else:
        target[path[-1]] = new
    return value


class DeclarationTests(unittest.TestCase):
    def document(self, layers=None, mixture=None):
        layers = {name: layer for name, (_, layer) in calculators().items()} if layers is None else layers
        return mc.calc_document(mixture or mixture_for(), layers, mechanics_revision=REVISION)

    def check(self, document):
        return mc.check_calc_document(document, mixture_for(), mechanics_revision=REVISION)

    def test_locked_values_are_this_sources(self):
        from pokezero import set_posterior_tables
        self.assertEqual((mc.LAYER_VERSION, mc.CALC_VERSION, mc.HIDDEN, mc.LANES),
                         (cm.VERSION, v5.VERSION, cm.HIDDEN, vcl.LANES))
        self.assertEqual(dict(mc.RUNG), cm.RUNG_DEFAULT)
        self.assertEqual(dict(mc.CLASS_CAPACITY), set_posterior_tables.DECLARED)

    def test_document_holds_the_shared_layer_and_every_member(self):
        document = self.document()
        self.assertEqual(self.check(document), document)
        self.assertEqual(document['schema'], 'pokezero.mixture_calc.v1')
        self.assertEqual([m['format_id'] for m in document['formats']], ['f0', 'f1', 'f2', 'f3'])
        self.assertEqual(set(document['shared']['calc']), {'version', 'rung', 'normalisation_sha256'})
        for member in document['formats']:
            self.assertEqual(member['commitment'], declared_binding.calculator_commitment(member['layer']))
            layer = edited(member['layer'], ('calc',), document['shared']['calc'])
            self.assertEqual(layer, document['shared'])
        layers = {name: layer for name, (_, layer) in reversed(list(calculators().items()))}
        self.assertEqual(self.document(layers), document)      # the mixture gives the order, not the caller

    def test_every_other_layer_refuses(self):
        rung, k1 = ('calc', 'rung'), ('calc', 'k1')
        cases = [((*k1, 'law'), None), ((*k1, 'law'), KeyError), ((*k1, 'law'), 2), ((*k1, 'law'), 3.),
                 ((*k1, 'law_sha256'), 'c' * 64), ((*k1, 'held_column'), KeyError), ((*k1, 'held_column'), 1),
                 ((*k1, 'sha256'), 'c' * 64), ((*k1, 'source_hash'), 'c' * 16), ((*k1, 'extra'), 1), (k1, None),
                 ((*k1, 'declared', 'Cd'), 7), ((*k1, 'declared', 'Ca'), 7), ((*k1, 'declared', 'Cs'), 5),
                 ((*k1, 'declared', 'pool'), 15), ((*rung, 'M'), 12), ((*rung, 'M'), 10.), ((*rung, 'R'), 3),
                 ((*rung, 'E'), 1), ((*rung, 'ko3_scope'), 'active'), ((*rung, 'setup'), 'off'),
                 ((*rung, 'approximations'), ['x']), (('calc', 'version'), 'pokezero.v5_calc.1'),
                 (('calc', 'normalisation_sha256'), 'c' * 64), (('calc', 'tables_sha256'), None),
                 (('calc', 'source', 'showdown'), 'f' * 40), (('version',), 'pokezero.v5_calc_model.2'),
                 (('hidden',), 128), (('hidden',), 64.), (('slot_maps',), True), (('slot_maps',), 0), (('map_rank',), 8),
                 (('blocks',), []), (('width',), WIDTH + 1), (('width',), 0), (('extra',), 1)]
        layers = {name: layer for name, (_, layer) in calculators().items()}
        for path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                self.document(dict(layers, f1=edited(layers['f1'], path, value)))
        for bad in ({k: v for k, v in layers.items() if k != 'f1'}, dict(layers, f9=layers['f1']),
                    dict(layers, f1=layers['f2'], f2=layers['f1'])):
            with self.assertRaises(ValueError):
                self.document(bad)
        with self.assertRaisesRegex(mc.MixtureCalcError, '1813'):
            self.document(mixture=replace(mixture_for(), category_vocab_size=917))
        with self.assertRaises(ValueError):
            mc.calc_document(mixture_for(), layers, mechanics_revision=None)

    def test_every_other_document_refuses(self):
        document = self.document()
        members = document['formats']
        for bad in (dict(document, formats=members[::-1]), dict(document, formats=members[:3]),
                    dict(document, formats=[members[0], members[0], *members[2:]]), dict(document, formats=[*members, members[0]]),
                    dict(document, schema='pokezero.mixture_v5_calc.v2'), dict(document, extra=1),
                    {k: v for k, v in document.items() if k != 'shared'}, None,
                    edited(document, ('shared', 'width'), WIDTH + 1), edited(document, ('shared', 'calc', 'rung', 'M'), 12),
                    edited(document, ('formats', 1, 'commitment'), members[0]['commitment']),
                    edited(document, ('formats', 1, 'set_source'), PINS[0]), edited(document, ('formats', 1, 'extra'), 1),
                    edited(document, ('formats', 1, 'layer', 'calc', 'tables_sha256'), 'c' * 64)):
            with self.subTest(bad=str(bad)[:60]), self.assertRaises(mc.MixtureCalcError):
                self.check(bad)


class BundleTests(unittest.TestCase):
    def admit(self, found, **options):
        return mc.admit_bundle(mixture_for(), found, mechanics_revision=REVISION, **options)

    def test_bundle_is_content_bound_and_immutable(self):
        found = calculators()
        bundle = self.admit(found)
        digest = bundle.sha256
        self.assertEqual(self.admit(calculators(), expected_sha256=digest).sha256, digest)
        self.assertEqual(digest, mc._sha(mc.check_calc_document(bundle.declaration, mixture_for(), mechanics_revision=REVISION)))
        self.assertEqual(list(bundle.by_format), ['f0', 'f1', 'f2', 'f3'])
        member = bundle.by_format['f1']
        found['f1'][0]['rung.M'][0] = 5          # the caller's arrays and every container handed out are copies
        bundle.declaration['formats'].clear()
        member.layer['width'] = 1
        member.tables.clear()
        member.check(context='test')
        self.assertEqual(bundle.sha256, digest)
        with self.assertRaises(ValueError):
            member.tables['rung.M'][0] = 5
        with self.assertRaises(TypeError):
            bundle.by_format['f1'] = member
        with self.assertRaises(FrozenInstanceError):
            bundle.members = ()
        with self.assertRaisesRegex(mc.MixtureCalcError, 'the run declares'):
            self.admit(calculators(), expected_sha256='c' * 64)

    def test_other_tables_refuse(self):
        found = calculators()
        with self.assertRaises(declared_binding.DeclaredBindingError):
            self.admit(dict(found, f1=(found['f2'][0], found['f1'][1])))
        for shapes in (dict(cl_species=(917,)), dict(var_exists=(2, 65)), dict(def_valid=(2, 7)), dict(atk_valid=(2, 15, 6)),
                       dict(atk_valid=(2, 14, 7)), dict(spe_valid=(2, 5))):
            tables = tables_for(1, **shapes)
            with self.subTest(shapes=shapes), self.assertRaisesRegex(mc.MixtureCalcError, 'shape'):
                self.admit(dict(found, f1=(tables, layer_for(tables, PINS[1]))))
        with self.assertRaises(mc.MixtureCalcError):
            self.admit({name: layer for name, (_, layer) in found.items()})


class ActorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.learned = {name: rng.standard_normal(shape).astype(np.float32)
                        for name, shape in cm.parameter_shapes(WIDTH).items()}
        self.weights = dict(self.learned, **{'category_embedding.weight': np.ones((3, WIDTH), np.float32)})

    def test_binding_adds_exactly_the_targets_tables(self):
        model, learned = mc.split_unbound_archive(self.weights, WIDTH)
        self.assertEqual((set(model), set(learned)), ({'category_embedding.weight'}, set(self.learned)))
        for member in bundle_for().members:
            rest, layer, tables = cm.split_archive(mc.bind_actor(self.weights, member))
            self.assertEqual(set(rest), set(model))
            for name, value in self.learned.items():
                self.assertTrue(np.array_equal(layer[name], value))
            declared_binding.check_calculator(tables, member.layer, member.commitment, context='bound actor')
        self.assertEqual(set(self.weights), set(self.learned) | set(model))

    def test_bad_weights_and_targets_refuse(self):
        member, other = bundle_for().members[:2]
        name = next(iter(self.learned))
        for bad in (mc.bind_actor(self.weights, member), {k: v for k, v in self.weights.items() if k != name},
                    dict(self.weights, **{cm.PARAM_PREFIX + 'other.w1': self.learned[name]}),
                    dict(self.weights, **{name: self.learned[name].astype(np.float64)}),
                    dict(self.weights, **{name: self.learned[name][:-1]}),
                    dict(self.weights, **{name: np.full_like(self.learned[name], np.nan)})):
            with self.assertRaises(mc.MixtureCalcError):
                mc.bind_actor(bad, member)
        with self.assertRaises(mc.MixtureCalcError):
            mc.bind_actor(self.weights, bundle_for())
        with self.assertRaises(declared_binding.DeclaredBindingError):
            mc.bind_actor(self.weights, replace(member, arrays=other.arrays))


if __name__ == '__main__':
    unittest.main()
