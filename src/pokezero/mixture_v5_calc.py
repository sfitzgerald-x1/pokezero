"""The v5 calculator of a set-source mixture: one learned layer, one set of calculator tables per format.

- ``calc_document`` / ``check_calc_document``: the run's declaration C (``SCHEMA``). ``shared`` is the layer declaration
  (``v5_calc_model.declaration``) without what a set source determines (``calc.k1``, ``calc.tables_sha256``,
  ``calc.source``) and is the same for every member. Each member, in the mixture's format order, carries its complete
  layer declaration and its commitment (``declared_binding.calculator_commitment``).
- ``MixtureCalcBundle``: C, its canonical digest H(C) and every member's committed tables.
- ``build_mixture_calc_features`` / ``pack_mixture_calc_store``: the learner's features. Every row is computed by its own
  source's calculator, chosen by the store's checked ``source_route`` and never by the observation's format token.
- ``split_unbound_archive`` / ``bind_actor``: a mixture's archive carries the learned blocks without tables; an actor
  gets the tables of the one admitted member it plays.

JAX and Torch are imported only by the array operations and the calculator (``v5_calc_model``).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from . import declared_binding, set_source_mixture as mixtures, v5_calc_model as cm

SCHEMA = 'pokezero.mixture_calc.v1'
LAW = 3
VOCAB_SIZE = 1813
LAYER_VERSION = 'pokezero.v5_calc_model.1'
CALC_VERSION = 'pokezero.v5_calc.2'
HIDDEN = 64
RUNG = MappingProxyType(dict(M=10, R=2, E=None, ko3_scope='all', setup='ko12', approximations=()))
LANES = 64
CLASS_CAPACITY = MappingProxyType(dict(Cd=6, Ca=6, Cs=4, pool=14))
MEMBER_CALC_KEYS = ('k1', 'tables_sha256', 'source')     # what a set source determines; everything else is shared
LAYER_KEYS = ('version', 'calc', 'width', 'hidden', 'slot_maps', 'map_rank', 'blocks')
CALC_KEYS = ('version', 'rung', 'normalisation_sha256', *MEMBER_CALC_KEYS)
K1_KEYS = ('sha256', 'prior_sha256', 'source_hash', 'declared', 'law', 'law_sha256', 'held_column')
MEMBER_KEYS = ('format_id', 'set_source', 'layer', 'commitment')
WINDOW = 32_768
CHUNK = 4_096


class MixtureCalcError(ValueError):
    """Every refusal made by this module itself."""


def _json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise MixtureCalcError(f'mixture calculator: not a canonical JSON value ({error})') from None


def _sha(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _same(value: Any, expected: Any) -> bool:
    """Equality of canonical JSON: True is not 1, and 10.0 is not 10."""
    return _json(value) == _json(expected)


def _keys(value: Any, keys: tuple, what: str) -> dict:
    if type(value) is not dict or set(value) != set(keys):
        raise MixtureCalcError(f'{what} has exactly the keys {sorted(keys)}')
    return value


# ----------------------------------------------------------------------------------------------------- the declaration

def check_layer(layer: Any, item: mixtures.MixtureFormat, *, mechanics_revision: Any, context: str) -> dict:
    """A fresh copy of one member's layer declaration: this source's layer at the locked rung and sizes, built under law 3
    from exactly the member's set source on the run's mechanics."""
    from . import v5_calc as v5
    layer = _keys(json.loads(_json(layer)), LAYER_KEYS, f'{context}: the layer declaration')
    calc = _keys(layer['calc'], CALC_KEYS, f'{context}: the calculator declaration')
    if not _same([layer['version'], calc['version']], [LAYER_VERSION, CALC_VERSION]):
        raise MixtureCalcError(f'{context}: needs {LAYER_VERSION} on {CALC_VERSION}')
    if not _same([layer['hidden'], layer['slot_maps'], layer['map_rank']], [HIDDEN, False, None]):
        raise MixtureCalcError(f'{context}: needs hidden={HIDDEN}, slot_maps=false, map_rank=null')
    if type(layer['width']) is not int or layer['width'] <= 0:
        raise MixtureCalcError(f'{context}: needs a positive layer width')
    if not _same(calc['rung'], dict(RUNG)):
        raise MixtureCalcError(f'{context}: the calculator rung is not the locked one {dict(RUNG)}')
    if not mixtures._hex64(calc['tables_sha256']):
        raise MixtureCalcError(f'{context}: needs its tables_sha256')
    k1 = calc['k1']
    if type(k1) is not dict or type(k1.get('law')) is not int or k1['law'] != LAW:
        raise MixtureCalcError(f'{context}: the calculator must be built under set-posterior law {LAW}')
    _keys(k1, K1_KEYS, f'{context}: the K1 entry')
    _keys(calc['source'], ('showdown',), f'{context}: the calculator source')
    if not _same(k1['declared'], dict(CLASS_CAPACITY)):
        raise MixtureCalcError(f'{context}: the K1 class capacity is not {dict(CLASS_CAPACITY)}')
    if type(k1['held_column']) is not int or k1['held_column'] != v5.HELD_ITEM_COLUMN:
        raise MixtureCalcError(f'{context}: the held-item column is not {v5.HELD_ITEM_COLUMN}')
    cm.check_declaration(layer)
    declared_binding.check_calculator_inputs(layer, set_posterior_law=LAW, set_source=item.set_source,
                                             mechanics_revision=mechanics_revision, context=context)
    return layer


def shared_declaration(layer: Mapping) -> dict:
    """The part of a layer declaration every member of a mixture has in common."""
    return dict(layer, calc={key: value for key, value in layer['calc'].items() if key not in MEMBER_CALC_KEYS})


def _check_mixture(mixture: Any) -> mixtures.SetSourceMixture:
    if type(mixture) is not mixtures.SetSourceMixture:
        raise MixtureCalcError('mixture calculator: a typed set-source mixture required')
    if mixture.category_vocab_size != VOCAB_SIZE:
        raise MixtureCalcError(f'mixture calculator: needs the shared vocabulary of {VOCAB_SIZE} rows, not '
                               f'{mixture.category_vocab_size}')
    return mixture


def calc_document(mixture: Any, layers: Mapping[str, Any], *, mechanics_revision: Any) -> dict:
    """C for ``layers`` (format id -> layer declaration): exactly the mixture's formats, in its order."""
    _check_mixture(mixture)
    declared = [item.format_id for item in mixture.formats]
    if not isinstance(layers, Mapping) or set(layers) != set(declared):
        raise MixtureCalcError('mixture calculator: needs one layer declaration for exactly every declared format')
    members, shared = [], None
    for item in mixture.formats:
        context = f'mixture calculator: format {item.format_id!r}'
        layer = check_layer(layers[item.format_id], item, mechanics_revision=mechanics_revision, context=context)
        common = shared_declaration(layer)
        if shared is not None and not _same(common, shared):
            raise MixtureCalcError(f'{context}: its shared declaration differs from the other members\'')
        shared = common
        members.append(dict(format_id=item.format_id, set_source=item.set_source, layer=layer,
                            commitment=declared_binding.calculator_commitment(layer)))
    from .mixture_layers import fields
    return dict(schema=SCHEMA, shared=json.loads(_json(shared)), formats=members,
                set_source_mixture_sha256=mixture.sha256, mechanics_revision=mechanics_revision,
                set_posterior_law_sha256=fields(mixture, mechanics_revision, LAW)['set_posterior_law_sha256'],
                category_vocabulary_binding=mixture.category_vocabulary_binding,
                category_vocab_size=mixture.category_vocab_size, label_vocabulary_sha256=mixture.label_vocabulary_sha256)


def check_calc_document(document: Any, mixture: Any, *, mechanics_revision: Any) -> dict:
    """A fresh copy of a recorded C, after rebuilding it from its members' layers and finding exactly the same document."""
    _check_mixture(mixture)
    document = _keys(json.loads(_json(document)), (
        'schema', 'shared', 'formats', 'set_source_mixture_sha256', 'mechanics_revision',
        'set_posterior_law_sha256', 'category_vocabulary_binding', 'category_vocab_size',
        'label_vocabulary_sha256'), 'mixture calculator: the declaration')
    if document['schema'] != SCHEMA:
        raise MixtureCalcError(f'mixture calculator: schema {SCHEMA} required')
    members = document['formats']
    if type(members) is not list:
        raise MixtureCalcError('mixture calculator: members is a list')
    for member in members:
        _keys(member, MEMBER_KEYS, 'mixture calculator: a member')
    if not _same([[m['format_id'], m['set_source']] for m in members],
                 [[item.format_id, item.set_source] for item in mixture.formats]):
        raise MixtureCalcError('mixture calculator: the members are not the mixture\'s formats, each once, in its order')
    expected = calc_document(mixture, {m['format_id']: m['layer'] for m in members}, mechanics_revision=mechanics_revision)
    if not _same(document, expected):
        raise MixtureCalcError('mixture calculator: the shared declaration or a commitment is not the members\' own')
    return expected


# ------------------------------------------------------------------------------------------------------------ the bundle

def _check_table_shapes(tables: Mapping, *, context: str) -> None:
    """The table axes the declaration locks but cannot show: vocabulary rows, posterior lanes, class capacity, rung."""
    capacity = CLASS_CAPACITY
    axes = {'cl_species': (VOCAB_SIZE,), 'var_exists': (None, LANES), 'def_valid': (None, capacity['Cd']),
            'atk_valid': (None, capacity['pool'], capacity['Ca']), 'spe_valid': (None, capacity['Cs'])}
    expected = {cm.CLASS_PREFIX + name: shape for name, shape in axes.items()}
    from . import v5_calc
    expected.update({'rung.M': (RUNG['M'],), 'rung.R': (RUNG['R'],),
                     v5_calc.LAW_HELD_KEY: (v5_calc.HELD_ITEM_COLUMN + 1,)})
    for name, shape in expected.items():
        found = tuple(getattr(tables.get(name), 'shape', ()))
        if len(found) != len(shape) or any(want is not None and want != size for want, size in zip(shape, found)):
            raise MixtureCalcError(f'{context}: table {name!r} has shape {found}, not {shape}')


def _read_only(value: Any) -> np.ndarray:
    copy = np.array(value, order='C')
    copy.setflags(write=False)
    return copy.view()


@dataclass(frozen=True, eq=False)
class MixtureCalcMember:
    """One format's admitted calculator. ``admit_bundle`` makes them; ``layer`` and ``tables`` hand out fresh containers."""
    format_id: str
    set_source: str
    commitment: str
    layer_json: str
    arrays: Mapping[str, np.ndarray]      # read-only copies

    @property
    def layer(self) -> dict:
        return json.loads(self.layer_json)

    @property
    def tables(self) -> dict:
        return dict(self.arrays)

    def check(self, *, context: str) -> None:
        declared_binding.check_calculator(self.tables, self.layer, self.commitment, context=context)


@dataclass(frozen=True, eq=False)
class MixtureCalcBundle:
    """A mixture's admitted calculators: C, H(C) and each format's member, in the mixture's order."""
    mixture_sha256: str
    declaration_json: str
    members: tuple[MixtureCalcMember, ...]

    @property
    def declaration(self) -> dict:
        return json.loads(self.declaration_json)

    @property
    def sha256(self) -> str:
        """H(C)."""
        return hashlib.sha256(self.declaration_json.encode()).hexdigest()

    @property
    def by_format(self) -> Mapping[str, MixtureCalcMember]:
        return MappingProxyType({member.format_id: member for member in self.members})


def admit_bundle(mixture: Any, calculators: Mapping[str, tuple], *, mechanics_revision: Any,
                 expected_sha256: str | None = None) -> MixtureCalcBundle:
    """The bundle of ``calculators`` (format id -> (tables, layer declaration)), as compiled by
    ``declared_binding.admit_calculator`` for each format. ``expected_sha256``: the run's own H(C)."""
    if not isinstance(calculators, Mapping) or any(type(value) is not tuple or len(value) != 2
                                                   for value in calculators.values()):
        raise MixtureCalcError('mixture calculator: needs (tables, layer declaration) by format id')
    document = calc_document(mixture, {name: layer for name, (_, layer) in calculators.items()},
                             mechanics_revision=mechanics_revision)
    if expected_sha256 is not None and _sha(document) != expected_sha256:
        raise MixtureCalcError('mixture calculator: the calculators are not the ones the run declares')
    members = []
    for entry in document['formats']:
        context = f"mixture calculator: format {entry['format_id']!r}"
        tables = calculators[entry['format_id']][0]
        if type(tables) is not dict:
            raise MixtureCalcError(f'{context}: tables are a dict of arrays')
        arrays = MappingProxyType({name: _read_only(value) for name, value in tables.items()})
        member = MixtureCalcMember(entry['format_id'], entry['set_source'], entry['commitment'], _json(entry['layer']), arrays)
        member.check(context=context)
        _check_table_shapes(arrays, context=context)
        members.append(member)
    return MixtureCalcBundle(mixture.sha256, _json(document), tuple(members))


# --------------------------------------------------------------------------------------------------------- learner store

class TorchArrays:
    """The tensor operations of the builder and packer. Tests pass a NumPy equivalent."""

    def index(self, positions, like):
        import torch
        return torch.as_tensor(positions, dtype=torch.int64, device=like.device)

    def take(self, value, index):
        return value.index_select(0, index)

    def empty(self, rows, like):
        import torch
        return torch.empty((rows, *like.shape[1:]), dtype=like.dtype, device=like.device)

    def put(self, target, index, value):
        target.index_copy_(0, index, value)

    def repeat(self, row, count):
        return row.expand(count, *row.shape[1:])

    def copy(self, value):
        return value.clone()

    def equal(self, value, row):
        return bool((value == row).all())

    def pack_chunk(self, flat):
        return cm.pack_chunk(flat)

    def pack_store(self, rows, parts):
        return cm.pack_store(rows, parts)


def _check_route(route: Any, bundle: Any, rows: int, layout_keys_sha256: str, local_keys_sha256: str) -> None:
    from .v2_distributed import SourceRoute
    if type(bundle) is not MixtureCalcBundle or type(route) is not SourceRoute:
        raise MixtureCalcError('mixture calculator: an admitted bundle and a checked source route required')
    route.check()
    if route.rows != rows or not rows:
        raise MixtureCalcError('mixture calculator: the source route does not cover exactly the store\'s rows')
    if route.keys_sha256 != layout_keys_sha256:
        raise MixtureCalcError('mixture calculator: source route differs from the store row order')
    if route.local_keys_sha256 != local_keys_sha256:
        raise MixtureCalcError('mixture calculator: source route does not match the rank-local row keys for this store')
    if (route.mixture_sha256, route.calc_sha256, route.sources) != (bundle.mixture_sha256, bundle.sha256, len(bundle.members)):
        raise MixtureCalcError('mixture calculator: the source route was built for another mixture or calculator bundle')


def bind_mixture_calc(store, bundle, *, distributed=False):
    """Validate against the store's own row addresses before feature construction or training."""
    layout = getattr(store, 'distributed_layout', None)
    if layout is None and distributed:
        raise MixtureCalcError('mixture calculator: distributed row layout required')
    keys = layout.digest if layout is not None else getattr(store, 'standalone_keys_sha256', None)
    local_keys = getattr(store, 'local_keys_sha256', None) if layout is not None else keys
    route = getattr(store, 'source_route', None)
    _check_route(route, bundle, store.rows, keys, local_keys)
    return route


def build_mixture_calc_features(store, bundle, *,
                                window=WINDOW, chunk=CHUNK,
                                chunk_fn=None, arrays=None, stats=None):
    """Yield (start, stop, {store key: dense tensor [stop - start, ...]}) over contiguous windows of a row store's slots.

    In each window the rows of one source go together through that source's calculator, and every feature and index leaf
    returns to its row's slot. Padding slots all copy one template row, so its calculator output, from the template's own
    source, is computed once and repeated. At most one dense window is alive here. ``chunk_fn`` has the signature of
    ``v5_calc_model.jax_feature_chunks`` (the default); a chunk it yields is copied before the next is asked for."""
    route = bind_mixture_calc(store, bundle)
    categorical_ids, numeric_features = store.tensors['categorical_ids'], store.tensors['numeric_features']
    rows = store.rows
    if any(type(value) is not int or value <= 0 for value in (window, chunk)):
        raise MixtureCalcError('mixture calculator: positive window and chunk sizes required')
    if int(categorical_ids.shape[0]) != rows or int(numeric_features.shape[0]) != rows:
        raise MixtureCalcError('mixture calculator: one categorical and one numeric observation per row required')
    if chunk_fn is None:
        from functools import partial
        chunk_fn = partial(cm.jax_feature_chunks, dynamic_tables=True)
    return _windows(categorical_ids, numeric_features, route, bundle, rows, window, chunk,
                    chunk_fn, TorchArrays() if arrays is None else arrays,
                    {} if stats is None else stats)


def _windows(c, x, route, bundle, rows, window, chunk, chunk_fn, ops, stats):
    src = route.source
    leaves: dict = {}      # store key -> (dtype, trailing shape): the same for every source and chunk

    def parts(member, index, count):
        done = 0
        for start, stop, part in chunk_fn(ops.take(c, index), ops.take(x, index), member.tables, None, chunk=chunk,
                                          stats=stats, binding=(member.commitment, member.layer)):
            found = {name: (value.dtype, tuple(value.shape[1:])) for name, value in part.items()}
            if not leaves:
                leaves.update(found)
            if (start != done or not start < stop <= count or found != leaves
                    or any(int(value.shape[0]) != stop - start for value in part.values())):
                raise MixtureCalcError(f'mixture calculator: format {member.format_id!r} returned other rows or leaves '
                                       'than asked for')
            yield start, stop, part
            done = stop
        if done != count:
            raise MixtureCalcError(f'mixture calculator: format {member.format_id!r} did not return every row')

    template = None
    padding = np.flatnonzero(src < 0)
    if len(padding):
        first = ops.index(padding[:1], c)
        template_c, template_x = ops.take(c, first), ops.take(x, first)
        for _, _, part in parts(bundle.members[route.template_source], first, 1):
            template = {name: ops.copy(value) for name, value in part.items()}
    for start in range(0, rows, window):
        stop = min(rows, start + window)
        local, flat = src[start:stop], {}

        def scatter(index, part):
            for name, value in part.items():
                if name not in flat:
                    flat[name] = ops.empty(stop - start, value)
                ops.put(flat[name], index, value)

        for i, member in enumerate(bundle.members):
            idx = np.flatnonzero(local == i)
            if len(idx):
                # Transfer the local indices once. Reuse their device slices for
                # every chunk instead of synchronizing on each host index copy.
                positions = ops.index(idx, c)
                for a, b, part in parts(member, positions + start, len(idx)):
                    scatter(positions[a:b], part)
        idx = np.flatnonzero(local < 0)
        if len(idx):
            positions = ops.index(idx, c)
            index = positions + start
            if not ops.equal(ops.take(c, index), template_c) or not ops.equal(ops.take(x, index), template_x):
                raise MixtureCalcError('mixture calculator: a padding slot does not hold the template row')
            scatter(positions, {name: ops.repeat(value, len(idx)) for name, value in template.items()})
        yield start, stop, flat


def pack_mixture_calc_store(windows, rows, *, arrays=None):
    """(per-row tensors, blobs) of a whole store from its dense windows, which must cover ``rows`` slots in order.

    Units are kept per window in slot order and the store is finished once, so each row's blob base counts every earlier
    slot, whatever its source."""
    ops = TorchArrays() if arrays is None else arrays
    out, blob_parts, done = {}, {}, 0
    for start, stop, flat in windows:
        if start != done or not start < stop <= rows:
            raise MixtureCalcError('mixture calculator: windows must cover the store contiguously, in slot order')
        window_rows, window_blobs = ops.pack_chunk(flat)
        for name, value in window_rows.items():
            if name not in out:
                out[name] = ops.empty(rows, value)
            out[name][start:stop] = value
        for name, value in window_blobs.items():
            blob_parts.setdefault(name, []).append(value)
        done = stop
    if done != rows or not rows:
        raise MixtureCalcError('mixture calculator: windows do not cover the store')
    return ops.pack_store(out, blob_parts)


def add_mixture_calc_features(store, bundle, *, packed=True, window=WINDOW, chunk=CHUNK, chunk_fn=None, arrays=None,
                              stats=None):
    """Attach the layer's inputs to a routed row store (in place), packed or dense: bitwise the same batches."""
    ops = TorchArrays() if arrays is None else arrays
    if (getattr(store, 'v5_calc_packed', None) is not None
            or any(name.startswith((cm.STORE_PREFIX, cm.PACK_PREFIX)) for name in store.tensors)):
        raise MixtureCalcError('mixture calculator: the store already carries calculator features')
    windows = build_mixture_calc_features(store, bundle, window=window, chunk=chunk,
                                          chunk_fn=chunk_fn, arrays=ops, stats=stats)
    if packed:
        rows, blobs = pack_mixture_calc_store(windows, store.rows, arrays=ops)
        store.tensors.update(rows)
        store.v5_calc_packed = blobs
        return
    out: dict = {}
    for start, stop, flat in windows:
        for name, value in flat.items():
            if name not in out:
                out[name] = ops.empty(store.rows, value)
            out[name][start:stop] = value
    store.tensors.update(out)


# --------------------------------------------------------------------------------------------------------------- actors

def check_learned_blocks(learned: Mapping[str, Any], width: int) -> dict:
    """The layer's learned blocks, exactly: every parameter of ``width`` and nothing else, finite float32."""
    shapes = cm.parameter_shapes(width)
    if set(learned) != set(shapes):
        raise MixtureCalcError(f'mixture calculator: learned blocks differ from the layer (missing '
                               f'{sorted(set(shapes) - set(learned))[:4]}, unexpected {sorted(set(learned) - set(shapes))[:4]})')
    out = {}
    for name, shape in shapes.items():
        value = np.asarray(learned[name])
        if value.dtype != np.float32 or value.shape != tuple(shape) or not np.isfinite(value).all():
            raise MixtureCalcError(f'mixture calculator: {name} must be finite float32 of shape {tuple(shape)}')
        out[name] = value
    return out


def split_unbound_archive(params: Mapping[str, Any], width: int) -> tuple[dict, dict]:
    """(model params, learned blocks) of a mixture's archive. One that already carries tables is bound to one source, and
    is refused."""
    if any(name.startswith(cm.TABLE_PREFIX) for name in params):
        raise MixtureCalcError('mixture calculator: the archive is already bound to calculator tables')
    learned = {name: value for name, value in params.items() if name.startswith(cm.PARAM_PREFIX)}
    model = {name: value for name, value in params.items() if name not in learned}
    return model, check_learned_blocks(learned, width)


def bind_actor(weights: Mapping[str, Any], admitted_target: MixtureCalcMember) -> dict:
    """One source's actor params: a mixture's unbound ``weights`` with the target's tables, checked again here. The actor's
    declaration and commitment are ``admitted_target.layer`` and ``.commitment``."""
    if type(admitted_target) is not MixtureCalcMember:
        raise MixtureCalcError('mixture calculator: an actor is bound to one admitted member')
    admitted_target.check(context=f'mixture actor: format {admitted_target.format_id!r}')
    model, learned = split_unbound_archive(weights, admitted_target.layer['width'])
    return dict(model, **cm.archive_arrays(admitted_target.tables, learned))


PAYLOAD_KEY = 'mixture_v5_calc_tables'


def admit_member(checkout, shared, model, name, revision, k1, runtime=None):
    """Compile from the same verified source and shared rows in builder, worker and readers."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from . import set_source, v5_worker
    if model.width != 512 or shared.size != VOCAB_SIZE or model.category_vocab_size != shared.size:
        raise MixtureCalcError('incompatible shared calculator model')
    k1 = set_source._plain(k1)
    if not _same(k1['declared'], dict(CLASS_CAPACITY)):
        raise MixtureCalcError('unexpected K1 class capacities')
    for name_key, row in k1['species'].items():
        if (not 0 < len(row['variant_ids']) <= LANES or len(row['pool']) > CLASS_CAPACITY['pool']
                or len(row['def_class']) > CLASS_CAPACITY['Cd'] or len(row['spe_class']) > CLASS_CAPACITY['Cs']
                or any(len(group) > CLASS_CAPACITY['Ca'] for group in row['atk_class'])):
            raise MixtureCalcError(f'{name_key}: K1 calculator capacity exceeded')
    with TemporaryDirectory() as directory:
        if runtime is None:
            path = Path(directory, 'categories.json')
            blob = _json(shared.document()).encode()
            path.write_bytes(blob)
            runtime = dict(category_vocabulary=dict(path=str(path), sha256=hashlib.sha256(blob).hexdigest()),
                           showdown=dict(root=checkout.root, commit=checkout.revision,
                                         compiled_tree_sha256=checkout.compiled_tree_sha256,
                                         node=dict(path=checkout.node_path, sha256=checkout.node_sha256)))
        if not _same(v5_worker._record(runtime['category_vocabulary']), shared.document()):
            raise MixtureCalcError('calculator vocabulary differs')
        tables, layer, _, commitment = declared_binding.admit_calculator(
            runtime, model, k1, set_source=name, mechanics_revision=revision,
            set_posterior_law=LAW, checkout=checkout)
    declared_binding.check_calculator_inputs(layer, set_source=name, mechanics_revision=revision,
                                             set_posterior_law=LAW, context='mixture calculator')
    declared_binding.check_calculator(tables, layer, commitment, context='mixture calculator')
    _check_table_shapes(tables, context='mixture calculator')
    mapped = np.unique(tables[cm.CLASS_PREFIX + 'cl_species'])
    valid = tables[cm.CLASS_PREFIX + 'pool_valid']
    if (not np.array_equal(mapped, np.arange(len(k1['species']) + 1))
            or np.any(tables[cm.CLASS_PREFIX + 'pool_row'][valid] <= 0)
            or np.any(tables[cm.CLASS_PREFIX + 'pool_key'][valid] <= 0)):
        raise MixtureCalcError('calculator dropped a species or a move key')
    return tables, layer


def check_bundle(bundle, mixture, revision, digest):
    if bundle is None and digest is None:
        return
    if (type(bundle) is not MixtureCalcBundle or bundle.mixture_sha256 != mixture.sha256
            or bundle.sha256 != digest or tuple(bundle.by_format) != tuple(i.format_id for i in mixture.formats)):
        raise MixtureCalcError('mixture calculator bundle differs from plan')
    document = check_calc_document(bundle.declaration, mixture, mechanics_revision=revision)
    if bundle.declaration_json != _json(document) or document['shared']['width'] != 512:
        raise MixtureCalcError('noncanonical mixture calculator')
    for item, member in zip(document['formats'], bundle.members, strict=True):
        if (type(member) is not MixtureCalcMember or member.format_id != item['format_id']
                or member.set_source != item['set_source'] or member.commitment != item['commitment']
                or member.layer_json != _json(item['layer'])):
            raise MixtureCalcError('mixture calculator member differs')
        member.check(context='mixture calculator')
        _check_table_shapes(member.arrays, context='mixture calculator')


def checkpoint_bundle(payload, producer):
    from .mixture_layers import calc_fields
    document = calc_fields(producer).get('mixture_calc')
    if cm.TABLES_KEY in payload or (PAYLOAD_KEY in payload) != bool(document):
        raise MixtureCalcError('unexpected or missing mixture calculator tables')
    if document is None:
        return None
    saved = payload[PAYLOAD_KEY]
    if type(saved) is not dict or set(saved) != {m['format_id'] for m in document['formats']}:
        raise MixtureCalcError('checkpoint calculator formats differ')
    pairs = {m['format_id']: (cm.tables_from_payload({cm.TABLES_KEY: saved[m['format_id']]}), m['layer'])
             for m in document['formats']}
    return admit_bundle(producer.set_source_mixture, pairs, mechanics_revision=producer.mechanics_revision,
                        expected_sha256=producer.v5_calc_sha256)
