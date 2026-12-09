"""Model wiring of the damage-calculator input layer (V2 next-run recipe item 3).

The layer is OFF unless a run declares it. Off means no new parameters, no new checkpoint, archive or
metadata keys and no new code path, so existing checkpoints and archives stay bitwise unchanged.

On:
- the Torch model gains ``calc_projection = Linear(K -> width)``, zero-initialized without consuming RNG, so a
  warm start (or a scratch start) is exactly the model without the layer at update 0;
- the learner adds ``calc_projection(features)`` to every token embedding, where ``features`` is
  ``damage_calc.features`` of the row's observation (computed once per round over the row store);
- checkpoints carry ``metadata['damage_calc']`` (the declaration below) and the static tables under the payload
  key ``damage_calc_tables``; actor archives carry the projection, the tables (``calc_table.<name>``) and the
  declaration, so every JAX consumer (collector, live actor, search) evaluates the same layer from the archive.
"""
from __future__ import annotations

import numpy as np

from . import damage_calc as dc

METADATA_KEY = 'damage_calc'
TABLES_KEY = 'damage_calc_tables'
PROJECTION = 'calc_projection'
PARAM_KEYS = ('calc_projection.weight', 'calc_projection.bias')
TABLE_PREFIX = 'calc_table.'
FEATURES = 'calc_features'


def declaration(tables):
    dc.check_tables(tables)
    return dict(version=dc.VERSION, spec_sha256=dc.spec_sha256(), K=dc.K, tables_sha256=dc.tables_sha256(tables))


def check_declaration(value, tables=None):
    """A declared calculator must be exactly this code's v1 contract (and, with tables, those tables)."""
    if type(value) is not dict or set(value) != {'version', 'spec_sha256', 'K', 'tables_sha256'}:
        raise ValueError('damage-calc declaration must be the v1 dict')
    if value['version'] != dc.VERSION or value['spec_sha256'] != dc.spec_sha256() or value['K'] != dc.K:
        raise ValueError('damage-calc declaration names a different calculator contract than this source')
    if tables is not None:
        dc.check_tables(tables)
        if dc.tables_sha256(tables) != value['tables_sha256']:
            raise ValueError('damage-calc tables differ from their declaration')
    return value


def build(runtime_document, model_config):
    """(tables, declaration) from a V2 runtime document's category vocabulary and Showdown dex."""
    from . import v5_worker as worker
    from .dex import load_showdown_dex_cached
    dc.check_layout()
    vocabulary = worker._record(runtime_document['category_vocabulary'])
    dex = load_showdown_dex_cached(runtime_document['showdown']['root'])
    tables, meta = dc.build_tables(vocabulary['tokens'], dex, rows=model_config.category_vocab_size)
    if meta['V'] != model_config.category_vocab_size:
        raise ValueError('damage-calc tables must cover exactly the model category vocabulary')
    return tables, declaration(tables), {k: v for k, v in meta.items() if k != 'text'}


def attach(model):
    """Add a zero ``calc_projection`` to a Torch v5 model (no RNG draw). Returns the module."""
    import torch
    if hasattr(model, PROJECTION):
        raise ValueError('model already carries a damage-calc projection')
    width = model.config.width
    reference = model.numeric_projection.weight
    linear = torch.nn.utils.skip_init(torch.nn.Linear, dc.K, width, device=reference.device, dtype=reference.dtype)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.zero_()
    model.add_module(PROJECTION, linear)
    return linear


def has_projection(model):
    return hasattr(model, PROJECTION)


def tables_to_torch(tables, device):
    import torch
    out = {}
    for name, value in tables.items():
        value = np.ascontiguousarray(value)
        out[name] = torch.as_tensor(value, device=device)
    return out


def payload_tables(tables):
    """CPU tensors for the checkpoint payload (torch.load weights_only accepts tensors)."""
    import torch
    return {name: torch.as_tensor(np.ascontiguousarray(value)).clone() for name, value in sorted(tables.items())}


def tables_from_payload(payload):
    value = payload.get(TABLES_KEY)
    if type(value) is not dict:
        raise ValueError('damage-calc checkpoint carries no tables')
    tables = {name: tensor.detach().cpu().numpy() for name, tensor in value.items()}
    dc.check_tables(tables)
    return tables


_GRAPHS = {}


def _graphed(chunk, c, x, torch_tables):
    """A CUDA graph of the eager calculator on one fixed chunk: the eager kernels themselves, replayed.

    The eager precompute is bound by per-kernel launch cost; replaying the captured kernels removes it and keeps the
    features bitwise eager (the calculator is row-independent, so a padded chunk changes no row). Returns
    (graph, static inputs, static output). The cache entry holds every pre-capture tensor the graph reads (the tables
    and the ops' device constants), so none is freed while the graph lives.
    """
    import torch
    key = (str(c.device), chunk, c.dtype, x.dtype, tuple(c.shape[1:]), tuple(x.shape[1:]), id(torch_tables))
    if key not in _GRAPHS:
        ops = dc.TorchOps(c.device)
        index = torch.arange(chunk, device=c.device) % c.shape[0]
        static_c, static_x = c[index].clone(), x[index].clone()
        side = torch.cuda.Stream(c.device)
        side.wait_stream(torch.cuda.current_stream(c.device))
        with torch.cuda.stream(side):   # warm-up: fills the device constants and the allocator before capture
            for _ in range(2):
                dc.features(static_c, static_x, torch_tables, ops)
        torch.cuda.current_stream(c.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode='thread_local'):   # the learner's other threads may use CUDA
            static_out = dc.features(static_c, static_x, torch_tables, ops)
        _GRAPHS[key] = (graph, static_c, static_x, static_out, torch_tables, ops)
    return _GRAPHS[key][:4]


def store_features(categorical_ids, numeric_features, torch_tables, *, chunk=2048, graphed=False):
    """Normalized features [N,1,29,K] float32 for a row store's [N,1,29,*] observation tensors, in chunks.

    ``graphed`` (CUDA) replays a captured CUDA graph of the same eager calculator per chunk (the last chunk padded with
    the previous chunk's rows); the features are bitwise those of the eager path for any chunk.
    """
    import torch
    n = categorical_ids.shape[0]
    out = torch.empty((n, 1, 29, dc.K), dtype=torch.float32, device=categorical_ids.device)
    ops = dc.TorchOps(categorical_ids.device)
    with torch.no_grad():
        graph = (_graphed(chunk, categorical_ids[:, 0], numeric_features[:, 0], torch_tables)
                 if graphed and n else None)
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            c, x = categorical_ids[start:stop, 0], numeric_features[start:stop, 0]
            if graph is None:
                out[start:stop, 0] = dc.features(c, x, torch_tables, ops)
                continue
            g, static_c, static_x, static_out = graph
            static_c[:stop - start].copy_(c)
            static_x[:stop - start].copy_(x)
            g.replay()
            out[start:stop, 0] = static_out[:stop - start]
    return out


def add_store_features(store, torch_tables, *, chunk=2048, graphed=False):
    """Attach ``calc_features`` to a V2 row store (in place); returns seconds spent."""
    import time
    import torch
    begin = time.perf_counter()
    store.tensors[FEATURES] = store_features(store.tensors['categorical_ids'], store.tensors['numeric_features'],
                                             torch_tables, chunk=chunk, graphed=graphed)
    if store.tensors[FEATURES].is_cuda:
        torch.cuda.synchronize(store.tensors[FEATURES].device)
    return time.perf_counter() - begin


# ---- actor archive side (numpy / JAX) --------------------------------------------------------------------------------

def archive_arrays(tables, weight, bias):
    """The archive arrays of the layer: projection (float32) and tables (their contract dtypes)."""
    arrays = {'calc_projection.weight': np.asarray(weight, np.float32), 'calc_projection.bias': np.asarray(bias, np.float32)}
    for name, value in tables.items():
        arrays[TABLE_PREFIX + name] = np.ascontiguousarray(value)
    return arrays


def split_params(params):
    """(base params, calc params or None) of an actor params dict."""
    calc = {k: v for k, v in params.items() if k in PARAM_KEYS or k.startswith(TABLE_PREFIX)}
    if not calc:
        return params, None
    if any(k not in calc for k in PARAM_KEYS):
        raise ValueError('damage-calc actor params need both projection tensors')
    return {k: v for k, v in params.items() if k not in calc}, calc


def tables_of(calc_params):
    return {k[len(TABLE_PREFIX):]: v for k, v in calc_params.items() if k.startswith(TABLE_PREFIX)}


def check_archive_arrays(calc_params, width, declared):
    w, b = np.asarray(calc_params['calc_projection.weight']), np.asarray(calc_params['calc_projection.bias'])
    if w.shape != (width, dc.K) or b.shape != (width,) or w.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError('damage-calc projection shape/dtype differs')
    if not (np.isfinite(w).all() and np.isfinite(b).all()):
        raise ValueError('finite damage-calc projection required')
    tables = {k: np.asarray(v) for k, v in tables_of(calc_params).items()}
    check_declaration(declared, tables)
    return tables


def with_zero_projection(params, tables, width):
    """Pad an archive's params without the layer to the calc pytree (zero projection: identical outputs)."""
    import jax.numpy as jnp
    if split_params(params)[1] is not None:
        return params
    out = dict(params)
    for name, value in archive_arrays(tables, np.zeros((width, dc.K), np.float32), np.zeros(width, np.float32)).items():
        out[name] = jnp.asarray(value)
    return out
