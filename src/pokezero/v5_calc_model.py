"""Model wiring of the v5 calculator layer (workstream I, contract K3; PREREG-M-I 3.2-3.4).

The layer is OFF unless a run declares it (``v5_calc``): off, there are no parameters, checkpoint, archive or metadata
keys and no code path, so existing checkpoints and archives stay bitwise unchanged.

On, every block (BLOCKS) reads a set of calculator cells per token, arranged [B, tokens, slots, cells, features]:
  h_c = gelu(x_c W1 + b1) (64 wide), zeroed where the cell is absent;
  per slot, sum and max over its present cells (max of none = 0): a 128-wide pooled vector;
  out_token = sum over slots of pooled @ W_shared, + bias (no per-slot maps).
W1 and b1 are drawn from the block's own seeded generator (never the model's init stream); W_shared and the bias start at
zero, so update 0 is exactly the model without the layer while both layers receive gradients from the first update. The
block outputs are added to the token embeddings after the embedding sum and before the mask, where v1 adds
``calc_projection``.

Cells: ``mine`` (my mon i, its move k, their slot j) carries its 44 features and the move's 7 descriptors; ``theirs`` (their
slot j, its move m, my mon i) 48 + 7; ``pair`` 9; ``mon`` 17; ``field`` 7. The gather blocks (``*_act``, ``move``) index the
same cells through each side's active, each switch token's own mon and each action move's place among my active's moves.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

METADATA_KEY = 'v5_calc'
TABLES_KEY = 'v5_calc_tables'
MODULE = 'v5_calc'
PARAM_PREFIX = 'v5_calc.blocks.'
VERSION = 'pokezero.v5_calc_model.1'
HIDDEN = 64
TOKENS = 29
# token positions of the groups the blocks write: field 0, my mons 1-6, their slots 7-12, my moves 13-16, switches 17-21
GROUP_TOKENS = dict(field=(0, 1), own=(1, 7), opp=(7, 13), move=(13, 17), switch=(17, 22))
CELL_FEATURES = dict(mine=44 + 7, theirs=48 + 7, pair=9, mon=17, field=7)
BLOCKS = (  # (name, token group, cell kind)
    ('own_out', 'own', 'mine'), ('own_in', 'own', 'theirs'), ('own_pair', 'own', 'pair'), ('own_mon', 'own', 'mon'),
    ('own_out_act', 'own', 'mine'), ('own_in_act', 'own', 'theirs'), ('own_pair_act', 'own', 'pair'),
    ('opp_out', 'opp', 'theirs'), ('opp_in', 'opp', 'mine'), ('opp_pair', 'opp', 'pair'), ('opp_mon', 'opp', 'mon'),
    ('opp_out_act', 'opp', 'theirs'), ('opp_in_act', 'opp', 'mine'), ('opp_pair_act', 'opp', 'pair'),
    ('move', 'move', 'mine'), ('move_act', 'move', 'mine'),
    ('switch_out', 'switch', 'mine'), ('switch_in', 'switch', 'theirs'), ('switch_out_act', 'switch', 'mine'),
    ('switch_in_act', 'switch', 'theirs'), ('field', 'field', 'field'))
SLOTS = {name: 6 for name in ('own_out', 'own_in', 'own_pair', 'opp_out', 'opp_in', 'opp_pair', 'move', 'switch_out',
                              'switch_in')}


TABLE_PREFIX = 'v5_calc_table.'
CALC_PREFIX, CLASS_PREFIX = 'c.', 'k.'     # the calculator's vocabulary-row tables; the K1 class tables
RUNG_DEFAULT = dict(M=10, R=2, E=None, ko3_scope='all', setup='ko12', approximations=())


def build(runtime_document, model_config, k1, *, rung=None, set_posterior_law=None, set_source=None, dex=None):
    """(tables, calculator declaration, meta) from a V2 runtime document's category vocabulary and Showdown dex and
    workstream P's K1 class-table payload (the source is one build argument: a refresh rebuilds all three).

    The K1 payload must be built on the run's set source: the champion contract's source for an undeclared run, the
    lineage's source, prior and class tables for a declared one (``set_source``). The declaration is unchanged."""
    from . import damage_calc as dc, v5_calc as v5, v5_calc_classes as vcl, v5_worker as worker
    from .dex import load_showdown_dex_cached
    dc.check_layout()
    check_k1_source(k1, set_source)
    if set_source is not None:
        # A declared run compiles the K1 class tables only after their CONTENT is checked against the registered lineage
        # (its digest recomputed, its source and prior compared), and compiles from the checked copy, not the object given.
        from .set_source import check_k1_tables
        k1 = check_k1_tables(set_source, k1, context='v5 calculator')
    vocabulary = worker._record(runtime_document['category_vocabulary'])
    if dex is None:
        if set_source is not None:   # a declared calculator compiles with the verified checkout's dex only
            raise ValueError("v5 calculator: a declared set source's calculator needs the verified mechanics checkout's dex "
                             '(pokezero.declared_binding.admit_calculator)')
        dex = load_showdown_dex_cached(runtime_document['showdown']['root'])
    tables, meta = dc.build_tables(vocabulary['tokens'], dex, rows=model_config.category_vocab_size)
    if meta['V'] != model_config.category_vocab_size:
        raise ValueError('v5 calculator tables must cover exactly the model category vocabulary')
    calc = v5.extend_tables(tables, meta['text'], dex)
    classes = vcl.build(k1, meta['text'], dex, mv_key=calc['mv_key'])
    merged = {CALC_PREFIX + k: v for k, v in calc.items()}
    merged.update({CLASS_PREFIX + k: v for k, v in classes.items()})
    rung = dict(RUNG_DEFAULT, **(rung or {}))
    # the rung's shapes ride in the tables as array lengths, so a traced consumer reads them statically
    merged['rung.M'] = np.zeros(rung['M'], np.int32)
    merged['rung.R'] = np.zeros(rung['R'], np.int32)
    if set_posterior_law is not None and v5.HELD_ITEM_COLUMN is not None:
        # the declared law's item-held column, carried as an array length so a traced consumer reads it statically
        merged[v5.LAW_HELD_KEY] = np.zeros(v5.HELD_ITEM_COLUMN + 1, np.int32)
    declared = dict(version=v5.VERSION, rung=rung, normalisation_sha256=v5.normalisation_sha256(),
                    tables_sha256=vcl.tables_sha256(merged), k1=k1_declaration(k1, set_posterior_law=set_posterior_law, set_source=set_source),
                    source=dict(showdown=runtime_document['showdown'].get('commit')))
    return merged, json.loads(json.dumps(declared)), {k: v for k, v in meta.items() if k != 'text'}


def check_k1_source(k1, set_source=None):
    """Refuse a K1 class-table payload built on another set source than the run's (its lanes are that source's variant
    order): the champion contract's source when undeclared; the lineage's source, prior and table digest when declared."""
    from . import set_source as declared_source
    name = declared_source.check(set_source, context='v5 calculator')
    prior_sha256, source_hash = declared_source.law_inputs(name)
    if type(k1) is not dict or k1.get('source_hash') != source_hash:
        raise ValueError(f"v5 calculator: the K1 class tables were built on source {k1.get('source_hash') if type(k1) is dict else None!r}, "
                         f"not on set source '{declared_source.describe(name)}' ({source_hash})")
    if name is not None and (k1.get('prior_sha256') != prior_sha256
                             or k1.get('sha256') != declared_source.lineage(name).k1_tables_sha256):
        raise ValueError(f"v5 calculator: the K1 class tables are not set source '{name}''s lineage tables")


def k1_declaration(k1, *, set_posterior_law=None, set_source=None):
    """The calculator declaration's ``k1`` entry for a K1 class-table payload under a law (build's, and what a consumer such as
    the search server derives from the K1 payload it serves to compare an archive's): the payload's own sha256, prior,
    source hash and class sizes, the law version, and when the law is declared its hash and held-item column."""
    from . import v5_calc as v5
    from .posterior_law_flag import check as check_law
    if set_source is not None:
        # A declared run's K1 identity is emitted only from tables whose content was checked against its lineage.
        from .set_source import check_k1_tables
        k1 = check_k1_tables(set_source, k1, context='K1 declaration')
    out = dict(sha256=k1.get('sha256'), prior_sha256=k1.get('prior_sha256'), source_hash=k1.get('source_hash'),
               declared=k1.get('declared'), law=check_law(set_posterior_law))
    if set_posterior_law is not None:   # the law's hash and held column beside its version (absent when off)
        from .posterior_law_flag import run_declaration
        from .set_source import law_inputs
        if k1.get('prior_sha256') != law_inputs(set_source)[0]:
            raise ValueError('K1 class tables were built on a different prior than the declared law reads')
        out['law_sha256'] = run_declaration(set_posterior_law, set_source)[1]
        out['held_column'] = v5.HELD_ITEM_COLUMN
    return json.loads(json.dumps(out))


def split_tables(tables):
    """(calculator tables, class tables) of a merged table dict."""
    calc = {k[len(CALC_PREFIX):]: v for k, v in tables.items() if k.startswith(CALC_PREFIX)}
    classes = {k[len(CLASS_PREFIX):]: v for k, v in tables.items() if k.startswith(CLASS_PREFIX)}
    return calc, classes


# The fewest rows a JAX calculator program computes. XLA's GPU program for a single row is wrong: it drops defender
# classes 1 and 2 from the opponent's wish_hp_after mixture (v5_calc._their_mon_mixture), while numpy, Torch, JAX eager,
# a CPU jit and the GPU's batched programs are right (2026-12-06, v5-search-calc WISH-BATCH-DEBUG). Fewer rows are
# computed in a batch of this many; batches of at least this many (every training program) trace unchanged.
JAX_MIN_ROWS = 2


def features_of(cats, nums, tables, ops, rung=None, *, a3='default', min_rows=None):
    """Canonical features (v5_calc.features) of observation rows [B, 29, *] with the run's tables and rung (the rung's
    M and R default to the tables' own: the lengths of ``rung.M`` / ``rung.R``). ``a3``: the A3 budgets (default
    v5_calc.A3; None enumerates every cell); every budget gives bitwise the same features.

    JAX (``ops.name == 'jax'``) with 0 < B < ``min_rows`` (default JAX_MIN_ROWS): the rows are computed in a batch of
    ``min_rows``, padded with copies of row 0, between optimization barriers (so XLA neither sees the copies nor sinks
    the slice back into a smaller program), and their own B rows returned. ``min_rows=1`` turns this off (diagnostics)."""
    floor = JAX_MIN_ROWS if min_rows is None else int(min_rows)
    rows = int(cats.shape[0])
    if getattr(ops, 'name', None) != 'jax' or not 0 < rows < floor:
        return _features_of(cats, nums, tables, ops, rung, a3)
    import jax
    xp = ops.xp

    def pad(a):
        a = xp.asarray(a)
        return xp.concatenate([a, xp.broadcast_to(a[:1], (floor - rows,) + tuple(a.shape[1:]))], 0)
    cats, nums = jax.lax.optimization_barrier((pad(cats), pad(nums)))
    out = jax.lax.optimization_barrier(_features_of(cats, nums, tables, ops, rung, a3))
    return jax.tree.map(lambda v: v[:rows], out)


def _features_of(cats, nums, tables, ops, rung, a3):
    from . import v5_calc as v5
    calc, classes = split_tables(tables)
    M = rung['M'] if rung else tables['rung.M'].shape[0]
    R = rung['R'] if rung else tables['rung.R'].shape[0]
    held_column = int(tables[v5.LAW_HELD_KEY].shape[0]) - 1 if v5.LAW_HELD_KEY in tables else None
    out = v5.compute(cats, nums, calc, ops, law_lanes=True, classes=classes, held_column=held_column, M=M, R=R,
                     a3=v5.A3 if a3 == 'default' else a3)
    return v5.features(out, ops)


def declaration(calc_declaration, *, width, slot_maps=False, map_rank=None):
    """The layer's declaration: the calculator's own (v5_calc spec, tables, rung), the layer's shape and its fixed
    defaults (slot_maps false, map_rank None)."""
    if slot_maps is not False or map_rank is not None:
        raise ValueError('the 2026-12-03 ruling fixes slot_maps=false, map_rank=None (the fallback needs its own ruling)')
    # JSON-canonical (lists, not tuples): archives carry it through JSON and loads compare it to the run's
    return json.loads(json.dumps(dict(version=VERSION, calc=calc_declaration, width=int(width), hidden=HIDDEN,
                                      slot_maps=False, map_rank=None, blocks=[name for name, _, _ in BLOCKS])))


def parameter_shapes(width):
    shapes = {}
    for name, _, kind in BLOCKS:
        shapes.update({f'{PARAM_PREFIX}{name}.w1': (CELL_FEATURES[kind], HIDDEN), f'{PARAM_PREFIX}{name}.b1': (HIDDEN,),
                       f'{PARAM_PREFIX}{name}.shared': (2 * HIDDEN, width), f'{PARAM_PREFIX}{name}.bias': (width,)})
    return shapes


def parameter_count(width):
    return sum(int(np.prod(s)) for s in parameter_shapes(width).values())


def _seed(name, declared):
    text = json.dumps(dict(block=name, declaration=declared), sort_keys=True)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little') & ((1 << 63) - 1)


# ----------------------------------------------------------------------------------------------------------------------
# Cell arrangement (shared by Torch and JAX through a small array adapter)

class _Torch:
    def __init__(self, torch):
        self.t = torch

    def cat(self, xs, axis):
        return self.t.cat(xs, axis)

    def perm(self, x, axes):
        return x.permute(*axes)

    def arange(self, n, like):
        return self.t.arange(n, device=like.device)

    def expand(self, x, shape):
        return x.expand(*shape)

    def where(self, c, a, b):
        return self.t.where(c, a, b)

    def amax(self, x, axis):
        return x.amax(axis)


class _Jax:
    def __init__(self, jnp):
        self.j = jnp

    def cat(self, xs, axis):
        return self.j.concatenate(xs, axis)

    def perm(self, x, axes):
        return x.transpose(axes)

    def arange(self, n, like):
        return self.j.arange(n)

    def expand(self, x, shape):
        return self.j.broadcast_to(x, shape)

    def where(self, c, a, b):
        return self.j.where(c, a, b)

    def amax(self, x, axis):
        return x.max(axis)


def arrange(feats, index, xp):
    """{block: (cells [B, T, S, C, F], present [B, T, S, C])} from canonical features (as floats) and the index tensors."""
    mine, theirs, desc = feats['mine'], feats['theirs'], feats['move_desc']
    b, m = mine.shape[0], theirs.shape[2]
    mine_x = xp.cat([mine, xp.expand(desc[:, :6, :4, None, :], mine.shape[:4] + (desc.shape[-1],))], -1)
    theirs_x = xp.cat([theirs, xp.expand(desc[:, 6:, :m, None, :], theirs.shape[:4] + (desc.shape[-1],))], -1)
    cm, ct = feats['cell_mine'], feats['cell_theirs']
    pair, pm = feats['pair'], feats['pair_present']
    mon, mm = feats['mon'], feats['mon_present']
    ar = xp.arange(b, mine)
    ia, ja = index['own_active'], index['opp_active']
    has_i, has_j = index['has_own_active'], index['has_opp_active']
    out = {}
    # my mon i: its moves onto their slots (slot j, cells k); their moves onto it (slot j, cells m); pairs; itself
    out['own_out'] = (xp.perm(mine_x, (0, 1, 3, 2, 4)), xp.perm(cm, (0, 1, 3, 2)))
    out['own_in'] = (xp.perm(theirs_x, (0, 3, 1, 2, 4)), xp.perm(ct, (0, 3, 1, 2)))
    out['own_pair'] = (pair[:, :, :, None, :], pm[:, :, :, None])
    out['own_mon'] = (mon[:, :6, None, None, :], mm[:, :6, None, None])
    # ... anchored on their active (one slot)
    x, p = xp.perm(mine_x, (0, 3, 1, 2, 4))[ar, ja], xp.perm(cm, (0, 3, 1, 2))[ar, ja]          # [B, 6 i, 4 k]
    out['own_out_act'] = (x[:, :, None], (p & has_j[:, None, None])[:, :, None])
    x, p = xp.perm(theirs_x[ar, ja], (0, 2, 1, 3)), xp.perm(ct[ar, ja], (0, 2, 1))               # [B, 6 i, M]
    out['own_in_act'] = (x[:, :, None], (p & has_j[:, None, None])[:, :, None])
    x, p = xp.perm(pair, (0, 2, 1, 3))[ar, ja], xp.perm(pm, (0, 2, 1))[ar, ja]                   # [B, 6 i]
    out['own_pair_act'] = (x[:, :, None, None], (p & has_j[:, None])[:, :, None, None])
    # their slot j: its moves onto my mons (slot i, cells m); my moves onto it (slot i, cells k); pairs; itself
    out['opp_out'] = (xp.perm(theirs_x, (0, 1, 3, 2, 4)), xp.perm(ct, (0, 1, 3, 2)))
    out['opp_in'] = (xp.perm(mine_x, (0, 3, 1, 2, 4)), xp.perm(cm, (0, 3, 1, 2)))
    out['opp_pair'] = (xp.perm(pair, (0, 2, 1, 3))[:, :, :, None, :], xp.perm(pm, (0, 2, 1))[:, :, :, None])
    out['opp_mon'] = (mon[:, 6:, None, None, :], mm[:, 6:, None, None])
    # ... anchored on my active
    x, p = xp.perm(theirs_x, (0, 3, 1, 2, 4))[ar, ia], xp.perm(ct, (0, 3, 1, 2))[ar, ia]         # [B, 6 j, M]
    out['opp_out_act'] = (x[:, :, None], (p & has_i[:, None, None])[:, :, None])
    x, p = xp.perm(mine_x[ar, ia], (0, 2, 1, 3)), xp.perm(cm[ar, ia], (0, 2, 1))                 # [B, 6 j, 4 k]
    out['opp_in_act'] = (x[:, :, None], (p & has_i[:, None, None])[:, :, None])
    x, p = pair[ar, ia], pm[ar, ia]                                                               # [B, 6 j]
    out['opp_pair_act'] = (x[:, :, None, None], (p & has_i[:, None])[:, :, None, None])
    # my action move t (tokens 13-16): its place among my active's moves, onto their slots
    am, aok = index['action_move'], index['action_ok'] & has_i[:, None]
    x, p = mine_x[ar, ia][ar[:, None], am], cm[ar, ia][ar[:, None], am]                           # [B, 4 t, 6 j]
    p = p & aok[:, :, None]
    out['move'] = (x[:, :, :, None], p[:, :, :, None])
    x2, p2 = xp.perm(x, (0, 2, 1, 3))[ar, ja], xp.perm(p, (0, 2, 1))[ar, ja]                      # [B, 4 t]
    out['move_act'] = (x2[:, :, None, None], (p2 & has_j[:, None])[:, :, None, None])
    # switch token s (17-21): its own mon
    so, sok = index['switch_own'], index['switch_ok']
    for name, base in (('switch_out', 'own_out'), ('switch_in', 'own_in'), ('switch_out_act', 'own_out_act'),
                       ('switch_in_act', 'own_in_act')):
        x, p = out[base]
        x, p = x[ar[:, None], so], p[ar[:, None], so]
        out[name] = (x, p & sok[:, :, None, None])
    field = feats['field']
    always = (has_i | ~has_i)[:, None, None, None]
    out['field'] = (field[:, None, None, None, :], always)
    return out


def _pool(xp, h, present, neg):
    """[B, T, S, C, H] -> [B, T, S, 2H]: sum and max over present cells (max of none = 0)."""
    p = present[..., None]
    zero = h * 0
    hs = xp.where(p, h, zero)
    total = hs.sum(3)
    peak = xp.amax(xp.where(p, h, zero + neg), 3)
    anyp = present.any(3)[..., None]
    return xp.cat([total, xp.where(anyp, peak, total * 0)], -1)


# ----------------------------------------------------------------------------------------------------------------------
# Torch

def attach(model, declared):
    """Add the layer to a Torch v5 model; W1, b1 from each block's own seeded generator, the maps and bias zero."""
    import torch
    if hasattr(model, MODULE):
        raise ValueError('model already carries a v5 calculator layer')
    width = model.config.width
    if declared['width'] != width:
        raise ValueError('v5 calculator layer width differs from the model')
    reference = model.numeric_projection.weight
    layer = V5CalcLayer(width, declared, device=reference.device, dtype=reference.dtype)
    model.add_module(MODULE, layer)
    return layer


def _torch_layer_class():
    import torch

    class Block(torch.nn.Module):
        def __init__(self, name, kind, width, declared, device, dtype):
            super().__init__()
            fan_in = CELL_FEATURES[kind]
            generator = torch.Generator(device='cpu').manual_seed(_seed(name, declared))
            bound = 1.0 / math.sqrt(fan_in)
            w1 = (torch.rand(fan_in, HIDDEN, generator=generator, dtype=torch.float64) * 2 - 1) * bound
            b1 = (torch.rand(HIDDEN, generator=generator, dtype=torch.float64) * 2 - 1) * bound
            self.w1 = torch.nn.Parameter(w1.to(device=device, dtype=dtype))
            self.b1 = torch.nn.Parameter(b1.to(device=device, dtype=dtype))
            self.shared = torch.nn.Parameter(torch.zeros(2 * HIDDEN, width, device=device, dtype=dtype))
            self.bias = torch.nn.Parameter(torch.zeros(width, device=device, dtype=dtype))

        def forward(self, cells, present):
            torch_ = torch
            h = torch_.nn.functional.gelu(cells.to(self.w1.dtype) @ self.w1 + self.b1)
            pooled = _pool(_Torch(torch_), h, present, -torch_.inf)
            return (pooled @ self.shared).sum(2) + self.bias

    class V5CalcLayer(torch.nn.Module):
        def __init__(self, width, declared, *, device=None, dtype=None):
            super().__init__()
            self.width = width
            self.blocks = torch.nn.ModuleDict({name: Block(name, kind, width, declared, device, dtype)
                                               for name, _, kind in BLOCKS})

        def forward(self, feats, index):
            cells = arrange(feats, index, _Torch(torch))
            any_cells = next(iter(cells.values()))[0]
            b = any_cells.shape[0]
            groups = {g: 0 for g in GROUP_TOKENS}
            for name, group, _ in BLOCKS:
                x, p = cells[name]
                groups[group] = groups[group] + self.blocks[name](x, p)
            parts = [groups[g] for g in ('field', 'own', 'opp', 'move', 'switch')]
            parts.append(torch.zeros(b, TOKENS - 22, self.width, device=parts[0].device, dtype=parts[0].dtype))
            return torch.cat(parts, 1)

    return V5CalcLayer


def V5CalcLayer(width, declared, *, device=None, dtype=None):
    return _torch_layer_class()(width, declared, device=device, dtype=dtype)


def torch_inputs(features, index, device=None):
    """The layer's float inputs from canonical float16 features (and its index tensors), as Torch tensors."""
    import torch
    floats = {k: torch.as_tensor(np.asarray(features[k]), device=device).float() for k in
              ('mine', 'theirs', 'move_desc', 'pair', 'mon', 'field')}
    floats.update({k: torch.as_tensor(np.asarray(features[k]), device=device) for k in
                   ('cell_mine', 'cell_theirs', 'pair_present', 'mon_present')})
    idx = {k: torch.as_tensor(np.asarray(v), device=device) for k, v in index.items()}
    idx = {k: v.long() if v.dtype not in (torch.bool,) else v for k, v in idx.items()}
    return floats, idx


# ----------------------------------------------------------------------------------------------------------------------
# JAX

def split_params(params):
    """(model params, layer params or None) of an archive's flat parameter dict."""
    layer = {k: v for k, v in params.items() if k.startswith(PARAM_PREFIX)}
    if not layer:
        return params, None
    return {k: v for k, v in params.items() if not k.startswith(PARAM_PREFIX)}, layer


def jax_apply(layer, feats, index, *, dtype='float32'):
    """[B, 29, width] layer output in JAX: f32 accumulation, operands rounded to ``dtype`` as the model's dot."""
    import jax
    import jax.numpy as j
    compute = j.bfloat16 if dtype == 'bfloat16' else j.float32
    xp = _Jax(j)

    def dot(a, w):
        return j.matmul(a.astype(compute), w.astype(compute), precision=jax.lax.Precision.HIGHEST,
                        preferred_element_type=j.float32)
    cells = arrange(feats, index, xp)
    b = feats['mine'].shape[0]
    width = layer[f'{PARAM_PREFIX}field.bias'].shape[0]
    groups = {g: 0 for g in GROUP_TOKENS}
    for name, group, _ in BLOCKS:
        x, p = cells[name]
        w = lambda key: layer[f'{PARAM_PREFIX}{name}.{key}']
        h = jax.nn.gelu((dot(x, w('w1')) + w('b1').astype(compute).astype(j.float32)).astype(compute),
                        approximate=False)
        pooled = _pool(xp, h.astype(j.float32), p, -j.inf)
        out = (dot(pooled, w('shared')).sum(2) + w('bias').astype(compute).astype(j.float32)).astype(compute)
        groups[group] = groups[group] + out.astype(j.float32)
    parts = [groups[g] for g in ('field', 'own', 'opp', 'move', 'switch')]
    parts.append(j.zeros((b, TOKENS - 22, width), j.float32))
    return j.concatenate(parts, 1)


def jax_inputs(features, index):
    import jax.numpy as j
    floats = {k: j.asarray(features[k]).astype(j.float32) for k in ('mine', 'theirs', 'move_desc', 'pair', 'mon', 'field')}
    floats.update({k: j.asarray(features[k]) for k in ('cell_mine', 'cell_theirs', 'pair_present', 'mon_present')})
    return floats, {k: j.asarray(v) for k, v in index.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Declarations, checkpoint payload, learner store, actor archive (the v1 calculator layer's pattern)

def check_declaration(value, tables=None):
    """A declared layer must be exactly this source's contract (and, with tables, those tables)."""
    from . import v5_calc as v5, v5_calc_classes as vcl
    if type(value) is not dict or value.get('version') != VERSION or value.get('hidden') != HIDDEN:
        raise ValueError('v5 calculator layer declaration must be ' + VERSION)
    if value.get('slot_maps') is not False or value.get('map_rank') is not None:
        raise ValueError('v5 calculator layer: slot_maps=false, map_rank=None (2026-12-03 ruling)')
    if value.get('blocks') != [name for name, _, _ in BLOCKS]:
        raise ValueError('v5 calculator layer blocks differ from this source')
    calc = value.get('calc')
    if (type(calc) is not dict or calc.get('version') != v5.VERSION
            or calc.get('normalisation_sha256') != v5.normalisation_sha256()):
        raise ValueError('v5 calculator declaration names a different calculator contract than this source')
    if tables is not None and vcl.tables_sha256(tables) != calc.get('tables_sha256'):
        raise ValueError('v5 calculator tables differ from their declaration')
    return value


def layer_keys(width):
    return tuple(parameter_shapes(width))


def payload_tables(tables):
    import torch
    return {name: torch.from_numpy(np.array(value, copy=True, order='C')) for name, value in sorted(tables.items())}


def tables_from_payload(payload):
    value = payload.get(TABLES_KEY)
    if type(value) is not dict:
        raise ValueError('v5 calculator checkpoint carries no tables')
    return {name: tensor.detach().cpu().numpy() for name, tensor in value.items()}


def tables_to_torch(tables, device):
    import torch
    return {name: torch.as_tensor(np.ascontiguousarray(value), device=device) for name, value in tables.items()}


STORE_PREFIX = 'v5_calc.'
INDEX_PREFIX = 'index.'


def _chunk_features(c, x, torch_tables, ops, rung):
    """{store key: tensor} of one chunk's rows [n, 29, *] (canonical groups, masks, indices)."""
    feats = features_of(c, x, torch_tables, ops, rung)
    index = feats.pop('index')
    flat = {STORE_PREFIX + k: v for k, v in feats.items()}
    flat.update({STORE_PREFIX + INDEX_PREFIX + k: v for k, v in index.items()})
    return flat


_GRAPHS = {}


def _graphed(chunk, c, x, torch_tables, rung):
    """A CUDA graph of the eager calculator on one fixed chunk (v1's pattern, ``damage_calc_model._graphed``): the
    eager kernels themselves, replayed, so the features are bitwise eager's (the calculator is row-independent and A3's
    budgets only choose between bitwise-equal paths, so a padded chunk changes no row). During capture A3 makes no host
    sync: each compacted call records its overflow flag (``ops.a3_flags``) and a chunk with an overflow is recomputed
    eagerly. The cache entry holds every pre-capture tensor the graph reads (the tables and the device constants)."""
    import torch
    from . import damage_calc as dc
    key = (str(c.device), chunk, c.dtype, x.dtype, tuple(c.shape[1:]), tuple(x.shape[1:]), id(torch_tables),
           json.dumps(rung, sort_keys=True))
    if key not in _GRAPHS:
        ops = dc.TorchOps(c.device)
        index = torch.arange(chunk, device=c.device) % c.shape[0]
        static_c, static_x = c[index].clone(), x[index].clone()
        side = torch.cuda.Stream(c.device)
        side.wait_stream(torch.cuda.current_stream(c.device))
        with torch.cuda.stream(side):   # warm-up: device constants and the allocator, no host sync (as in capture)
            for _ in range(2):
                ops.a3_flags = []
                _chunk_features(static_c, static_x, torch_tables, ops, rung)
        torch.cuda.current_stream(c.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        ops.a3_flags = []
        with torch.cuda.graph(graph, capture_error_mode='thread_local'):   # the learner's other threads may use CUDA
            static_out = _chunk_features(static_c, static_x, torch_tables, ops, rung)
            overflow = torch.stack([f.reshape(()) for f in ops.a3_flags]).any() if ops.a3_flags else None
        ops.a3_flags = None
        _GRAPHS[key] = (graph, static_c, static_x, static_out, overflow, torch_tables, ops)
    return _GRAPHS[key][:5]


def feature_chunks(categorical_ids, numeric_features, torch_tables, rung, *, chunk=256, graphed=False, stats=None):
    """Yield (start, stop, {store key: tensor [stop - start, ...]}) over a row store's [N, 1, 29, *] observations.

    ``graphed`` (CUDA) replays a captured graph per chunk (the last chunk padded with earlier rows); a chunk whose A3
    budget overflowed is recomputed eagerly (A3 then falls back to the full enumeration itself). Graphed tensors are
    views into the graph's static outputs, valid until the next chunk. Every path is bitwise the eager features.
    ``stats`` (a dict) counts chunks and recomputed chunks."""
    import torch
    from . import damage_calc as dc
    n = categorical_ids.shape[0]
    ops = dc.TorchOps(categorical_ids.device)
    stats = {} if stats is None else stats
    stats.setdefault('chunks', 0)
    stats.setdefault('overflow_chunks', 0)
    with torch.no_grad():
        graph = (_graphed(chunk, categorical_ids[:, 0], numeric_features[:, 0], torch_tables, rung)
                 if graphed and n else None)
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            c, x = categorical_ids[start:stop, 0], numeric_features[start:stop, 0]
            stats['chunks'] += 1
            if graph is None:
                yield start, stop, _chunk_features(c, x, torch_tables, ops, rung)
                continue
            g, static_c, static_x, static_out, overflow = graph
            static_c[:stop - start].copy_(c)
            static_x[:stop - start].copy_(x)
            g.replay()
            if overflow is not None and bool(overflow):
                stats['overflow_chunks'] += 1
                yield start, stop, _chunk_features(c, x, torch_tables, ops, rung)
                continue
            yield start, stop, {k: v[:stop - start] for k, v in static_out.items()}


_JAX = {}


def jax_feature_chunks(categorical_ids, numeric_features, tables, rung, *, chunk=4096, stats=None, binding=None,
                       dynamic_tables=False):
    """feature_chunks() computed by the JAX calculator the actor runs (jitted ``features_of``, one program per chunk
    size): each chunk of the Torch store's rows goes to JAX through DLPack (the last chunk padded with earlier rows) and
    its outputs come back the same way. ``tables`` are the run's numpy tables (cached on the device per process)."""
    import jax
    import jax.numpy as jnp
    import torch
    from . import damage_calc as dc
    if dynamic_tables and binding is None:
        raise ValueError('dynamic calculator tables require an admitted binding')
    if binding is None:   # undeclared: exactly as before
        key = (id(tables), chunk, json.dumps(rung, sort_keys=True))
    else:
        # A declared run: the device copy is keyed by the run's calculator commitment (never by an object's id), its
        # tables are checked against that commitment on EVERY call (a cold copy and a warm reuse alike, so tables that
        # differ from the committed ones refuse even when the copy already exists), and no rung override is accepted.
        commitment, layer = binding
        if rung is not None:
            raise ValueError('v5 calculator: a declared run takes its rung from its committed declaration only')
        key = ('mixture' if dynamic_tables else 'declared', commitment, chunk)
        from .declared_binding import check_calculator
        check_calculator(tables, layer, commitment, context='v5 calculator device tables')
    if key not in _JAX:
        device_tables = {k: jnp.asarray(np.ascontiguousarray(v)) for k, v in tables.items()}
        ops = dc.JaxOps()

        def flat(c, x, fixed):
            if dynamic_tables:
                c = jnp.clip(c, 0, fixed[CLASS_PREFIX + 'cl_species'].shape[0] - 1)
                x = jnp.where(jnp.isfinite(x), x, 0)
            feats = features_of(c, x, fixed, ops, rung)
            index = feats.pop('index')
            out = {STORE_PREFIX + k: v for k, v in feats.items()}
            out.update({STORE_PREFIX + INDEX_PREFIX + k: v for k, v in index.items()})
            return out
        # Share a dynamic executable across equal-shaped declared sources. Tables remain commitment-keyed.
        if dynamic_tables:
            fn = _JAX.setdefault(('dynamic', chunk), (jax.jit(flat), None))[0]
        else:
            fn = jax.jit(lambda c, x: flat(c, x, device_tables))
        _JAX[key] = (fn, device_tables)
    fn, device_tables = _JAX[key]
    n = categorical_ids.shape[0]
    stats = {} if stats is None else stats
    stats.setdefault('chunks', 0)
    with torch.no_grad():
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            index = torch.arange(start, start + chunk, device=categorical_ids.device) % n if stop - start < chunk else None
            c = categorical_ids[start:stop, 0] if index is None else categorical_ids[index, 0]
            x = numeric_features[start:stop, 0] if index is None else numeric_features[index, 0]
            c = jax.dlpack.from_dlpack(c.to(torch.int32).contiguous())
            x = jax.dlpack.from_dlpack(x.to(torch.float32).contiguous())
            out = fn(c, x, device_tables) if dynamic_tables else fn(c, x)
            stats['chunks'] += 1
            yield start, stop, {k: torch.from_dlpack(v)[:stop - start] for k, v in out.items()}


def store_features(categorical_ids, numeric_features, torch_tables, rung, *, chunk=256, graphed=False, stats=None):
    """{store key: tensor [N, ...]} of a row store's [N, 1, 29, *] observations: the canonical float16 groups, the
    presence masks and the token -> cell indices (v5_calc.features), computed in chunks with the Torch backend (eager,
    or replayed CUDA graphs); preallocated, so the peak is the store plus one chunk's working memory."""
    import torch
    n = categorical_ids.shape[0]
    out = {}
    for start, stop, flat in feature_chunks(categorical_ids, numeric_features, torch_tables, rung, chunk=chunk,
                                            graphed=graphed, stats=stats):
        for k, v in flat.items():
            if k not in out:
                out[k] = torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device)
            out[k][start:stop] = v
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Packed store (candidate compaction): the cell blocks are stored only where a row carries them: ``theirs`` (and their
# half of ``move_desc``) per (their slot, candidate) unit, ``mine`` per their-slot unit. A unit is kept iff any of its
# bits is nonzero, so the dense tensors rebuilt with zeros elsewhere are bitwise the dense store's.

PACK_PREFIX = 'v5_pack.'
PACKED = dict(   # unit -> {dense store key: permutation bringing the unit axes right after the row axis}
    theirs=dict(theirs=(0, 1, 2, 3, 4), cell_theirs=(0, 1, 2, 3)),
    mine=dict(mine=(0, 3, 1, 2, 4), cell_mine=(0, 3, 1, 2)))
UNIT_AXES = dict(theirs=2, mine=1)


def _unit_live(parts, unit_ndim):
    """[rows, *unit axes] bool: any bit of the unit's block is nonzero in any of ``parts``."""
    import torch
    live = None
    for value in parts:
        value = value.contiguous()
        bits = value if value.dtype == torch.bool else value.view({2: torch.int16, 4: torch.int32}[value.element_size()])
        flat = (bits != 0).flatten(1 + unit_ndim).any(-1)
        live = flat if live is None else live | flat
    return live


def pack_chunk(flat):
    """(per-row tensors, blob parts) of one chunk's dense store tensors."""
    import torch
    rows = dict(flat)
    blobs = {}
    desc = rows.pop(STORE_PREFIX + 'move_desc')
    rows[PACK_PREFIX + 'desc_own'] = desc[:, :6].clone()
    for unit, members in PACKED.items():
        moved = {k: rows.pop(STORE_PREFIX + k).permute(*perm) for k, perm in members.items()}
        if unit == 'theirs':
            moved['desc_theirs'] = desc[:, 6:]
        live = _unit_live(moved.values(), UNIT_AXES[unit])
        rank = torch.cumsum(live.flatten(1).to(torch.int32), 1).reshape(live.shape) - 1
        rows[PACK_PREFIX + unit + '.rank'] = torch.where(live, rank, -1).to(torch.int8)
        rows[PACK_PREFIX + unit + '.count'] = live.flatten(1).sum(1).to(torch.int64)
        # Boolean indexing runs a synchronizing nonzero for each leaf on
        # CUDA. All leaves share the same row-major unit coordinates.
        coordinates = live.nonzero(as_tuple=True)
        for k, v in moved.items():
            blobs[f'{unit}.{k}'] = v[coordinates]
    return rows, blobs


def pack_store(rows, blob_parts):
    """Finish a packed store: per-row tensors with each row's blob base (from the unit counts), blobs with one zero
    unit appended (where every absent unit points)."""
    import torch
    rows = dict(rows)
    for unit in PACKED:
        count = rows.pop(PACK_PREFIX + unit + '.count')
        rows[PACK_PREFIX + unit + '.base'] = torch.cumsum(count, 0) - count
    out = {}
    for k, v in blob_parts.items():
        zero = torch.zeros((1,) + tuple(v[0].shape[1:]), dtype=v[0].dtype, device=v[0].device)
        out[k] = torch.cat(v + [zero], 0)
    return rows, out


def unpack_batch(batch, blobs):
    """A packed store's batch with its dense store tensors rebuilt (bitwise the dense store's)."""
    import torch
    batch = dict(batch)
    for unit, members in PACKED.items():
        rank = batch.pop(PACK_PREFIX + unit + '.rank').long()
        base = batch.pop(PACK_PREFIX + unit + '.base')
        size = blobs[f'{unit}.{next(iter(members))}'].shape[0]
        idx = base.reshape((-1,) + (1,) * (rank.dim() - 1)) + rank
        idx = torch.where(rank >= 0, idx, size - 1)          # absent: the appended zero unit
        names = list(members) + (['desc_theirs'] if unit == 'theirs' else [])
        for k in names:
            blob = blobs[f'{unit}.{k}']
            dense = blob.index_select(0, idx.reshape(-1)).reshape(tuple(rank.shape) + tuple(blob.shape[1:]))
            if k == 'desc_theirs':
                batch[STORE_PREFIX + 'move_desc'] = torch.cat([batch.pop(PACK_PREFIX + 'desc_own'), dense], 1)
                continue
            perm = members[k]
            inverse = [perm.index(axis) for axis in range(len(perm))]
            batch[STORE_PREFIX + k] = dense.permute(*inverse).contiguous()
    return batch


def store_bytes(store):
    """Bytes of the layer's per-row store tensors and of its packed blobs."""
    rows = sum(v.numel() * v.element_size() for k, v in store.tensors.items() if k.startswith((STORE_PREFIX, PACK_PREFIX)))
    blobs = sum(v.numel() * v.element_size() for v in (getattr(store, 'v5_calc_packed', None) or {}).values())
    return dict(rows=rows, blobs=blobs, total=rows + blobs)


def add_store_features(store, torch_tables, rung, *, chunk=256, graphed=False, packed=False, stats=None,
                       backend='torch', numpy_tables=None, binding=None):
    """Attach the layer's inputs to a V2 row store (in place); returns seconds spent. ``packed`` stores the cell blocks
    compacted (``store.v5_calc_packed``; the trainer rebuilds each batch's dense tensors, bitwise the dense store's).
    ``backend='jax'`` computes them with the JAX calculator the actor runs (``numpy_tables``: the run's tables),
    through DLPack; 'torch' with the Torch calculator (eager, or ``graphed``). A declared run (``binding`` given) takes
    the JAX calculator only: its tables are keyed by the commitment, while the Torch path is not bound to it."""
    if binding is not None and (type(backend) is not str or backend != 'jax'):
        raise ValueError(f"v5 calculator: a declared run's store features come from the JAX calculator; backend "
                         f"{backend!r} is refused (the Torch calculator is not bound to the run's commitment)")
    if binding is not None and graphed is not False:
        raise ValueError("v5 calculator: a declared run's store features come from the JAX calculator; a CUDA graph "
                         "(graphed) is refused (the Torch graph is not bound to the run's commitment)")
    import time
    import torch
    begin = time.perf_counter()
    c, x = store.tensors['categorical_ids'], store.tensors['numeric_features']
    if binding is not None and rung is not None:
        raise ValueError('v5 calculator: a declared run takes its rung from its committed declaration only')
    if backend == 'jax':
        chunks = lambda: jax_feature_chunks(c, x, numpy_tables, rung, chunk=chunk, stats=stats,
                                            **({} if binding is None else dict(binding=binding)))
    elif backend == 'torch':
        chunks = lambda: feature_chunks(c, x, torch_tables, rung, chunk=chunk, graphed=graphed, stats=stats)
    else:
        raise ValueError('v5 calculator store backend must be jax or torch')
    n = c.shape[0]
    if not packed:
        out = {}
        for start, stop, flat in chunks():
            for k, v in flat.items():
                if k not in out:
                    out[k] = torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device)
                out[k][start:stop] = v
        store.tensors.update(out)
    else:
        rows, blob_parts = {}, {}
        for start, stop, flat in chunks():
            chunk_rows, chunk_blobs = pack_chunk(flat)     # blobs are fresh copies; rows are copied out here
            for k, v in chunk_rows.items():
                if k not in rows:
                    rows[k] = torch.empty((n,) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device)
                rows[k][start:stop] = v
            for k, v in chunk_blobs.items():
                blob_parts.setdefault(k, []).append(v)
        rows, blobs = pack_store(rows, blob_parts)
        del blob_parts
        store.tensors.update(rows)
        store.v5_calc_packed = blobs
    if c.is_cuda:
        torch.cuda.synchronize(c.device)
    return time.perf_counter() - begin


def batch_inputs(tensors):
    """(features, index) of a batch's store tensors, or None when the layer is off (no keys)."""
    feats = {k[len(STORE_PREFIX):]: v for k, v in tensors.items()
             if k.startswith(STORE_PREFIX) and not k.startswith(STORE_PREFIX + INDEX_PREFIX)}
    if not feats:
        return None
    index = {k[len(STORE_PREFIX + INDEX_PREFIX):]: v for k, v in tensors.items() if k.startswith(STORE_PREFIX + INDEX_PREFIX)}
    import torch
    floats = {k: (v.float() if v.is_floating_point() else v) for k, v in feats.items()}
    idx = {k: (v if v.dtype == torch.bool else v.long()) for k, v in index.items()}
    return floats, idx


def archive_arrays(tables, layer_params):
    arrays = {k: np.asarray(v, np.float32) for k, v in layer_params.items()}
    for name, value in tables.items():
        arrays[TABLE_PREFIX + name] = np.ascontiguousarray(value)
    return arrays


def split_archive(params):
    """(model params, layer params or None, tables or None) of an actor params dict."""
    layer = {k: v for k, v in params.items() if k.startswith(PARAM_PREFIX)}
    tables = {k[len(TABLE_PREFIX):]: v for k, v in params.items() if k.startswith(TABLE_PREFIX)}
    if not layer and not tables:
        return params, None, None
    if not layer or not tables:
        raise ValueError('v5 calculator actor params need both the layer and its tables')
    rest = {k: v for k, v in params.items() if not k.startswith((PARAM_PREFIX, TABLE_PREFIX))}
    return rest, layer, tables


def zero_layer(width):
    """Layer parameters of an archive from before the layer: all zero, so its output is exactly zero."""
    return {k: np.zeros(s, np.float32) for k, s in parameter_shapes(width).items()}
