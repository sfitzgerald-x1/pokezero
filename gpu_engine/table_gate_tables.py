"""The table gate's 'tables' profile ("leg 1"): the compiled tables of two source trees compared entry for entry.

A layout change must leave every compiled table the plain path reads unchanged (or state the exact mapping and prove
it entry for entry). This compares, by path and by each leaf's ORIGINAL shape (its rank included: a scalar is not a
one-element vector), dtype and bytes, the base tree's and the head tree's:

- every leaf of the prepared observation tables (v5_device_backend.prepare's observation_tables: the encoder's tables
  and the belief tables inside them);
- every leaf of the v5 calculator tables (v5_calc_model.build over the frozen K1 payload);
- the K1 device arrays (the belief tables' law_valid, law_logp, law_p1 and law_count, and the calculator's K1 class
  tables, ``k.*``), over every row including padding row 0; a family of the two above, reported on its own. The four
  law arrays must agree on their row count (the source species axis plus padding row 0), and calculator class tables
  on that axis must exist; the class tables on other axes (e.g. the class axis) are compared all the same;
- the v4 encoder catalog's binding.

Before anything is compared, each side is checked against the committed leaf MANIFEST
(gpu_engine/table_gate_manifest.json, versioned): exactly its leaf paths per family, each with its rank, dtype and whole
shape; every leaf nonempty (no zero-byte leaf, family or measurement); the leaves on the source species axis at the
manifest's row count. A layout change that adds, removes or reshapes a leaf changes the manifest in its diff, with a mapping from the
previous version's leaves; this profile compares two trees under one manifest and refuses two that disagree.

Each tree is built in its own interpreter, from its own source, with its own temporary home and caches: this file is
run by path with the tree first on the import path, and it imports production modules only (no other gate module), so
a base tree that predates the gate is built by its own code. The build is the table gate's: the champion contract's
masks with self_moves and set-posterior law 3, over a team bank from the pinned generator (the vocabulary the tables
are compiled for). CPU only; no engine step. The trees are the ones the gate materialised from two commits
(table_gate_rule.gate; ``python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT --simulator-root PATH``):
never a caller's checkout. The build does not need submodule contents: in a materialised tree each gitlink is an empty
folder. After its imports, the build child asserts that every first-party module it loaded (``pokezero``, ``gpu_engine``
and any other package or module the tree provides at its top or under ``src/``) came from inside the tree, and that no
module came from the checkout the tool runs from (``check_origins``); otherwise it exits non-zero and the gate refuses.
The simulator checkout is an explicit argument of the gate; the parent never resolves it through engine code.

``compare`` refuses (Refused) a side whose leaves are not the manifest's (a leaf missing, extra, or of another rank or
dtype, even when both sides agree), an empty leaf or family or a zero-byte measurement, a species axis of another length
than the manifest's, or K1 arrays whose row counts disagree. Its report gives the bytes and shape of every leaf
measured (``measured``, ``shapes``), each differing leaf with how it differs and both sides' shapes (``differing``) and
the first ``examples`` of them located (``differences``); the gate adds the commits, trees and simulator commit and
checks the whole report (table_gate_rule.check_report).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

FAMILIES = ('observation', 'calculator', 'binding')
MANIFEST = Path(__file__).resolve().with_name('table_gate_manifest.json')
MANIFEST_SCHEMA = 'pokezero.table-gate.leaves'
K1_OBSERVATION = ('.belief.law_valid', '.belief.law_logp', '.belief.law_p1', '.belief.law_count')
K1_CALCULATOR_PREFIX = 'k.'
TEAM_SEED = 2_143_539_976      # the same bank the gate's fixture was built from (table_gate_world.TEAM_SEED)
CANDIDATE_TEAMS = 24
WIDTH = 32


class Refused(ValueError):
    """A tables comparison the profile does not admit."""


def is_k1(family, path):
    return (family == 'observation' and path in K1_OBSERVATION) or (family == 'calculator' and path.startswith(K1_CALCULATOR_PREFIX))


# ------------------------------------------------------------------------------------------------ one tree's tables

def host_array(x):
    """A table leaf on the host as a numpy array of its own shape and dtype: a C-ordered copy whose rank is the leaf's
    (a rank-0 leaf stays rank 0; np.ascontiguousarray would make it shape (1,))."""
    import jax
    import numpy as np
    return np.array(jax.device_get(x), order='C', copy=True)


BUILD_MODE_FIXTURE = 'fixture'
BUILD_MODE_PRE_GUARD = 'pre-guard-compat'
_SEMANTIC_POOL_META_KEYS = (
    'schema', 'format', 'team_count', 'completed_teams', 'seed_start', 'source_commit_label',
    'seed_domain', 'stats_order', 'type_chart', 'vocabulary', 'moves', 'move_slots',
    'move_frequency', 'target85_move_count', 'tensor_move_slots', 'empty_move_id',
    'frequency_basis', 'implemented_move_coverage', 'transition_implemented',
)


def _cjson(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha_json(value):
    return hashlib.sha256(_cjson(value).encode('utf-8')).hexdigest()


def _plain(val):
    from dataclasses import fields, is_dataclass
    from types import MappingProxyType
    if is_dataclass(val):
        return {f.name: _plain(getattr(val, f.name)) for f in fields(val)}
    if type(val) is dict or type(val) is MappingProxyType:
        return {str(k): _plain(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if type(val) is tuple or type(val) is list:
        return [_plain(x) for x in val]
    if any(type(val) is t for t in (str, int, float, bool)) or val is None:
        return val
    raise Refused(f'unsupported value type in pre-guard digest: {type(val).__name__}')


def tree_build_mode(tree):
    """Classify a materialised target tree strictly by its files (never an exception fallback).

    - ``fixture``: the tree carries ``gpu_engine/table_gate_fixture.py`` (uses its own registered
      regression fixture and ``RegressionPrepared``).
    - ``pre-guard-compat``: the tree predates BOTH ``gpu_engine/table_gate_fixture.py`` and
      ``gpu_engine/mechanics_guard.py`` (narrowly scoped pre-guard base compatibility, with every
      April input measured and verified against the driver's registered April literals).
      Named gap: only ``L3 -> L4`` comparisons are in scope on this stack; pre-pin foundation
      bases lacking ``mechanics_pin`` / ``simulator_revision`` fail closed rather than silently
      passing.
    - Any tree that carries ``mechanics_guard.py`` without ``table_gate_fixture.py`` (or a symlink)
      is refused: never falls back to legacy preparation on a guarded tree.
    """
    tree = Path(tree).resolve()
    fixture_mod = tree / 'gpu_engine' / 'table_gate_fixture.py'
    guard_mod = tree / 'gpu_engine' / 'mechanics_guard.py'
    if fixture_mod.is_symlink() or guard_mod.is_symlink():
        raise Refused(f'{tree}: symbolic link at gate fixture or mechanics guard path')
    if fixture_mod.is_file():
        return BUILD_MODE_FIXTURE
    if not fixture_mod.exists() and not guard_mod.exists():
        return BUILD_MODE_PRE_GUARD
    raise Refused(
        f'{tree}: tree carries gpu_engine/mechanics_guard.py without gpu_engine/table_gate_fixture.py; '
        'pre-guard compatibility is refused on guarded trees'
    )


def build(showdown_root, folder, *, mode=BUILD_MODE_FIXTURE):
    """{family: {path: numpy array}} of this interpreter's source tree, each leaf of its
    original shape and dtype (host_array)."""
    tables, _ = _build_with_digests(showdown_root, folder, mode=mode)
    return tables


_HISTORICAL_FEATURE_FIELDS = (
    'volatile_categories',
    'last_move_categories',
    'switch_categories',
    'traced_abilities',
    'stats_role',
    'stats_enabled',
)


def _validate_fixture_switch_legality(obs_tables, catalog):
    """Validate April fixture switch_legality on the current schema or the explicitly identified
    pre-trap historical 6-field NamedTuple + legacy Masks schema. Never defaults an absent field on
    a current-schema record to 'execution'."""
    features = getattr(obs_tables, 'features', None)
    cat_masks = getattr(catalog, 'masks', None)
    feat_type = type(features)
    mask_type = type(cat_masks)
    feat_dc_fields = getattr(feat_type, '__dataclass_fields__', None)
    mask_dc_fields = getattr(mask_type, '__dataclass_fields__', None)

    is_historical_features = (
        isinstance(features, tuple)
        and getattr(feat_type, '_fields', None) == _HISTORICAL_FEATURE_FIELDS
        and not hasattr(feat_type, 'switch_legality')
        and not hasattr(features, 'switch_legality')
    )
    is_historical_masks = (
        cat_masks is not None
        and isinstance(mask_dc_fields, dict)
        and 'switch_legality' not in mask_dc_fields
        and not hasattr(cat_masks, 'switch_legality')
    )
    if is_historical_features and is_historical_masks:
        return 'legacy'

    if is_historical_features != is_historical_masks:
        raise Refused(
            'table_gate_tables: mixed historical and current switch_legality schemas between '
            f'catalog ({mask_type.__name__}) and observation tables ({feat_type.__name__})'
        )
    if not (isinstance(feat_dc_fields, dict) and 'switch_legality' in feat_dc_fields):
        raise Refused(
            f'table_gate_tables: unrecognized observation_tables.features schema {feat_type.__name__}'
        )
    if not (isinstance(mask_dc_fields, dict) and 'switch_legality' in mask_dc_fields):
        raise Refused(
            f'table_gate_tables: unrecognized catalog.masks schema {mask_type.__name__}'
        )
    feat_dict = object.__getattribute__(features, '__dict__')
    if 'switch_legality' not in feat_dict:
        raise Refused(
            'table_gate_tables: observation_tables.features is missing switch_legality on the instance'
        )
    obs_sl = feat_dict['switch_legality']
    mask_dict = object.__getattribute__(cat_masks, '__dict__')
    if 'switch_legality' not in mask_dict:
        raise Refused(
            'table_gate_tables: catalog.masks is missing switch_legality on the instance'
        )
    cat_sl = mask_dict['switch_legality']
    if type(obs_sl) is not str or obs_sl != 'execution' or type(cat_sl) is not str or cat_sl != 'execution':
        raise Refused(
            "table_gate_tables: April fixture requires exact str switch_legality='execution' on both "
            f'catalog ({cat_sl!r}, {type(cat_sl).__name__}) and observation tables '
            f'({obs_sl!r}, {type(obs_sl).__name__})'
        )
    return 'execution'


def _build_with_digests(showdown_root, folder, *, mode=BUILD_MODE_FIXTURE):
    import jax
    if mode == BUILD_MODE_FIXTURE:
        from gpu_engine import table_gate_fixture
        prepared, calc, catalog = build_production(showdown_root, folder)
        _, obs_tables = table_gate_fixture.unwrap_regression_tables(prepared)
        _validate_fixture_switch_legality(obs_tables, catalog)
        digests = None
    elif mode == BUILD_MODE_PRE_GUARD:
        obs_tables, calc, catalog, digests = _build_pre_guard_compat(showdown_root, folder)
    else:
        raise Refused(f'unknown table build mode {mode!r}')
    observation = {jax.tree_util.keystr(p): host_array(x) for p, x in jax.tree_util.tree_leaves_with_path(obs_tables)}
    tables = dict(observation=observation, calculator={k: host_array(v) for k, v in calc.items()},
                  binding={'.binding': host_array(catalog.binding)})
    return tables, digests


def build_production(showdown_root, folder):
    """(RegressionPrepared, calculator tables, encoder catalog) built through the registered April
    regression fixture (``gpu_engine.table_gate_fixture``), never ``v5_device_backend.prepare``."""
    from gpu_engine.mechanics_guard import refuse_regression_fixture_world
    refuse_regression_fixture_world(showdown_root, folder, context='table_gate_tables.build_production')
    from gpu_engine import table_gate_fixture
    world = table_gate_fixture.build_regression_fixture_world(
        table_gate_fixture.PROFILE_TABLES, simulator_root=showdown_root)
    try:
        parts = table_gate_fixture.regression_world_parts(world)
        prepared = table_gate_fixture.prepare_regression_fixture(world)
        calc = table_gate_fixture.build_regression_calc_tables(world)
        return prepared, calc, parts['catalog']
    finally:
        world.close()


def _build_pre_guard_compat(showdown_root, folder):
    """Narrowly scoped pre-guard base compatibility path (only for trees predating both
    ``table_gate_fixture.py`` and ``mechanics_guard.py``). Runs the base tree's original preparation
    and measures every April input so the parent verifies them against registered April literals."""
    from dataclasses import replace
    import numpy as np
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.generator_weights import SHOWDOWN_PIN, load_generator_weights, source_manifest
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.randbat_vocab import gen3_category_vocabulary
    from pokezero import set_posterior_law as LAW, set_posterior_tables as T, v5_calc, v5_calc_model as cm
    from pokezero.v5_contract import LabelVocabulary
    from pokezero.v5_model import V5ModelConfig
    from gpu_engine import public_belief, source_provenance, team_pool, v4_encoder, v5_device_backend

    folder = Path(folder)
    node_bin = os.environ.get('NODE') or 'node'
    team_pool.generate(folder / 'teams.npz', teams=CANDIDATE_TEAMS, seed_start=TEAM_SEED, node=node_bin,
                       showdown_root=showdown_root, source_commit_label=SHOWDOWN_PIN)
    pool = source_provenance.load_constructor_pool(folder / 'teams.npz')
    source_provenance._pool(pool, rehash=True)
    source = load_gen3_randbat_source_cached(showdown_root)
    dex = load_showdown_dex_cached(showdown_root)
    vocabulary = gen3_category_vocabulary(showdown_root, include_feature_pack_v4=True)
    contract = replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary,
                                         simulator_revision=ENGINE_MECHANICS_REVISION,checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    prepared = v5_device_backend.prepare(catalog, source, pool, source_commit='0' * 40)
    weight_table = load_generator_weights(source)
    prior = T.k1_prior(source, table=weight_table)
    k1 = T.build(source, dex, prior, table=weight_table)
    labels = LabelVocabulary('a' * 64, ('tackle',), (('snorlax', 1),))
    config = V5ModelConfig(vocabulary.size, _vocab_sha(vocabulary), labels, arm='B', width=WIDTH, layers=1,
                           attention_heads=4, expert_width=WIDTH, value_hidden=(WIDTH, WIDTH))
    path = folder / 'vocabulary.json'
    path.write_text(json.dumps(dict(tokens=list(vocabulary.tokens))))
    document = dict(category_vocabulary=dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                    showdown=dict(root=showdown_root, commit=SHOWDOWN_PIN))
    calc, _, _ = cm.build(document, config, k1, set_posterior_law=3)

    # Measure every April input from actual contents so the parent verifies them against registered literals.
    pool_hasher = hashlib.sha256()
    for name in sorted(pool.arrays):
        arr = np.ascontiguousarray(pool.arrays[name])
        pool_hasher.update(f'array|{name}|{arr.shape}|{arr.dtype.str}|'.encode('utf-8'))
        pool_hasher.update(arr.tobytes())
    meta = pool.metadata()
    pool_hasher.update(b'metadata|' + _cjson({k: meta[k] for k in _SEMANTIC_POOL_META_KEYS}).encode('utf-8'))

    masks = contract.encoder_masks()
    k1_without_sha = {k: v for k, v in k1.items() if k != 'sha256'}
    digests = dict(
        source_hash=source.metadata.source_hash,
        source_content_sha256=_sha_json(dict(
            source_manifest=source_manifest(source),
            move_metadata=_plain(source.move_metadata),
            species_metadata=_plain(source.species_metadata),
        )),
        dex_content_sha256=_sha_json(dict(
            moves=_plain(dex.moves),
            species=_plain(dex.species),
            type_chart=_plain(dex.type_chart),
        )),
        vocabulary_content_sha256=_sha_json(dict(
            tokens=list(vocabulary.tokens),
            oov_buckets=int(vocabulary.oov_buckets),
            aliases={k: vocabulary.aliases[k] for k in sorted(vocabulary.aliases)},
        )),
        vocabulary_size=int(vocabulary.size),
        contract_identity_sha256=_sha_json(dict(
            identity=ActorContract.identity(contract),
            encoder_masks={k: masks[k] for k in sorted(masks)},
            self_moves=contract.self_moves,
            set_posterior_law=contract.set_posterior_law,
        )),
        pool_content_sha256=pool_hasher.hexdigest(),
        k1_prior_sha256=LAW.prior_sha256(prior),
        k1_tables_sha256=_sha_json(k1_without_sha),
        calc_config_sha256=_sha_json(dict(
            model_config=config.metadata(),
            rung=dict(cm.RUNG_DEFAULT),
            set_posterior_law=3,
            normalisation_sha256=v5_calc.normalisation_sha256(),
        )),
    )
    return prepared.observation_tables, calc, catalog, digests


def save(path, tables, **meta):
    import numpy as np
    arrays = {f'{family}/{name}': value for family, group in tables.items() for name, value in group.items()}
    meta = dict(meta, counts={family: len(group) for family, group in tables.items()})
    with open(path, 'wb') as stream:
        np.savez(stream, meta=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), np.uint8), **arrays)


def load(path):
    """({family: {path: array}}, meta) of a ``save`` file; refuses one whose arrays disagree with its own counts."""
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        stored = {k: data[k] for k in data.files}
    if 'meta' not in stored:
        raise Refused(f'{path}: not a tables dump (no meta)')
    meta = json.loads(stored.pop('meta').tobytes())
    tables = {}
    for key, value in stored.items():
        family, name = key.split('/', 1)
        tables.setdefault(family, {})[name] = value
    counts = {family: len(tables.get(family, {})) for family in meta.get('counts', {})}
    if counts != meta.get('counts') or set(tables) - set(meta.get('counts', {})):
        raise Refused(f'{path}: the stored leaves disagree with the dump\'s own counts')
    return tables, meta


# ------------------------------------------------------------------------------------------------ the leaf manifest

def load_manifest(path=MANIFEST):
    """The committed leaf manifest: {schema, version, contract, mapping, species_axis, leaves: {family: {path: {rank,
    dtype, shape}}}}. Refuses a file that is not one."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f'no leaf manifest at {path}')
    return _manifest(json.loads(path.read_text()), path)


def _manifest(manifest, path):
    if not isinstance(manifest, dict) or manifest.get('schema') != MANIFEST_SCHEMA or not isinstance(manifest.get('version'), int):
        raise Refused(f'{path}: not a versioned table-gate leaf manifest')
    leaves = manifest.get('leaves') or {}
    if set(leaves) != set(FAMILIES) or not all(isinstance(leaves[f], dict) and leaves[f] for f in FAMILIES):
        raise Refused(f'{path}: the manifest must list leaves for each of the families ' + ', '.join(FAMILIES))
    import numpy as np
    axis = manifest.get('species_axis')
    if not (isinstance(axis, dict) and isinstance(axis.get('rows'), int) and isinstance(axis.get('leaves'), list)):
        raise Refused(f'{path}: the manifest has no species axis (rows, leaves)')
    problems = []
    for family in FAMILIES:
        for name, entry in leaves[family].items():
            ok = isinstance(entry, dict) and set(entry) == {'rank', 'dtype', 'shape'}
            shape = entry.get('shape') if ok else None
            ok = ok and isinstance(shape, list) and all(isinstance(n, int) and not isinstance(n, bool) and n > 0
                                                        for n in shape) and entry['rank'] == len(shape)
            try:
                ok = ok and np.dtype(entry['dtype']).itemsize > 0
            except TypeError:
                ok = False
            if not ok:
                problems.append(f'{family}:{name}: {entry!r} is not a leaf entry (rank, dtype and a whole shape of positive '
                                'dimensions at that rank)')
    for key in axis['leaves']:
        family, _, name = str(key).partition(':')
        entry = leaves.get(family, {}).get(name)
        if not (isinstance(entry, dict) and entry.get('shape') and entry['shape'][0] == axis['rows']):
            problems.append(f'{key}: listed on the {axis["rows"]}-row species axis, but its manifest shape is not')
    if problems:
        raise Refused(f'{path}: ' + '; '.join(problems[:12]))
    return manifest


def make_manifest(tables, *, version, contract, mapping, previous=None):
    """A leaf manifest of ``tables`` (one tree's dump): every leaf's path, rank, dtype and whole shape, and the leaves
    whose axis 0 is the K1 source species axis. A layout change writes the next version with this and states, in
    ``mapping``, what each leaf of the previous version became."""
    rows = _species_rows(tables, 'this tree')
    leaves = {}
    for family in FAMILIES:
        leaves[family] = {name: dict(rank=int(value.ndim), dtype=str(value.dtype), shape=[int(n) for n in value.shape])
                          for name, value in sorted(tables[family].items())}
    axis = sorted(f'{family}:{name}' for family in FAMILIES for name, value in tables[family].items()
                  if value.ndim and value.shape[0] == rows)
    return dict(schema=MANIFEST_SCHEMA, version=version, contract=contract, mapping=mapping, previous=previous,
                counts={family: len(leaves[family]) for family in FAMILIES}, species_axis=dict(rows=rows, leaves=axis),
                leaves=leaves)


def check_manifest(tables, manifest, side):
    """Refuse unless ``tables`` carries exactly the manifest's families and leaves, each of the manifest's rank and dtype.
    Run on each side on its own, before any comparison: a leaf missing on BOTH sides is refused here."""
    problems = []
    extra = sorted(set(tables) - set(FAMILIES))
    if extra:
        problems.append('unknown families: ' + ', '.join(extra))
    for family in FAMILIES:
        want, have = manifest['leaves'][family], tables.get(family) or {}
        missing, unlisted = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        if missing:
            problems.append(f'{family}: {len(missing)} manifest leaves missing ({", ".join(missing[:8])})')
        if unlisted:
            problems.append(f'{family}: {len(unlisted)} leaves not in the manifest ({", ".join(unlisted[:8])})')
        for name in sorted(set(want) & set(have)):
            value, entry = have[name], want[name]
            if value.ndim != entry['rank'] or str(value.dtype) != entry['dtype']:
                problems.append(f'{family}:{name} is {value.dtype} of rank {value.ndim} {list(value.shape)}, the manifest '
                                f'says {entry["dtype"]} of rank {entry["rank"]}')
    if problems:
        raise Refused(f'{side}: the leaves are not the manifest\'s (version {manifest["version"]}): ' + '; '.join(problems[:12]))


def _species_rows(tables, side):
    law = {name: tables['observation'][name] for name in K1_OBSERVATION if name in tables.get('observation', {})}
    if len(law) != len(K1_OBSERVATION):
        raise Refused(f'{side}: the K1 device arrays are missing (' + ', '.join(sorted(set(K1_OBSERVATION) - set(law))) + ')')
    rows = {name: value.shape[0] if value.ndim else None for name, value in law.items()}
    if len(set(rows.values())) != 1 or None in rows.values():
        raise Refused(f'{side}: the K1 device arrays disagree on their row count: '
                      + ', '.join(f'{n}={r}' for n, r in sorted(rows.items())))
    return next(iter(rows.values()))


# ------------------------------------------------------------------------------------------------ comparison

def _validate(tables, side, manifest):
    """One side's admission, before any comparison: the manifest's leaves (check_manifest), no empty (zero-byte)
    leaf, the species axis at the manifest's row count on every leaf the manifest puts on it (padding row 0
    plus at least one species), a calculator K1 class table on that axis, and every leaf of the manifest's whole shape.
    Returns the species row count."""
    check_manifest(tables, manifest, side)
    for family in FAMILIES:
        empty = sorted(name for name, value in tables[family].items() if value.nbytes == 0)
        if empty:
            raise Refused(f'{side}: empty required leaves in the {family} family (0 bytes): ' + ', '.join(empty[:8]))
    count = _species_rows(tables, side)
    axis = manifest['species_axis']
    if count < 2 or count != axis['rows']:
        raise Refused(f'{side}: a species axis of {count} rows (the manifest\'s is {axis["rows"]}: padding row 0 and the '
                      'source species); a zero-length species axis is not a measurement')
    for key in axis['leaves']:
        family, name = key.split(':', 1)
        value = tables[family].get(name)
        if value is None:
            raise Refused(f'{side}: {key}, a leaf on the species axis, is missing')
        if not value.ndim or value.shape[0] != count:
            raise Refused(f'{side}: {key} is {list(value.shape)}, not on the {count}-row species axis')
    classes = [name for name, value in tables['calculator'].items()
               if name.startswith(K1_CALCULATOR_PREFIX) and value.ndim and value.shape[0] == count]
    if not classes:
        raise Refused(f'{side}: no calculator K1 class table on the {count}-row species axis')
    reshaped = [f'{family}:{name} is {list(value.shape)}, the manifest says {manifest["leaves"][family][name]["shape"]}'
                for family in FAMILIES for name, value in sorted(tables[family].items())
                if list(value.shape) != manifest['leaves'][family][name]['shape']]
    if reshaped:
        raise Refused(f'{side}: leaves of other dimensions than the manifest\'s: ' + '; '.join(reshaped[:8]))
    return count


def compare_leaf(x, y):
    """(kinds, differing bytes, first differing byte or None, compared bytes) of two leaves, judged on their ORIGINAL
    shapes and dtypes: kinds holds 'dtype', 'shape' (rank included: () against (1,) differs) and 'bytes'."""
    import numpy as np
    x, y = np.asarray(x), np.asarray(y)
    kinds = []
    if x.dtype != y.dtype:
        kinds.append('dtype')
    if x.shape != y.shape:
        kinds.append('shape')
    bx, by = np.ascontiguousarray(x).reshape(-1).view(np.uint8), np.ascontiguousarray(y).reshape(-1).view(np.uint8)
    if bx.size != by.size:
        differing, first = max(bx.size, by.size), None
    else:
        unequal = bx != by
        differing = int(np.count_nonzero(unequal))
        first = int(np.argmax(unequal)) if differing else None
    if differing:
        kinds.append('bytes')
    return kinds, differing, first, int(bx.size)


def compare(base, head, *, manifest=None, examples=10):
    """The 'tables' profile's report on two dumps' tables ({family: {path: array}}): per family the leaves and bytes
    compared and the leaves and bytes that differ, the K1 family on its own, every differing leaf (``differing``) and
    the first ``examples`` of them located (``differences``). Refuses unless each side, on its own, carries exactly the
    manifest's leaves with their ranks, dtypes and shapes, nonempty, on the manifest's species axis (``_validate``), and
    the two sides measure a nonzero number of bytes. The gate adds the commits, trees and simulator to the report."""
    import numpy as np
    manifest = manifest if manifest is not None else load_manifest()
    rows = (_validate(base, 'base', manifest), _validate(head, 'head', manifest))
    if rows[0] != rows[1]:
        raise Refused(f'the K1 row counts differ ({rows[0]} vs {rows[1]})')
    families, differing_leaves, differences, measured_leaves, shapes = {}, [], [], {}, {}
    k1 = dict(leaves=0, rows=int(rows[0]), bytes=0, differing_leaves=0, differing_bytes=0)
    for family in FAMILIES:
        summary = dict(leaves=0, bytes=0, differing_leaves=0, differing_bytes=0)
        measured_leaves[family], shapes[family] = {}, {}
        for name in sorted(base[family]):
            x, y = base[family][name], head[family][name]
            kinds, differing, first, size = compare_leaf(x, y)
            measured_leaves[family][name] = size
            shapes[family][name] = [int(n) for n in np.shape(x)]
            summary['leaves'] += 1
            summary['bytes'] += size
            if kinds:
                summary['differing_leaves'] += 1
                summary['differing_bytes'] += differing
                differing_leaves.append(dict(family=family, path=name, kinds=kinds, differing_bytes=differing,
                                             base_shape=[int(n) for n in np.shape(x)],
                                             head_shape=[int(n) for n in np.shape(y)]))
                if len(differences) < examples:
                    entry = None
                    if first is not None and x.itemsize and x.ndim:
                        entry = [int(i) for i in np.unravel_index(first // x.itemsize, x.shape)]
                    differences.append(dict(family=family, path=name, kinds=kinds, differing_bytes=differing,
                                            entry=entry, base=f'{x.dtype}{list(x.shape)}', head=f'{y.dtype}{list(y.shape)}'))
            if is_k1(family, name):
                k1['leaves'] += 1
                k1['bytes'] += size
                k1['differing_leaves'] += 1 if kinds else 0
                k1['differing_bytes'] += differing
        families[family] = summary
    measured = sum(f['bytes'] for f in families.values())
    if measured == 0:
        raise Refused('zero bytes compared; a comparison of nothing is not a measurement')
    leaves = sum(f['leaves'] for f in families.values())
    report = dict(profile='tables', manifest_version=manifest['version'], leaves=leaves, bytes=measured,
                  differing_leaves=len(differing_leaves), identical=leaves > 0 and not differing_leaves,
                  families=families, k1=k1, differing=differing_leaves, examples=examples, differences=differences,
                  measured=measured_leaves, shapes=shapes)
    return report


def text(report):
    lines = [f"{report['leaves']} table leaves compared (tables profile, manifest version {report['manifest_version']}), "
             f"{report['bytes']} bytes; {report['differing_leaves']} differ."]
    for family, f in report['families'].items():
        lines.append(f"  {family}: {f['leaves']} leaves, {f['bytes']} bytes; {f['differing_leaves']} leaves and "
                     f"{f['differing_bytes']} bytes differ")
    k = report['k1']
    lines.append(f"  K1 device arrays: {k['leaves']} leaves over {k['rows']} rows, {k['bytes']} bytes; "
                 f"{k['differing_leaves']} leaves differ")
    for d in report['differences']:
        lines.append(f'  difference: {d}')
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ two trees

def dump_tree(tree, out, *, simulator_root, python=None, timeout=3600):
    """Build ``tree``'s tables in a fresh interpreter (this file run by path, ``tree`` first on the import path, a
    temporary home and cache directory of its own, the simulator checkout verified against the registered April pin)
    and save them to ``out``. Returns the child's account: its leaf counts, build mode, and the first-party modules
    it loaded from the tree (check_origins). Refuses (Refused) a child that fails, times out, prints no account, or
    (in pre-guard-compat mode) disagrees with the registered April input literals."""
    from gpu_engine import table_gate_fixture
    tree = Path(tree).resolve()
    try:
        sim = table_gate_fixture.verify_april_simulator_root(simulator_root)
    except table_gate_fixture.RegressionFixtureError as error:
        raise Refused(str(error)) from error
    mode = tree_build_mode(tree)
    with tempfile.TemporaryDirectory() as home:
        env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'JAX_COMPILATION'))}
        env.update(PYTHONPATH=os.pathsep.join([str(tree / 'src'), str(tree)]), HOME=home, XDG_CACHE_HOME=home,
                   TMPDIR=home, JAX_ENABLE_COMPILATION_CACHE='false', JAX_PLATFORMS=env.get('JAX_PLATFORMS', 'cpu'),
                   POKEZERO_SHOWDOWN_ROOT=sim['root'], PYTHONDONTWRITEBYTECODE='1')
        try:
            p = subprocess.run([python or sys.executable, '-B', str(Path(__file__).resolve()), 'dump', str(out), '--tree',
                                str(tree), '--mode', mode], cwd=str(tree), env=env, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise Refused(f'building the tables of {tree} timed out after {timeout} s') from error
    if p.returncode != 0:
        raise Refused(f'building the tables of {tree} failed (exit {p.returncode}):\n{p.stderr[-3000:]}')
    try:
        account = json.loads(p.stdout.strip().splitlines()[-1])
        if not (isinstance(account, dict) and isinstance(account.get('origins'), dict) and account['origins']):
            raise ValueError('no origins')
    except (ValueError, IndexError) as error:
        raise Refused(f'building the tables of {tree} printed no account of its imports ({error})') from error
    if account.get('mode') != mode:
        raise Refused(f'building the tables of {tree} reported mode {account.get("mode")!r}, expected {mode!r}')
    if mode == BUILD_MODE_PRE_GUARD:
        try:
            table_gate_fixture.verify_pre_guard_input_digests(
                account.get('input_digests'), profile_name=table_gate_fixture.PROFILE_TABLES)
        except table_gate_fixture.RegressionFixtureError as error:
            raise Refused(f'pre-guard base {tree}: {error}') from error
    return account


def manifest_of_trees(base_tree, head_tree):
    """The manifest leg 1 compares two materialised trees under: the head's committed one (a head that carries none
    refuses). A base whose own manifest lists other leaves is refused: a layout change needs its mapping proved entry
    for entry, which the identity profile does not do."""
    head_manifest = Path(head_tree) / 'gpu_engine' / MANIFEST.name
    if not head_manifest.is_file():
        raise Refused('the head commit carries no leaf manifest (gpu_engine/table_gate_manifest.json)')
    manifest = load_manifest(head_manifest)
    base_manifest = Path(base_tree) / 'gpu_engine' / MANIFEST.name
    if base_manifest.is_file() and load_manifest(base_manifest)['leaves'] != manifest['leaves']:
        raise Refused(f'the base commit\'s manifest (version {load_manifest(base_manifest)["version"]}) lists other leaves '
                      f'than the head\'s (version {manifest["version"]}): a layout change; its mapping must be proved '
                      'entry for entry, which the identity profile does not do')
    return manifest


def build_trees(base_tree, head_tree, *, simulator_root):
    """Leg 1's builds: (base tables, head tables, {side: first-party modules loaded per package}), each tree's tables
    built in its own interpreter (dump_tree) from the folders the gate materialised, against the simulator checkout the
    gate was given."""
    if not simulator_root:
        raise Refused('no simulator root')
    accounts = {}
    with tempfile.TemporaryDirectory(prefix='table-gate-dumps-') as scratch:
        for side, tree in (('base', base_tree), ('head', head_tree)):
            accounts[side] = dump_tree(tree, Path(scratch) / f'{side}-tables.npz', simulator_root=simulator_root)['origins']
        (base, _), (head, _) = load(Path(scratch) / 'base-tables.npz'), load(Path(scratch) / 'head-tables.npz')
    return base, head, accounts


# ------------------------------------------------------------------------------------------------ the build child

# Import names that are first-party whatever the tree holds; check_origins adds every package or module the tree itself
# provides at its top or under src/.
FIRST_PARTY = ('pokezero', 'gpu_engine', 'scripts')
REQUIRED = ('pokezero', 'gpu_engine')     # the build imports both; a build that loaded neither measured nothing


def first_party_names(tree):
    """The top-level import names a tree provides: FIRST_PARTY, every folder directly under the tree or under its
    src/ that holds a Python file, and every Python file there."""
    tree = Path(tree)
    names = set(FIRST_PARTY)
    for top in (tree / 'src', tree):
        if not top.is_dir():
            continue
        for entry in top.iterdir():
            if entry.name.startswith('.') or entry.is_symlink():
                continue
            if entry.is_dir() and entry.name.isidentifier() and any(entry.glob('*.py')):
                names.add(entry.name)
            elif entry.is_file() and entry.suffix == '.py' and entry.stem.isidentifier():
                names.add(entry.stem)
    return names


def _inside(path, folder):
    try:
        Path(path).resolve().relative_to(folder)
        return True
    except (ValueError, OSError):
        return False


def check_origins(tree, modules=None, *, tool=None, required=REQUIRED):
    """After the build's imports: refuse unless every loaded module whose top-level name is first-party (first_party_names)
    came from inside ``tree`` (its ``__file__`` and every ``__path__`` entry), none came from nowhere on disk, and no
    module at all came from the checkout the tool runs from (``tool``, default this file's repository) unless that is
    the tree itself. ``__main__`` and this file (the tool's own code, trusted at the commit it runs from) are not
    counted. Returns {top-level name: modules
    loaded from the tree}; ``required`` names must each have one."""
    tree = Path(tree).resolve()
    tool = Path(__file__).resolve().parents[1] if tool is None else Path(tool).resolve()
    modules = sys.modules if modules is None else modules
    names = first_party_names(tree)
    counts, problems = {}, []
    this = Path(__file__).resolve()
    for name, module in sorted(modules.items()):
        file = getattr(module, '__file__', None)
        if module is None or name == '__main__' or (isinstance(file, str) and _inside(file, this.parent)
                                                    and Path(file).resolve() == this):
            continue
        top = name.partition('.')[0]
        places = [file] if isinstance(file, str) else []
        search = getattr(module, '__path__', None)
        if search is not None:
            try:
                places.extend(str(p) for p in search)
            except Exception:       # noqa: BLE001 - a __path__ that is not a list of folders (seen in third-party code)
                if top in names:
                    problems.append(f'{name}: a first-party module whose package path {search!r} cannot be read')
                    continue
        if top in names:
            if not places:
                problems.append(f'{name}: a first-party module loaded from nowhere on disk')
                continue
            outside = [p for p in places if not _inside(p, tree)]
            if outside:
                problems.append(f'{name}: a first-party module loaded from {outside[0]}, outside the materialised tree')
                continue
            counts[top] = counts.get(top, 0) + 1
        elif tool != tree:
            inside_tool = [p for p in places if _inside(p, tool) and not _inside(p, tree)]
            if inside_tool:
                problems.append(f'{name}: loaded from {inside_tool[0]}, in the checkout the tool runs from')
    missing = [n for n in required if not counts.get(n)]
    if missing:
        problems.append('no first-party module loaded from the tree for ' + ', '.join(missing))
    if problems:
        raise Refused(f'{tree}: ' + '; '.join(problems[:12]))
    return counts


def _dump_main(argv):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--tree', required=True)
    parser.add_argument('--mode', choices=(BUILD_MODE_FIXTURE, BUILD_MODE_PRE_GUARD), default=None)
    args = parser.parse_args(argv)
    tree = Path(args.tree).resolve()
    detected = tree_build_mode(tree)
    mode = detected if args.mode is None else args.mode
    if mode != detected:
        raise Refused(f'{tree}: requested build mode {mode!r} does not match tree mode {detected!r}')
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [str(tree / 'src'), str(tree)] + [p for p in sys.path if p not in ('', here, str(tree / 'src'), str(tree))]
    root = os.environ['POKEZERO_SHOWDOWN_ROOT']
    with tempfile.TemporaryDirectory() as folder:
        tables, digests = _build_with_digests(root, folder, mode=mode)
    origins = check_origins(tree)
    save(args.out, tables)
    payload = dict(counts={f: len(g) for f, g in tables.items()}, origins=origins, mode=mode)
    if digests is not None:
        payload['input_digests'] = digests
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'dump':
        try:
            code = _dump_main(sys.argv[2:])
        except BaseException as error:     # noqa: BLE001 - any failure of the build child is a non-zero exit
            import traceback
            traceback.print_exc()
            print(f'refused: {type(error).__name__}: {error}', file=sys.stderr)
            code = 2
        sys.exit(code)
    raise SystemExit('usage: python gpu_engine/table_gate_tables.py dump OUT --tree TREE '
                     '(or python -m gpu_engine.table_gate_world gate BASE_COMMIT HEAD_COMMIT --simulator-root PATH)')
