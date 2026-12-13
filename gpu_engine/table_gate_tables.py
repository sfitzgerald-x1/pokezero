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


def build(showdown_root, folder):
    """{family: {path: numpy array}} of this interpreter's source tree (production calls only), each leaf of its
    original shape and dtype (host_array)."""
    import jax
    prepared, calc, catalog = build_production(showdown_root, folder)
    observation = {jax.tree_util.keystr(p): host_array(x) for p, x in jax.tree_util.tree_leaves_with_path(prepared.observation_tables)}
    return dict(observation=observation, calculator={k: host_array(v) for k, v in calc.items()},
                binding={'.binding': host_array(catalog.binding)})


def build_production(showdown_root, folder):
    """(prepared, calculator tables, encoder catalog) as the production calls return them, on device: what ``build``
    extracts the leaves from, and what the tests' independent oracle of the production shapes reads directly."""
    from dataclasses import replace
    import jax
    import numpy as np
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.generator_weights import SHOWDOWN_PIN, load_generator_weights
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.randbat_vocab import gen3_category_vocabulary
    from pokezero import set_posterior_tables as T, v5_calc_model as cm
    from pokezero.v5_contract import LabelVocabulary
    from pokezero.v5_model import V5ModelConfig
    from gpu_engine import public_belief, source_provenance, team_pool, v4_encoder, v5_device_backend
    folder = Path(folder)
    team_pool.generate(folder / 'teams.npz', teams=CANDIDATE_TEAMS, seed_start=TEAM_SEED, node='node',
                       showdown_root=showdown_root, source_commit_label=SHOWDOWN_PIN)
    pool = source_provenance.load_constructor_pool(folder / 'teams.npz')
    source = load_gen3_randbat_source_cached(showdown_root)
    dex = load_showdown_dex_cached(showdown_root)
    vocabulary = gen3_category_vocabulary(showdown_root, include_feature_pack_v4=True)
    contract = replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary,
                                         checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks())
    prepared = v5_device_backend.prepare(catalog, source, pool, source_commit='0' * 40)
    table = load_generator_weights(source)
    k1 = T.build(source, dex, T.k1_prior(source, table=table), table=table)
    labels = LabelVocabulary('a' * 64, ('tackle',), (('snorlax', 1),))
    config = V5ModelConfig(vocabulary.size, _vocab_sha(vocabulary), labels, arm='B', width=WIDTH, layers=1,
                           attention_heads=4, expert_width=WIDTH, value_hidden=(WIDTH, WIDTH))
    path = folder / 'vocabulary.json'
    path.write_text(json.dumps(dict(tokens=list(vocabulary.tokens))))
    document = dict(category_vocabulary=dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                    showdown=dict(root=showdown_root, commit=SHOWDOWN_PIN))
    calc, _, _ = cm.build(document, config, k1, set_posterior_law=3)
    return prepared, calc, catalog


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
    dtype, shape, class}}}}. Refuses a file that is not one."""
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
            ok = isinstance(entry, dict) and set(entry) == {'rank', 'dtype', 'class', 'shape'}
            shape = entry.get('shape') if ok else None
            ok = ok and isinstance(shape, list) and all(isinstance(n, int) and not isinstance(n, bool) and n > 0
                                                        for n in shape) and entry['rank'] == len(shape)
            try:
                ok = ok and np.dtype(entry['dtype']).itemsize > 0
            except TypeError:
                ok = False
            if not ok:
                problems.append(f'{family}:{name}: {entry!r} is not a leaf entry (rank, dtype, class and a whole shape of '
                                'positive dimensions at that rank)')
    for key in axis['leaves']:
        family, _, name = str(key).partition(':')
        entry = leaves.get(family, {}).get(name)
        if not (isinstance(entry, dict) and entry.get('shape') and entry['shape'][0] == axis['rows']):
            problems.append(f'{key}: listed on the {axis["rows"]}-row species axis, but its manifest shape is not')
    if problems:
        raise Refused(f'{path}: ' + '; '.join(problems[:12]))
    return manifest


def make_manifest(tables, *, version, contract, mapping, previous=None):
    """A leaf manifest of ``tables`` (one tree's dump): every leaf's path, rank, dtype, whole shape and class
    (table_gate_rule.leaf_class, an advisory annotation), and the leaves whose axis 0 is the K1 source species axis. A layout change writes the
    next version with this and states, in ``mapping``, what each leaf of the previous version became."""
    from gpu_engine import table_gate_rule as rule
    rows = _species_rows(tables, 'this tree')
    leaves, unclassified = {}, []
    for family in FAMILIES:
        leaves[family] = {}
        for name, value in sorted(tables[family].items()):
            kind = rule.leaf_class(family, name)
            if kind is None:
                unclassified.append(f'{family}:{name}')
            leaves[family][name] = dict(rank=int(value.ndim), dtype=str(value.dtype), shape=[int(n) for n in value.shape],
                                        **{'class': kind})
    if unclassified:
        raise Refused('leaves the rule does not classify: ' + ', '.join(unclassified))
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
    temporary home and cache directory of its own, the simulator checkout given explicitly) and save them to ``out``.
    Returns the child's account: its leaf counts and the first-party modules it loaded from the tree (check_origins).
    Refuses (Refused) a child that fails, times out or prints no account."""
    tree = Path(tree).resolve()
    with tempfile.TemporaryDirectory() as home:
        env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'JAX_COMPILATION'))}
        env.update(PYTHONPATH=os.pathsep.join([str(tree / 'src'), str(tree)]), HOME=home, XDG_CACHE_HOME=home,
                   TMPDIR=home, JAX_ENABLE_COMPILATION_CACHE='false', JAX_PLATFORMS=env.get('JAX_PLATFORMS', 'cpu'),
                   POKEZERO_SHOWDOWN_ROOT=str(simulator_root), PYTHONDONTWRITEBYTECODE='1')
        try:
            p = subprocess.run([python or sys.executable, '-B', str(Path(__file__).resolve()), 'dump', str(out), '--tree',
                                str(tree)], cwd=str(tree), env=env, capture_output=True, text=True, timeout=timeout)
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
    args = parser.parse_args(argv)
    tree = Path(args.tree).resolve()
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [str(tree / 'src'), str(tree)] + [p for p in sys.path if p not in ('', here, str(tree / 'src'), str(tree))]
    root = os.environ['POKEZERO_SHOWDOWN_ROOT']
    with tempfile.TemporaryDirectory() as folder:
        tables = build(root, folder)
    origins = check_origins(tree)
    save(args.out, tables)
    print(json.dumps(dict(counts={f: len(g) for f, g in tables.items()}, origins=origins), sort_keys=True))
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
