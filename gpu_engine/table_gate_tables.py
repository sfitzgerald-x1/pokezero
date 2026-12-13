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
(gpu_engine/table_gate_manifest.json, versioned): exactly its leaf paths per family, each with its rank and dtype; every
leaf nonempty (no zero-byte leaf, family or measurement); the leaves on the source species axis at the manifest's row
count. A layout change that adds, removes or reshapes a leaf changes the manifest in its diff, with a mapping from the
previous version's leaves; this profile compares two trees under one manifest and refuses two that disagree.

Each tree is built in its own interpreter, from its own source, with its own temporary home and caches: this file is
run by path with the tree first on the import path, and it imports production modules only (no other gate module), so
a base tree that predates the gate is built by its own code. The build is the table gate's: the champion contract's
masks with self_moves and set-posterior law 3, over a team bank from the pinned generator (the vocabulary the tables
are compiled for). CPU only; no engine step.

    python -m gpu_engine.table_gate_world tables BASE_TREE HEAD_TREE [--json REPORT.json]

exits 0 when every leaf is identical, 1 on any difference (bytes, shape or dtype) and 2 when it refuses: a side whose
leaves are not the manifest's (a leaf missing, extra, or of another rank or dtype, even when both sides agree), an empty
leaf or family or a zero-byte measurement, a species axis of another length than the manifest's, or K1 arrays whose row
counts disagree. The report names the two trees compared (``trees``: each tree's git tree id; a tree must be a git
checkout whose tracked files are unchanged and that has no untracked file, so its contents are exactly that tree),
the bytes of every leaf measured (``measured``), each differing leaf, how it differs and its first differing entry,
and its ``value_rule`` lists the differing leaves that require the full gate (table_gate_rule.value_rule; the trigger
admits a report only when it is structurally valid, table_gate_rule.check_report).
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
    dtype, class}}}}. Refuses a file that is not one."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f'no leaf manifest at {path}')
    return _manifest(json.loads(path.read_text()), path)


def manifest_of_revision(repo, revision):
    """The leaf manifest committed in a revision of the repository at ``repo`` (read with git show)."""
    p = subprocess.run(['git', '-C', str(repo), 'show', f'{revision}:gpu_engine/{MANIFEST.name}'], capture_output=True)
    if p.returncode != 0:
        raise Refused(f'no leaf manifest in revision {revision}')
    return _manifest(json.loads(p.stdout), f'{revision}:gpu_engine/{MANIFEST.name}')


def _manifest(manifest, path):
    if not isinstance(manifest, dict) or manifest.get('schema') != MANIFEST_SCHEMA or not isinstance(manifest.get('version'), int):
        raise Refused(f'{path}: not a versioned table-gate leaf manifest')
    leaves = manifest.get('leaves') or {}
    if set(leaves) != set(FAMILIES) or not all(leaves[f] for f in FAMILIES):
        raise Refused(f'{path}: the manifest must list leaves for each of the families ' + ', '.join(FAMILIES))
    return manifest


def make_manifest(tables, *, version, contract, mapping, previous=None):
    """A leaf manifest of ``tables`` (one tree's dump): every leaf's path, rank, dtype and class
    (table_gate_rule.leaf_class), and the leaves whose axis 0 is the K1 source species axis. A layout change writes the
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
            leaves[family][name] = dict(rank=int(value.ndim), dtype=str(value.dtype), **{'class': kind})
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
    plus at least one species), and a calculator K1 class table on that axis. Returns the species row count."""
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


def compare(base, head, *, manifest=None, examples=10, trees=None):
    """The 'tables' profile's report on two dumps' tables ({family: {path: array}}): per family the leaves and bytes
    compared and the leaves and bytes that differ, the K1 family on its own, every differing leaf (``differing``), the
    first ``examples`` of them located (``differences``), and the leaves that require the full gate (``value_rule``).
    Refuses unless each side, on its own, carries exactly the manifest's leaves with their ranks and dtypes, nonempty,
    on the manifest's species axis (``_validate``), and the two sides measure a nonzero number of bytes. ``trees``
    ({base, head}: the tree ids compared, tree_identity) is recorded in the report; the trigger requires it."""
    import numpy as np
    from gpu_engine import table_gate_rule as rule
    manifest = manifest if manifest is not None else load_manifest()
    rows = (_validate(base, 'base', manifest), _validate(head, 'head', manifest))
    if rows[0] != rows[1]:
        raise Refused(f'the K1 row counts differ ({rows[0]} vs {rows[1]})')
    families, differing_leaves, differences, measured_leaves = {}, [], [], {}
    k1 = dict(leaves=0, rows=int(rows[0]), bytes=0, differing_leaves=0, differing_bytes=0)
    for family in FAMILIES:
        summary = dict(leaves=0, bytes=0, differing_leaves=0, differing_bytes=0)
        measured_leaves[family] = {}
        for name in sorted(base[family]):
            x, y = base[family][name], head[family][name]
            kinds, differing, first, size = compare_leaf(x, y)
            measured_leaves[family][name] = size
            summary['leaves'] += 1
            summary['bytes'] += size
            if kinds:
                summary['differing_leaves'] += 1
                summary['differing_bytes'] += differing
                differing_leaves.append(dict(family=family, path=name, kinds=kinds, differing_bytes=differing))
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
                  families=families, k1=k1, differing=differing_leaves, differences=differences, measured=measured_leaves,
                  trees=dict(trees) if trees is not None else None)
    report['value_rule'] = rule.value_rule(report, manifest)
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
    if report['value_rule']:
        lines.append('  VALUE rule: the full gate is required for ' + ', '.join(sorted(report['value_rule'])))
    else:
        lines.append('  VALUE rule: no fold-read or unclassified leaf differs')
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ two trees

def dump_tree(tree, out, *, showdown_root, python=None, timeout=3600):
    """Build ``tree``'s tables in a fresh interpreter (this file run by path, ``tree`` first on the import path, a
    temporary home and cache directory of its own) and save them to ``out``."""
    tree = Path(tree).resolve()
    with tempfile.TemporaryDirectory() as home:
        env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'JAX_COMPILATION'))}
        env.update(PYTHONPATH=os.pathsep.join([str(tree / 'src'), str(tree)]), HOME=home, XDG_CACHE_HOME=home,
                   TMPDIR=home, JAX_ENABLE_COMPILATION_CACHE='false', JAX_PLATFORMS=env.get('JAX_PLATFORMS', 'cpu'),
                   POKEZERO_SHOWDOWN_ROOT=str(showdown_root), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.run([python or sys.executable, '-B', str(Path(__file__).resolve()), 'dump', str(out), '--tree', str(tree)],
                           cwd=str(tree), env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f'building the tables of {tree} failed:\n{p.stderr[-3000:]}')
    return json.loads(p.stdout.strip().splitlines()[-1])


def tree_identity(tree):
    """The git tree id of a source tree: the tree of its checkout's HEAD, admitted only when its contents are exactly
    that tree (no tracked file changed, no untracked file, and no ignored Python file, which the import path could
    reach). Refuses a folder that is not such a checkout: a report must name the trees it compared."""
    tree = Path(tree)
    def git(*args):
        p = subprocess.run(['git', '-C', str(tree), *args], capture_output=True)
        if p.returncode != 0:
            raise Refused(f'{tree}: not a git checkout whose tree can be named ({p.stderr.decode(errors="replace").strip()[-200:]})')
        return p.stdout
    top = Path(git('rev-parse', '--show-toplevel').decode().strip()).resolve()
    if top != tree.resolve():
        raise Refused(f'{tree}: not the top of a git checkout ({top} is)')
    status = git('status', '--porcelain=v1', '-z', '--untracked-files=all', '--ignored=traditional').decode(errors='replace')
    entries = [e for e in status.split('\0') if e]
    dirty = [e[3:] for e in entries if not e.startswith('!! ')]
    ignored = [e[3:] for e in entries if e.startswith('!! ') and e.endswith('.py')]
    if dirty or ignored:
        raise Refused(f'{tree}: its files are not its HEAD tree ({len(dirty)} changed or untracked, {len(ignored)} ignored '
                      'Python files: ' + ', '.join((dirty + ignored)[:6]) + ')')
    return git('rev-parse', '--verify', 'HEAD^{tree}').decode().strip()


def compare_trees(base_tree, head_tree, *, showdown_root, folder=None):
    """The 'tables' profile on two source trees: each built in its own interpreter, then compared (``compare``) under
    the head tree's manifest (this tree's when the head carries none). A base tree whose own manifest lists other
    leaves is refused: a layout change needs its mapping proved entry for entry, which this profile does not do. Each
    tree must be a git checkout whose contents are its HEAD tree (tree_identity), checked before and after its build;
    the report names both trees."""
    head_manifest = Path(head_tree) / 'gpu_engine' / MANIFEST.name
    manifest = load_manifest(head_manifest if head_manifest.is_file() else MANIFEST)
    base_manifest = Path(base_tree) / 'gpu_engine' / MANIFEST.name
    if base_manifest.is_file() and load_manifest(base_manifest)['leaves'] != manifest['leaves']:
        raise Refused(f'the base tree\'s manifest (version {load_manifest(base_manifest)["version"]}) lists other leaves '
                      f'than the head\'s (version {manifest["version"]}): a layout change; its mapping must be proved '
                      'entry for entry, which the identity profile does not do')
    trees = dict(base=tree_identity(base_tree), head=tree_identity(head_tree))
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(folder or scratch)
        dump_tree(base_tree, folder / 'base-tables.npz', showdown_root=showdown_root)
        dump_tree(head_tree, folder / 'head-tables.npz', showdown_root=showdown_root)
        (base, _), (head, _) = load(folder / 'base-tables.npz'), load(folder / 'head-tables.npz')
    if dict(base=tree_identity(base_tree), head=tree_identity(head_tree)) != trees:
        raise Refused('a tree changed while its tables were built')
    return compare(base, head, manifest=manifest, trees=trees)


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
    commit = subprocess.run(['git', '-C', str(tree), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    save(args.out, tables, tree_commit=commit)
    print(json.dumps(dict(counts={f: len(g) for f, g in tables.items()}, tree_commit=commit), sort_keys=True))
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'dump':
        sys.exit(_dump_main(sys.argv[2:]))
    raise SystemExit('usage: python gpu_engine/table_gate_tables.py dump OUT --tree TREE '
                     '(or python -m gpu_engine.table_gate_world tables BASE_TREE HEAD_TREE)')
