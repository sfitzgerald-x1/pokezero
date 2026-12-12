"""The table gate's 'tables' profile ("leg 1"): the compiled tables of two source trees compared entry for entry.

A layout change must leave every compiled table the plain path reads unchanged (or state the exact mapping and prove
it entry for entry). This compares, by path, shape, dtype and bytes, the base tree's and the head tree's:

- every leaf of the prepared observation tables (v5_device_backend.prepare's observation_tables: the encoder's tables
  and the belief tables inside them);
- every leaf of the v5 calculator tables (v5_calc_model.build over the frozen K1 payload);
- the K1 device arrays (the belief tables' law_valid, law_logp, law_p1 and law_count, and the calculator's K1 class
  tables, ``k.*``), over every row including padding row 0; a family of the two above, reported on its own. The four
  law arrays must agree on their row count (the source species axis plus padding row 0), and calculator class tables
  on that axis must exist; the class tables on other axes (e.g. the class axis) are compared all the same;
- the v4 encoder catalog's binding.

Each tree is built in its own interpreter, from its own source, with its own temporary home and caches: this file is
run by path with the tree first on the import path, and it imports production modules only (no other gate module), so
a base tree that predates the gate is built by its own code. The build is the table gate's: the champion contract's
masks with self_moves and set-posterior law 3, over a team bank from the pinned generator (the vocabulary the tables
are compiled for). CPU only; no engine step.

    python -m gpu_engine.table_gate_world tables BASE_TREE HEAD_TREE [--json REPORT.json]

exits 0 when every leaf is identical, 1 on any difference (bytes, shape or dtype) and 2 when it refuses: a leaf
present on one side only, a family whose leaf count differs, zero leaves in a family, or K1 arrays whose row counts
disagree. A difference report names each differing leaf, how it differs and its first differing entry.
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

def build(showdown_root, folder):
    """{family: {path: numpy array}} of this interpreter's source tree (production calls only)."""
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
    host = lambda x: np.ascontiguousarray(np.asarray(jax.device_get(x)))
    observation = {jax.tree_util.keystr(p): host(x) for p, x in jax.tree_util.tree_leaves_with_path(prepared.observation_tables)}
    return dict(observation=observation, calculator={k: host(v) for k, v in calc.items()},
                binding={'.binding': host(catalog.binding)})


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


# ------------------------------------------------------------------------------------------------ comparison

def _validate(tables, side):
    for family in FAMILIES:
        if not tables.get(family):
            raise Refused(f'{side}: zero leaves in the {family} family; a comparison of nothing is not a measurement')
    extra = sorted(set(tables) - set(FAMILIES))
    if extra:
        raise Refused(f'{side}: unknown families: ' + ', '.join(extra))
    law = {name: tables['observation'][name] for name in K1_OBSERVATION if name in tables['observation']}
    if len(law) != len(K1_OBSERVATION):
        raise Refused(f'{side}: the K1 device arrays are missing (' + ', '.join(sorted(set(K1_OBSERVATION) - set(law))) + ')')
    rows = {name: value.shape[0] if value.ndim else None for name, value in law.items()}
    if len(set(rows.values())) != 1 or None in rows.values():
        raise Refused(f'{side}: the K1 device arrays disagree on their row count: '
                      + ', '.join(f'{n}={r}' for n, r in sorted(rows.items())))
    count = next(iter(rows.values()))
    classes = [name for name, value in tables['calculator'].items()
               if name.startswith(K1_CALCULATOR_PREFIX) and value.ndim and value.shape[0] == count]
    if not classes:
        raise Refused(f'{side}: no calculator K1 class table on the {count}-row species axis')
    return count


def compare(base, head, *, examples=10):
    """The 'tables' profile's report on two dumps' tables ({family: {path: array}}): per family the leaves and bytes
    compared and the leaves and bytes that differ, the K1 family on its own, and each differing leaf (its family, path,
    kind of difference and first differing entry). Refuses unless both sides carry the same leaves, every family is
    nonempty and the K1 arrays agree on their rows."""
    import numpy as np
    rows = (_validate(base, 'base'), _validate(head, 'head'))
    if rows[0] != rows[1]:
        raise Refused(f'the K1 row counts differ ({rows[0]} vs {rows[1]})')
    for family in FAMILIES:
        a, b = set(base[family]), set(head[family])
        if a != b:
            raise Refused(f'{family}: leaf sets differ ({len(a)} vs {len(b)} leaves): only in base '
                          + ', '.join(sorted(a - b)[:5]) + '; only in head ' + ', '.join(sorted(b - a)[:5]))
    families, differences = {}, []
    k1 = dict(leaves=0, rows=int(rows[0]), bytes=0, differing_leaves=0, differing_bytes=0)
    for family in FAMILIES:
        summary = dict(leaves=0, bytes=0, differing_leaves=0, differing_bytes=0)
        for name in sorted(base[family]):
            x, y = np.ascontiguousarray(base[family][name]), np.ascontiguousarray(head[family][name])
            kinds = []
            if x.dtype != y.dtype:
                kinds.append('dtype')
            if x.shape != y.shape:
                kinds.append('shape')
            bx, by = x.reshape(-1).view(np.uint8), y.reshape(-1).view(np.uint8)
            if bx.size != by.size:
                differing = max(bx.size, by.size)
                first = None
            else:
                unequal = bx != by
                differing = int(np.count_nonzero(unequal))
                first = int(np.argmax(unequal)) if differing else None
            if differing:
                kinds.append('bytes')
            summary['leaves'] += 1
            summary['bytes'] += int(bx.size)
            if kinds:
                summary['differing_leaves'] += 1
                summary['differing_bytes'] += differing
                if len(differences) < examples:
                    entry = None
                    if first is not None and x.itemsize and x.ndim:
                        entry = [int(i) for i in np.unravel_index(first // x.itemsize, x.shape)]
                    differences.append(dict(family=family, path=name, kinds=kinds, differing_bytes=differing,
                                            entry=entry, base=f'{x.dtype}{list(x.shape)}', head=f'{y.dtype}{list(y.shape)}'))
            if is_k1(family, name):
                k1['leaves'] += 1
                k1['bytes'] += int(bx.size)
                k1['differing_leaves'] += 1 if kinds else 0
                k1['differing_bytes'] += differing
        families[family] = summary
    leaves = sum(f['leaves'] for f in families.values())
    differing = sum(f['differing_leaves'] for f in families.values())
    return dict(profile='tables', leaves=leaves, differing_leaves=differing, identical=leaves > 0 and differing == 0,
                families=families, k1=k1, differences=differences)


def text(report):
    lines = [f"{report['leaves']} table leaves compared (tables profile); {report['differing_leaves']} differ."]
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


def compare_trees(base_tree, head_tree, *, showdown_root, folder=None):
    """The 'tables' profile on two source trees: each built in its own interpreter, then compared (``compare``)."""
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(folder or scratch)
        dump_tree(base_tree, folder / 'base-tables.npz', showdown_root=showdown_root)
        dump_tree(head_tree, folder / 'head-tables.npz', showdown_root=showdown_root)
        (base, _), (head, _) = load(folder / 'base-tables.npz'), load(folder / 'head-tables.npz')
        return compare(base, head)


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
