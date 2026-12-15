"""Production-path negatives for the A2 consumed-object check (gpu_engine/a2_consumed_check.py).

Each negative mutates a copy of a REAL sealed run directory containing ``consumed.json``, ``consumed.jsonl``, and
``seal.json``, recomputes ``unit_digest`` / ``unit_digests`` and re-seals through ``observation_parity_gate.seal_run``
where the fault must reach a semantic verifier check (a stale seal is its own negative), runs
``a2_consumed_check.verify_consumed``, and asserts the EXACT refusal/finding code(s).

Usage:
    python -B -m gpu_engine.a2_consumed_mutations RUN --route declared --units pair:3 --registration REG
    python -B -m gpu_engine.a2_consumed_mutations --produce-declared OUT_DIR --pool POOL --bridge-rows ROWS \\
        --recipe RECIPE --showdown-root ROOT --node NODE --registration REG [--pair 3] [--max-steps 2]
"""
import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import a2_consumed_check as CC
from . import a2_evaluate as E
from . import a2_schema as S


def _reseal(run):
    from .observation_parity_gate import seal_run
    seal_path = run / 'seal.json'
    if seal_path.exists():
        seal_path.unlink()
    seal_run(run)


def _load_run(run):
    return S.loads((run / 'consumed.json').read_text(encoding='utf-8'))


def _load_units(run):
    return [S.loads(line) for line in (run / 'consumed.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]


def _save(run, run_rec, unit_recs, *, rebind_digests=True, reseal=True):
    if rebind_digests:
        digests = {}
        for rec in unit_recs:
            rec['unit_digest'] = CC.unit_record_digest(rec)
            digests[rec['unit']] = rec['unit_digest']
        run_rec['unit_digests'] = digests
    (run / 'consumed.jsonl').write_text(''.join(S.dumps(r) for r in unit_recs), encoding='utf-8')
    (run / 'consumed.json').write_text(S.dumps(run_rec), encoding='utf-8')
    if reseal:
        _reseal(run)


# ------------------------------------------------------------------------------------------- mutations (real output)

def mut_zero_items(run):
    """Vacuous zero-item receipt: items={}, expected_items=[]. Must fail CONSUMED_ZERO_ITEMS."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    run_rec['items'] = {}
    run_rec['expected_items'] = []
    _save(run, run_rec, unit_recs)


def mut_missing_law_table(run):
    """Absent D law tables: prior.d_tables evidence has tables_present=False and null sha256. Must fail
    CONSUMED_MISSING_LAW_TABLES."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    run_rec['items']['prior.d_tables'] = dict(
        evidence=dict(law=3, tables_present=False, sha256=None, independent_sha256=None,
                      arrays_present=[], shapes={}),
        detail=None,
    )
    for rec in unit_recs:
        for ev in rec['use_events']:
            if ev['reader'] == 'D' and isinstance(ev.get('evidence'), dict):
                ev['evidence']['law_tables_sha256'] = None
    _save(run, run_rec, unit_recs)


def mut_substituted_wire_catalog(run):
    """Substituted wire catalog with identical vocabulary: w_factory, w_adapter, and per-unit W owners carry
    another 64-hex catalog digest while vocabulary_sha256 stays unchanged. Must fail
    CONSUMED_WIRE_CATALOG_SUBSTITUTED."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    fake_cat = 'e' * 64
    for key in ('catalog.w_factory', 'catalog.w_adapter'):
        if key in run_rec['items']:
            run_rec['items'][key]['evidence']['catalog_sha256'] = fake_cat
            run_rec['items'][key]['evidence']['same_object'] = False
    for rec in unit_recs:
        for wo in rec['w_owners']:
            wo['catalog_sha256'] = fake_cat
            if 'w.catalog' in wo['items']:
                wo['items']['w.catalog']['evidence']['catalog_sha256'] = fake_cat
        for ev in rec['use_events']:
            if ev['reader'] == 'W' and isinstance(ev.get('evidence'), dict):
                ev['evidence']['catalog_sha256'] = fake_cat
    _save(run, run_rec, unit_recs)


def mut_verifier_use_event(run):
    """A use event coming from the verifier (origin='verifier', verifier call site) instead of the actual
    consuming reader/adapter. Must fail CONSUMED_VERIFIER_USE_EVENT."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    mutated = False
    for rec in unit_recs:
        if rec['use_events']:
            rec['use_events'][0]['origin'] = 'verifier'
            rec['use_events'][0]['site'] = 'a2_consumed_check.py:check_p_owner:700'
            mutated = True
            break
    if not mutated:
        raise RuntimeError('no use event to mutate')
    _save(run, run_rec, unit_recs)


def mut_duplicate_owner(run):
    """Duplicate (unit, 'p1') standing in for missing (unit, 'p2') while keeping total owner count unchanged.
    Must fail CONSUMED_DUPLICATE_OWNER and CONSUMED_MISSING_OWNER."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    mutated = False
    for rec in unit_recs:
        if len(rec['p_owners']) >= 2:
            rec['p_owners'][1] = copy.deepcopy(rec['p_owners'][0])
            mutated = True
            break
        if len(rec['w_owners']) >= 2:
            rec['w_owners'][1] = copy.deepcopy(rec['w_owners'][0])
            mutated = True
            break
    if not mutated:
        raise RuntimeError('no two-owner list to mutate')
    _save(run, run_rec, unit_recs)


def mut_p_law_prior_nonnull(run):
    """P claims K1 as its consumed law prior instead of honest NULL. Must fail CONSUMED_P_LAW_PRIOR_NONNULL."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    k1 = CC.REGISTERED_LINEAGE['k1_prior_sha256']
    if 'prior.p_null' in run_rec['items']:
        run_rec['items']['prior.p_null']['evidence']['law_prior_sha256'] = k1
    for rec in unit_recs:
        for po in rec['p_owners']:
            po['law_prior_sha256'] = k1
            if 'p.law_prior' in po['items']:
                po['items']['p.law_prior']['evidence']['law_prior_sha256'] = k1
        for ev in rec['use_events']:
            if ev['reader'] == 'P' and ev['kind'] == 'p_encode' and isinstance(ev.get('evidence'), dict):
                ev['evidence']['law_prior_sha256'] = k1
    _save(run, run_rec, unit_recs)


def mut_bad_process_chain(run):
    """Simulator child ancestor_chain does not trace to the producing process. Must fail CONSUMED_PROCESS_MISMATCH."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    for ch in run_rec['simulator_children']:
        ch['ancestor_chain'] = [dict(pid=ch['pid'], ppid=ch['ppid'], start_time=ch['start_time']),
                                dict(pid=999999, ppid=1, start_time='0')]
    for rec in unit_recs:
        for ch in rec['simulator_children']:
            ch['ancestor_chain'] = [dict(pid=ch['pid'], ppid=ch['ppid'], start_time=ch['start_time']),
                                    dict(pid=999999, ppid=1, start_time='0')]
    _save(run, run_rec, unit_recs)


def mut_extra_named_limit(run):
    """Unregistered extra named limit added. Must fail CONSUMED_NAMED_LIMITS."""
    run_rec, unit_recs = _load_run(run), _load_units(run)
    run_rec['named_limits'] = list(CC.NAMED_LIMITS) + ['unapproved_limit']
    _save(run, run_rec, unit_recs)


def mut_stale_seal(run):
    """Modify consumed.jsonl without re-sealing. Must fail CONSUMED_SEAL_UNBOUND."""
    path = run / 'consumed.jsonl'
    path.write_bytes(path.read_bytes() + b'\n')


# Every case: (name, mutator, required_codes_all_must_appear, routes_applicable)
CASES = (
    ('zero_items', mut_zero_items, {'CONSUMED_ZERO_ITEMS'}, ('declared', 'literal_L3', 'custom_P', 'guard_d_only')),
    ('missing_law_table', mut_missing_law_table, {'CONSUMED_MISSING_LAW_TABLES'}, ('declared', 'literal_L3', 'guard_d_only')),
    ('substituted_wire_catalog', mut_substituted_wire_catalog, {'CONSUMED_WIRE_CATALOG_SUBSTITUTED'}, ('declared', 'literal_L3')),
    ('verifier_use_event', mut_verifier_use_event, {'CONSUMED_VERIFIER_USE_EVENT'}, ('declared', 'literal_L3', 'custom_P', 'guard_d_only')),
    ('duplicate_owner', mut_duplicate_owner, {'CONSUMED_DUPLICATE_OWNER', 'CONSUMED_MISSING_OWNER'}, ('declared', 'literal_L3', 'custom_P')),
    ('p_law_prior_nonnull', mut_p_law_prior_nonnull, {'CONSUMED_P_LAW_PRIOR_NONNULL'}, ('declared', 'custom_P')),
    ('bad_process_chain', mut_bad_process_chain, {'CONSUMED_PROCESS_MISMATCH'}, ('declared', 'literal_L3', 'custom_P', 'guard_d_only')),
    ('extra_named_limit', mut_extra_named_limit, {'CONSUMED_NAMED_LIMITS'}, ('declared', 'literal_L3', 'custom_P', 'guard_d_only')),
    ('stale_seal', mut_stale_seal, {'CONSUMED_SEAL_UNBOUND'}, ('declared', 'literal_L3', 'custom_P', 'guard_d_only')),
)


def run_mutations(run_dir, *, units, route, registration):
    """Verify clean run passes, then mutate copies of ``run_dir`` and require every exact code."""
    reg = CC.load_registration(registration) if isinstance(registration, (str, Path)) else registration
    clean_f = E.Findings()
    clean_stats = CC.verify_consumed(run_dir, units=units, route=route, registration=reg, findings=clean_f)
    out = dict(clean=dict(passed=not clean_f.items, findings=clean_f.items[:20], stats=clean_stats))
    ok = not clean_f.items
    for name, fn, required_codes, routes in CASES:
        if route not in routes:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / 'run'
            shutil.copytree(run_dir, copy_dir)
            try:
                fn(copy_dir)
                f = E.Findings()
                CC.verify_consumed(copy_dir, units=units, route=route, registration=reg, findings=f)
                codes = sorted({x['code'] for x in f.items})
                hit = required_codes <= set(codes)
            except Exception as error:
                codes, hit = [f'{type(error).__name__}: {error}'], False
            out[name] = dict(codes=codes, expected=sorted(required_codes), passed=hit)
            ok = ok and hit
    return ok, out


# ------------------------------------------------------------------------------------------- real run generator

def produce_declared_run(out_dir, *, pool_path, bridge_rows_path, recipe_path, showdown_root, node_path,
                         registration_path, pair=3, max_steps=2):
    """Run one REAL declared bridge-pair prefix through production prepare_readers, BridgeWorker (D + W JaxBackend
    + P DeclaredSourceConfig + live Node simulator), Seal, write_consumed, and seal_run."""
    import numpy as np
    from . import observation_parity_gate as G
    from .a2_python_view import PythonOwner

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = str(Path(showdown_root).resolve())
    for var in CC.ROOT_VARIABLES:
        os.environ[var] = root
    G._ENGINE['eager'] = True

    with np.load(pool_path, allow_pickle=False) as z:
        metadata = json.loads(z['metadata_utf8'].tobytes())
        pool = {k: z[k] for k in z.files if k != 'metadata_utf8'}
    recipe = json.loads(Path(recipe_path).read_text(encoding='utf-8'))
    recipe.setdefault('set_source', 'sets-24c80eef')
    recipe.setdefault('mechanics_revision', metadata['source_commit_label'])
    bound = G.load_bridge_rows(bridge_rows_path)

    reg = CC.load_registration(registration_path)
    readers = G.prepare_readers(root, node_path, metadata, recipe)
    unit_name = f'pair:{pair}'

    def p_factory(rd, side, case):
        return PythonOwner(rd, side, case)

    with tempfile.TemporaryDirectory(prefix='a2-consumed-real-') as folder:
        from . import source_provenance
        constructor = (source_provenance.load_constructor_pool(pool_path), readers.source, readers.catalog.source)
        worker = G.BridgeWorker(readers, pool, pool_path, root, node_path, folder=folder,
                                constructor_source=constructor, step_limit=max_steps, python_owner=p_factory)
        try:
            # Ensure warm simulator Node child is launched before startup check so node.process observes it
            sim_env = worker.warm[4]
            if getattr(sim_env, '_process', None) is None and hasattr(sim_env, '_start_bridge'):
                sim_env._start_bridge()
            node_paths = dict(runner=node_path, python_config=readers.python_config.node_binary, worker=node_path)
            seal = CC.check_consumed(
                CC.consumed_from_readers(readers, node_paths=node_paths, route='declared',
                                         exec_id=G.RUN_IDENTITY['exec_id']),
                reg,
            )
            # Attach W and P owner checks + D use event into observer
            obs = worker.observer
            orig_begin = obs.begin_pair

            def wrapped_begin(case, env):
                orig_begin(case, env)
                proc = getattr(env, '_process', None) or getattr(env, '_proc', None)
                if proc is not None and getattr(proc, 'pid', None) is not None:
                    seal.register_simulator_child(proc.pid, role='simulator', unit=case)
                for s, stream in enumerate(obs.streams):
                    seal.check_w_owner(stream, unit=case, owner=f'p{s + 1}')
                for owner in obs.p_owners:
                    if owner is not None:
                        seal.check_p_owner(owner, unit=case)

            obs.begin_pair = wrapped_begin
            orig_advance = obs.advance

            def wrapped_advance(*args, **kwargs):
                res = orig_advance(*args, **kwargs)
                seal.record_d_use(obs.case, steps=obs.boundaries + 1)
                return res

            obs.advance = wrapped_advance

            worker.run_pair(pair, bound.get(pair), None)
            unit_rec = seal.recheck(unit_name)
            run_rec = seal.final(expected_units=[unit_name])
        finally:
            worker.close()

    CC.write_consumed(out_dir, run_rec, [unit_rec])
    G.seal_run(out_dir)
    return unit_name, run_rec, unit_rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('run', nargs='?', help='real sealed run directory to mutate')
    p.add_argument('--route', default='declared', choices=CC.ROUTES)
    p.add_argument('--units', default='pair:3', help='comma-separated expected unit ids')
    p.add_argument('--registration', required=True)
    p.add_argument('--produce-declared', default=None, help='produce a real sealed declared run here first')
    p.add_argument('--pool', default=None)
    p.add_argument('--bridge-rows', default=None)
    p.add_argument('--recipe', default=None)
    p.add_argument('--showdown-root', default=None)
    p.add_argument('--node', default=None)
    p.add_argument('--pair', type=int, default=3)
    p.add_argument('--max-steps', type=int, default=2)
    a = p.parse_args(argv)

    run_dir = a.run
    units = [u for u in a.units.split(',') if u]
    if a.produce_declared:
        unit_name, _, _ = produce_declared_run(
            a.produce_declared, pool_path=a.pool, bridge_rows_path=a.bridge_rows,
            recipe_path=a.recipe, showdown_root=a.showdown_root, node_path=a.node,
            registration_path=a.registration, pair=a.pair, max_steps=a.max_steps,
        )
        run_dir = a.produce_declared
        units = [unit_name]
    if not run_dir:
        p.error('provide RUN or --produce-declared OUT_DIR')

    ok, out = run_mutations(run_dir, units=units, route=a.route, registration=a.registration)
    print(json.dumps(out, sort_keys=True, default=str))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
