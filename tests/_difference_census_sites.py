"""Common helpers and reviewed admissions for the split eight-site wire-fold difference census.

Each split module (``tests/test_gpu_engine_difference_census_*.py``) owns a disjoint pair of sites so every
module stays within the nightly light tier's wall-time and memory limits. Each site's witness runs in its own
Python subprocess at both described simulator revisions; structural differences are taken from pre-mutation
snapshots and verified with ``replay_rule_witness.check_difference_census``. Both pinned Showdown checkouts are
required and refused (never skipped) when missing or at another commit.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from pokezero import replay_rules as rr
from tests import replay_rule_witness as rw, replay_rule_enrolment as table

REV_A, REV_B = rr.DESCRIBED_REVISIONS
ROOT = Path(__file__).resolve().parents[1]
CHECKOUTS = {
    'POKEZERO_SHOWDOWN_ROOT': 'f76228a1354b5d0f307ca2d16101294ad3a2308b',
    'POKEZERO_ENGINE_SHOWDOWN_ROOT': '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
}



def load_witness_data(tid):
    parts = tid.split('.')
    mod = importlib.import_module('.'.join(parts[:-2]))
    cls = getattr(mod, parts[-2])
    fn = getattr(cls, parts[-1])
    cells = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))
    return cells['kind'], cells['frozen'], cls, fn


def census_wire_route(tid, data):
    site, field = data['site'], data['field']
    spec = table.WIRE_ROUTE_ROWS[(field, site)]
    rec = rw.load_scenario(data['scenario'], data['sha256'])
    inputs, compile_inputs = rec['inputs'], rec.get('compile_inputs', rec['inputs'])
    mode = spec['mode']
    bkind = data.get('binding_kind', 'record')
    hkind = spec.get('holder_binding_kind') or bkind
    build_binding = rw._bound('builder', site, data['build_binding']).function if data.get('build_binding') else None
    build_fold = rw._bound('builder', site, data['build_fold']).function if data.get('build_fold') else None
    build_encode = rw._bound('builder', site, data['build_encode']).function
    fold_fn = rw.production(spec['fold_callable']) if mode == 'pair' else None
    fold_sig = inspect.signature(fold_fn) if fold_fn is not None else None
    enc_fn = rw.production(spec['encode_callable'])
    enc_sig = inspect.signature(enc_fn)
    fold_roles, enc_roles = spec['fold_roles'], spec['encode_roles']
    acc_params = set(spec.get('accumulator_params', ()))
    in_snaps, out_snaps, acc_snaps = {}, {}, {}
    for r in (REV_A, REV_B):
        hb = rw._derive_binding(r, hkind)
        holder = hb if build_binding is None else build_binding(copy.deepcopy(compile_inputs), hb)
        state = None
        if mode == 'pair':
            fold_spec = build_fold(copy.deepcopy(inputs), holder)
            extra_fold = dict(fold_spec.get('kwargs', {}))
            state = copy.deepcopy(fold_spec.get('initial_state'))
            for ch in list(fold_spec['chunks']):
                fkw = dict(extra_fold)
                for pname, role in fold_roles.items():
                    if role == 'binding':
                        fkw[pname] = holder
                    elif role == 'dynamic':
                        if pname == 'state': fkw[pname] = copy.deepcopy(state)
                        elif pname == 'chunk': fkw[pname] = copy.deepcopy(ch)
                        elif isinstance(ch, dict) and pname in ch: fkw[pname] = copy.deepcopy(ch[pname])
                        elif pname in fkw: fkw[pname] = copy.deepcopy(fkw[pname])
                fb = fold_sig.bind(**fkw); fb.apply_defaults()
                raw_fold = fold_fn(*fb.args, **fb.kwargs)
                state = raw_fold[0] if spec.get('fold_returns_error') else raw_fold
        ek = dict(build_encode(copy.deepcopy(inputs), holder).get('kwargs', {}))
        if mode == 'pair':
            ek[spec['state_slot']] = state
        for pname, role in enc_roles.items():
            if role == 'binding':
                ek[pname] = holder
        eb = enc_sig.bind(**ek); eb.apply_defaults()
        # Capture pre-mutation snapshots BEFORE calling enc_fn (excluding binding & accumulator params).
        in_snaps[r] = rw.snapshot_before_mutation({
            k: v for k, v in eb.arguments.items() if enc_roles.get(k) != 'binding' and k not in acc_params
        })
        out_snaps[r] = rw.snapshot_before_mutation(enc_fn(*eb.args, **eb.kwargs))
        acc_snaps[r] = rw.snapshot_before_mutation({k: eb.arguments[k] for k in acc_params if k in eb.arguments})
    return {
        'kind': 'wire_route', 'site': site, 'field': field,
        'input_diffs': rw.diff_structure_snapshots(in_snaps[REV_A], in_snaps[REV_B]),
        'output_diffs': rw.diff_structure_snapshots(out_snaps[REV_A], out_snaps[REV_B]),
        'accumulator_diffs': rw.diff_structure_snapshots(acc_snaps[REV_A], acc_snaps[REV_B]),
    }


def census_wire_direct(tid, data):
    site, field = data['site'], data['field']
    rec = rw.load_scenario(data['scenario'], data['sha256'])
    inputs = rec.get('inputs', rec)
    bkind = data.get('binding_kind', 'record')
    up_fn, site_fn = rw.production(data['upstream_callable']), rw.production(data['callable'])
    static_b = rw._bound('builder', site, data['build_static']).function if data.get('build_static') else None
    bind_b = rw._bound('builder', site, data['build_binding']).function if data.get('build_binding') else None
    in_snaps, out_snaps = {}, {}
    for r in (REV_A, REV_B):
        b = rw._derive_binding(r, bkind)
        comp = rw._derive_binding(r, 'compiled')
        st = static_b(inputs) if static_b else {'upstream': {}, 'site': {}}
        bm = bind_b(inputs, comp) if bind_b else {}
        up_kw = dict(st.get('upstream', {})); up_kw[data['rules_kwarg']] = b
        made = up_fn(**up_kw)
        skw = dict(st.get('site', {})); skw.update(bm); skw[data['decision']] = made
        in_snaps[r] = rw.snapshot_before_mutation(skw)
        out_snaps[r] = rw.snapshot_before_mutation(site_fn(**skw))
    return {
        'kind': 'wire_direct', 'site': site, 'field': field,
        'input_diffs': rw.diff_structure_snapshots(in_snaps[REV_A], in_snaps[REV_B]),
        'output_diffs': rw.diff_structure_snapshots(out_snaps[REV_A], out_snaps[REV_B]),
        'accumulator_diffs': [],
    }


def census_engine_global(tid, data):
    site, field = data['site'], data['field']
    spec = table.ENGINE_GLOBAL_ROWS[(field, site)]
    rec = rw.load_scenario(data['scenario'], data['sha256'])
    inputs = rec['inputs']
    up_fn = rw.production(spec['upstream_callable'])
    rd_fn = rw.production(spec['readout_callable'])
    site_fn = rw.production(spec['encode_callable'])
    b_up = rw._bound('builder', site, data['build_upstream']).function
    b_rd = rw._bound('builder', site, data['build_readout_inputs']).function
    b_si = rw._bound('builder', site, data['build_site_inputs']).function
    up_in = b_up(copy.deepcopy(inputs))
    ctx = up_fn(*up_in.get('args', ()), **up_in.get('kwargs', {}))
    trackers = getattr(ctx, spec['trackers_attr'])
    ctrl_trackers = rw._derive_possession_control(
        trackers, tuple(spec['possession_path']), tuple(data['member_slot']), site)
    rd_d, rd_c = b_rd(copy.deepcopy(inputs)), b_rd(copy.deepcopy(inputs))
    view_dec = rd_fn(trackers, *rd_d.get('args', ()), **rd_d.get('kwargs', {}))
    view_ctrl = rd_fn(ctrl_trackers, *rd_c.get('args', ()), **rd_c.get('kwargs', {}))
    si_d, si_c = b_si(copy.deepcopy(inputs)), b_si(copy.deepcopy(inputs))
    skw_d = dict(si_d.get('kwargs', {})); skw_d[spec['carry_slot']] = view_dec
    skw_c = dict(si_c.get('kwargs', {})); skw_c[spec['carry_slot']] = view_ctrl
    in_dec = rw.snapshot_before_mutation({'trackers': trackers, 'readout': view_dec})
    in_ctrl = rw.snapshot_before_mutation({'trackers': ctrl_trackers, 'readout': view_ctrl})
    out_dec = rw.snapshot_before_mutation(site_fn(*si_d.get('args', ()), **skw_d))
    out_ctrl = rw.snapshot_before_mutation(site_fn(*si_c.get('args', ()), **skw_c))
    return {
        'kind': 'engine_global', 'site': site, 'field': field,
        'input_diffs': rw.diff_structure_snapshots(in_dec, in_ctrl),
        'output_diffs': rw.diff_structure_snapshots(out_dec, out_ctrl),
        'accumulator_diffs': [],
    }


def census_invariant_projection(tid, data):
    site = data['site']
    rec = rw.load_scenario(data['scenario'], data['sha256'])
    fn = rw.production(data['callable'])
    builder = rw._bound('builder', site, data['build']).function
    viewer = rw._bound('view', site, data['view']).function
    raw_snaps, view_snaps = {}, {}
    for r in (REV_A, REV_B):
        b = builder(copy.deepcopy(rec['records'][r]['inputs']))
        o = fn(*b.get('args', ()), **b.get('kwargs', {}))
        raw_snaps[r] = rw.snapshot_before_mutation(o)
        view_snaps[r] = rw.snapshot_before_mutation(viewer(o))
    return {
        'kind': 'invariant_projection', 'site': site, 'field': data['field'],
        'input_diffs': rw.diff_structure_snapshots(raw_snaps[REV_A], raw_snaps[REV_B]),
        'projected_view_diffs': rw.diff_structure_snapshots(view_snaps[REV_A], view_snaps[REV_B]),
        'output_diffs': [],
        'accumulator_diffs': [],
    }


def census_april_guarded(tid, data):
    site = data['site']
    rec = rw.load_scenario(data['scenario'], data['sha256'])
    builder = rw._bound('builder', site, data['build']).function
    route_fn = rw.production(data['route_callable'])
    mat_fn = rw.production(data['materialization_callable'])
    guard_fn = rw.production(data['guard_callable'])
    proposal_fn = rw.production(data['proposal_callable'])
    site_fn = rw.production(data['site_callable'])
    sampler_fn = rw.production(data['sampler_callable'])
    ref_gen_fn = rw.production(data['sampling_generator_callables'][0])
    scen_gen_fn = rw.production(data['sampling_generator_callables'][1])
    restore_codes = frozenset(rw.production(c).__code__ for c in data['restoration_callables'])
    combos = {}
    for opt in rw.APRIL_GUARDED_OPT_INS:
        for combo, srv, src in rw.APRIL_GUARDED_COMBINATIONS:
            built = builder(copy.deepcopy(rec['cases'][opt][combo]), opt, srv, src)
            a, kw = tuple(built.get('args', ())), dict(built.get('kwargs', {}))
            output, raised, acc, mat_c, guard_c, rest_c = rw._trace_april_guarded(
                route_fn.__code__, mat_fn.__code__, guard_fn.__code__, restore_codes,
                proposal_fn.__code__, site_fn.__code__, sampler_fn.__code__, ref_gen_fn.__code__, scen_gen_fn.__code__,
                data['server_rev_arg'], data['source_rev_arg'], data['episode_arg'],
                lambda a_=a, kw_=kw: route_fn(*a_, **kw_))
            if output is not None and hasattr(output, 'close'):
                try: output.close()
                except Exception: pass
            assert len(mat_c) >= 1, f'{opt}/{combo} did not enter materialization'
            assert len(guard_c) >= 1, f'{opt}/{combo} did not enter guard'
            if combo == 'april_april':
                assert raised is None, f'{opt}/april_april raised {raised!r}'
            else:
                assert raised is not None and not rest_c, f'{opt}/{combo} raised={raised!r} rest={rest_c!r}'
            combos[f'{opt}/{combo}'] = {
                'mat_calls': len(mat_c), 'guard_calls': len(guard_c),
                'accepted_proposals': len(acc), 'non_exempt_restore_calls': len(rest_c),
                'raised': None if raised is None else type(raised).__name__,
            }
    return {
        'kind': 'april_guarded', 'site': site, 'field': data['field'],
        'input_diffs': [], 'output_diffs': [], 'accumulator_diffs': [],
        'combinations': combos,
    }


def census_one(tid):
    kind, data, _, _ = load_witness_data(tid)
    handlers = {
        'wire_route': census_wire_route,
        'wire': census_wire_direct,
        'engine_global': census_engine_global,
        'invariant_projection': census_invariant_projection,
        'april_guarded': census_april_guarded,
    }
    if kind not in handlers:
        raise RuntimeError(f'unexpected kind {kind}')
    return handlers[kind](tid, data)


S1 = 'tests.test_replay_rule_part1_wire_fold_witnesses.KnockedOffWireFoldWitnessTests.test_device_observation_folds_knocked_item_strip'
S2 = 'tests.test_replay_rule_part1_wire_fold_witnesses.KnockedOffWireFoldWitnessTests.test_public_belief_features_folds_knocked_item_strip'
S3 = 'tests.test_replay_rule_part1_wire_fold_witnesses.KnockedOffWireFoldWitnessTests.test_v4_encoder_folds_knocked_item_strip'
S4 = 'tests.test_replay_rule_part1_transform_wire_fold_witness.TransformPressureWireFoldWitnessTests.test_phase_d_transform_folds_copied_charges_rule'
S5 = 'tests.test_replay_rule_part2_sleep_wire_fold_witnesses.Part2SleepWitnessTests.test_phase_d_sleep_support_folds_sleep_origins'
S6 = 'tests.test_replay_rule_part2_sleep_wire_fold_witnesses.Part2SleepWitnessTests.test_public_context_folds_sleep_tables'
S7 = 'tests.test_replay_rule_part2_sleep_wire_fold_witnesses.Part2SleepWitnessTests.test_showdown_public_rest_ledger_is_revision_invariant_projection'
S8 = 'tests.test_replay_rule_part2_sleep_wire_fold_witnesses.Part2SleepWitnessTests.test_reference_sleep_is_april_only_guarded_reconstruction'
ALL_8 = [S1, S2, S3, S4, S5, S6, S7, S8]

ADMITTED_8_SITE_SPECS = {
    S1: {
        ('trackers', 'item_removed'): {'class': 'decision_projection', 'approved_coords': [(0, 1, 0)], 'max_changed_coords': 1},
        ('readout', 'item_removed'): {'class': 'decision_projection', 'approved_coords': [(0, 0)], 'max_changed_coords': 1},
    },
    S2: {
        ('state', 'context', 'items', 'removed'): {'class': 'decision_projection', 'approved_coords': [(0, 1, 0)], 'max_changed_coords': 1},
        ('state', 'context', 'items', 'current'): {'class': 'decision_projection', 'approved_coords': [(0, 1, 0)], 'max_changed_coords': 1},
        ('state', 'context', 'items', 'knocked'): {'class': 'decision_projection'},
    },
    S3: {
        ('state', 'context', 'items', 'removed'): {'class': 'decision_projection', 'approved_coords': [(0, 1, 0)], 'max_changed_coords': 1},
        ('state', 'context', 'items', 'current'): {'class': 'decision_projection', 'approved_coords': [(0, 1, 0)], 'max_changed_coords': 1},
        ('state', 'context', 'items', 'knocked'): {'class': 'decision_projection'},
    },
    S4: {
        ('state', 'context', 'items', 'knocked'): {'class': 'binding_or_schema'},
    },
    S5: {
        ('origins', "('p1', 'snorlax')", 'refunded'): {'class': 'decision_projection'},
        ('origins', "('p1', 'snorlax')", 'skipped'): {'class': 'decision_projection'},
        ('detached', 'public', 'mon_features', 'sleep_turns'): {'class': 'decision_projection', 'approved_coords': [(0, 0, 0)], 'max_changed_coords': 1},
        ('detached', 'public', 'mon_features', 'sleep_skipped_turns'): {'class': 'decision_projection', 'approved_coords': [(0, 0, 0)], 'max_changed_coords': 1},
        ('detached', 'view', 'own_mon_features', 'sleep_turns'): {'class': 'decision_projection', 'approved_coords': [(0, 1)], 'max_changed_coords': 1},
        ('detached', 'view', 'own_mon_features', 'sleep_skipped_turns'): {'class': 'decision_projection', 'approved_coords': [(0, 1)], 'max_changed_coords': 1},
        ('detached', 'view', '_b2_root_inputs', 'numeric_features'): {'class': 'encoded_copy', 'approved_coords': [(2, 24)], 'max_changed_coords': 1},
    },
    S6: {
        ('moves', 'device', 'rules'): {'class': 'binding_or_schema'},
        ('sleep_tables', 'rules'): {'class': 'binding_or_schema'},
    },
    S7: {
        ('public_events', 27, 'raw_line'): {'class': 'binding_or_schema', 'requires_zero_projected_diffs': True},
        ('public_events', 51, 'raw_line'): {'class': 'binding_or_schema', 'requires_zero_projected_diffs': True},
        ('public_lines', 27): {'class': 'binding_or_schema', 'requires_zero_projected_diffs': True},
        ('public_lines', 51): {'class': 'binding_or_schema', 'requires_zero_projected_diffs': True},
    },
    S8: {},
}


def _require_checkouts():
    for name, revision in CHECKOUTS.items():
        root = os.environ.get(name)
        if not root:
            raise AssertionError(f'{name} must name the {revision[:8]} Showdown checkout; the census is not skipped')
        head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        if head != revision:
            raise AssertionError(f'{name} is at {head or "no commit"}, not {revision}')


def _run_site(tid):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(p for p in (str(ROOT / 'src'), str(ROOT), str(ROOT / 'tests'), env.get('PYTHONPATH', '')) if p)
    code = 'import json,sys; from tests._difference_census_sites import census_one; print(json.dumps(census_one(sys.argv[1])))'
    return subprocess.run([sys.executable, '-B', '-c', code, tid], capture_output=True, text=True, cwd=ROOT, env=env)


SITE_GROUPS = (
    ('tests.test_gpu_engine_difference_census_knocked_item_a', (S1, S2)),
    ('tests.test_gpu_engine_difference_census_knocked_item_b', (S3, S4)),
    ('tests.test_gpu_engine_difference_census_sleep_folds', (S5, S6)),
    ('tests.test_gpu_engine_difference_census_sleep_projections', (S7, S8)),
)


class DifferenceCensusGroupMixin:
    """Common TestCase mixin for one site-group module (not a TestCase itself so unittest discovers subclasses only)."""

    SITES = ()
    census = None
    errors = None

    @classmethod
    def setUpClass(cls):
        _require_checkouts()
        out, errors = {}, {}
        for tid in cls.SITES:
            done = _run_site(tid)
            if done.returncode != 0:
                errors[tid] = (done.returncode, (done.stderr or done.stdout)[-1500:])
                continue
            # Plain json (no default=str): the census holds no unserialisable keys or objects.
            out[tid] = json.loads(done.stdout.strip().splitlines()[-1])
        cls.errors, cls.census = errors, out

    def test_every_site_runs_without_a_worker_error(self):
        self.assertEqual(self.errors, {}, 'a census worker failed')
        self.assertEqual(sorted(self.census), sorted(self.SITES))

    def test_the_census_satisfies_the_reviewed_admissions(self):
        self.assertEqual(self.errors, {}, 'a census worker failed')
        group_specs = {site: ADMITTED_8_SITE_SPECS[site] for site in self.SITES}
        rw.check_difference_census(self.SITES, self.census, group_specs)
