"""Tests of the proof-lane verifier core (gpu_engine/mechanic_proof_verify.py).

Stdlib only, no simulator, no JAX. Records are hand-built in a temporary tree whose files the test writes, and every
digest is computed here at run time. Two family tables are used:

- a small synthetic table in the committed format (``TABLE`` below), for the record-level positive controls and
  negatives;
- the REAL committed ``gpu_engine/proof_families.json``, loaded from the tree (never copied into this file).

Each finding of the round-1 code review (V1-V10) and rulings 10, 12 and 13 has a positive control and negatives that
must refuse by name or fail to derive PROVEN/PROVEN/PASS. ``seal`` recomputes only the digests a builder derives
mechanically (lane identities, the scenario-set digest, case declaration and mask digests, the report digest and the
table-row digest) so a negative isolates the one thing it changes; the join tests use ``seal=False``.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_mechanic_proof_verify
"""
from __future__ import annotations

import ast
import copy
import hashlib
import itertools
import json
from pathlib import Path
import re
import tempfile
from typing import NamedTuple
import unittest
from unittest import mock

from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import ported
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

REAL_TABLE_PATH = mpv.REPO_ROOT / mpv.FAMILY_TABLE_PATH


class Receipt(NamedTuple):
    """The registry's receipt shape (v6:gpu_engine/proven_mechanics.py Receipt)."""
    harness: str
    record: str
    record_sha256: str
    showdown_commit: str
    verdict: str


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hx(label: str) -> str:
    return sha(label.encode('ascii'))


# ---- Fixed run inputs ---------------------------------------------------------------------------------------------

STEPS = 3                      # views: 0 initial, 1 and 2 requests, 3 terminal
NUM_RUN, PUB_RUN = hx('numerical run'), hx('public run')
CONTRACT_VERSION = 'pokezero.training_contract.v5'
TABLES = hx('tables')
V5_PIN = hx('current v5 contract descriptor')
V5_BASE = {'observation_schema': mpv.V5_OBSERVATION_SCHEMA, 'training_schema': mpv.V5_TRAINING_SCHEMA,
           'contract_descriptor_sha256': V5_PIN}
EMPTY_DECLARATION = mpv.declaration_sha256(V5_BASE, [])
ADMISSION = 'gpu_engine/ported/b00_test.json'
PROBE = 'gpu_engine/effect_probes/p00_test.json'
SOURCE_PATHS = {'training_device': 'gpu_engine/engine_device_observation.py', 'wire_fold': 'gpu_engine/public_wire.py',
                'live_python': mpv.LIVE_ADAPTER_PATH, 'oracle': mpv.PROVEN_ORACLE_PATH}
B07_RANDOM = 'v5.random_order_lane'
T1_CASE = 'T1.own_hp'
T1_CELL = 1 * 132 + 0          # numeric_features token 1, column 0
BLOCK = {'name': 'side_timers', 'version': 1, 'kind': 'state', 'carrier': 'v6_state', 'entry': 'token',
         'tokens': [0], 'shape': [29, 8], 'columns': ['reflect'] * 8, 'divisors': [5] * 8, 'rank': 0, 'rules': [],
         'engine_facts': [], 'status': 'DECLARED_ONLY', 'initial_weight': 0.0, 'open': []}

# ---- The synthetic table (committed format) -----------------------------------------------------------------------

CITED = {'equivalence': 'same recoil handler, dispatch and encodings', 'engine': 'gpu_engine/effects.py:10',
         'sim': 'data/moves.ts:20-24'}
HP_IVS = {'hiddenpower': ('Dark', {'hp': 31, 'atk': 31, 'def': 31, 'spa': 31, 'spd': 31, 'spe': 31}),
          'hiddenpowerfire': ('Fire', {'hp': 30, 'atk': 31, 'def': 30, 'spa': 30, 'spd': 31, 'spe': 30})}
ROCKHEAD_WITNESS = 'no recoil damage line for the holder'


def mref(kind, key) -> dict:
    return {'kind': kind, 'key': key}


def member_spec(kind, key, basis, **extra) -> dict:
    spec = {'basis': basis, 'lane': mpv.LANE_OBLIGATION}
    if kind in mpv.HOLDER_KINDS:
        spec['obligations'] = {o: f'{o} of {key}' for o in mpv.OBLIGATIONS}
    spec.update(extra)
    return spec


ENTRY_REASON = 'the entry effect precedes moves'


def fam(kind, reps, members, branches, *, status='TODAY', wire=None, ext=(), unreachable=(), bases=None,
        spec=None) -> dict:
    bases = dict(bases or {})
    specs = {}
    for key in members:
        basis = 'REPRESENTATIVE' if key in reps else bases.get(key, 'UNRESOLVED')
        extra = dict(CITED) if basis in mpv.CITED_BASES else {}
        if key in HP_IVS:
            extra.update(type=HP_IVS[key][0], iv=dict(HP_IVS[key][1]))
        specs[key] = member_spec(kind, key, basis, **extra)
    s = {'census': 'test', 'members': specs}
    if ext:
        s['branches_ext'] = list(ext)
    if unreachable:
        s['order_unreachable'] = [{'branch': b, 'order': o, 'reason': ENTRY_REASON} for b, o in unreachable]
    if set(members) - set(reps):
        s.update(candidate_equivalence='test equivalence', varying=['basePower'])
    s.update(spec or {})
    return {'status': status, 'wire_batch': wire, 'members': [mref(kind, k) for k in members],
            'representatives': [mref(kind, k) for k in reps], 'branches': list(branches), 'riders': [], 'spec': s}


TABLE = {
    'schema': mpv.FAMILY_TABLE_SCHEMA,
    'note': 'test family table',
    'spec': {
        'simulator_commit': ENGINE_MECHANICS_REVISION[:8],
        'universe': {'moves': 354, 'hiddenpower_typed': 16, 'move_keys': 370, 'abilities': 76, 'items': 61,
                     'item_keys': 62, 'shared_noeffect_key': '#noeffect'},
        'status_values': {s: s for s in mpv.FAMILY_STATUSES},
        'branch_codes': {c: c for c in mpv.BRANCH_CODES},
        'branch_codes_ext': {c: c for c in mpv.EXT_BRANCH_CODES},
        'basis_values': {b: b for b in mpv.BASES},
        'lane_values': {mpv.LANE_OBLIGATION: 'lane'},
        'obligation_codes': {o: o for o in mpv.OBLIGATIONS},
        'order_rule': 'test', 'authoring': 'test',
        'wire_batches': {'W04': 'W04-M05-wire', 'W15': 'W15-M11c-wire'},
        'noeffect': {'key': '#noeffect', 'names_source': 'test', 'names_count': 54, 'rule': 'test'},
        'exceptions': [{'id': 'X-doubles-only', 'kind': 'move', 'status': 'EXCEPTION_DOUBLES_ONLY', 'proven': False,
                        'members': {'followme': {'singles_behaviour': 'fails in singles'},
                                    'helpinghand': {'singles_behaviour': 'no target in singles'}},
                        'basis': 'doubles only'}],
        # The optional format additions (gpu_engine/proof_families.json amendment), in their committed shapes.
        'order_subjects': {s: f'{s} subject' for s in mpv.ORDER_SUBJECTS},
        'order_witnesses': {'action_lines': 'two action lines', 'entry_lines': 'entry batch lines'},
        'order_infeasibility_rules': {'entry_first': {'reason': ENTRY_REASON, 'sim': 'sim/battle.ts:10-12'}},
        'numerical_classes': {c: f'{c} class' for c in mpv.NUMERICAL_CLASSES},
        'boundary_rule': 'test boundary rule',
        'order_models': {
            'A-drizzle': {'subject': 'entry_handler', 'witness': 'entry_lines',
                          'infeasible': [{'branch': 'S', 'order': 'second', 'rule': 'entry_first'}]},
            'D05': {'subject': 'action', 'witness': 'action_lines',
                    'branches': {'X': {'subject': 'action', 'witness': 'action_lines'}}},
        },
        'member_checks': {
            'A-drizzle': {'drizzle': {'numerical': {'class': 'table', 'leaves': ['.entry.weather_ability']}}},
            'A-rockhead': {'rockhead': {'numerical': {'class': 'non_table', 'witness': ROCKHEAD_WITNESS}}},
            'D05': {'doubleedge': {'numerical': {'class': 'move_row'},
                                   'boundaries': [{'case': 'recoil floors at 1 HP', 'sim': 'data/moves.ts:30-31'}]},
                    'takedown': {'numerical': {'class': 'move_row'}}},
            'I-leftovers': {'leftovers': {'numerical': {'class': 'table', 'leaves': ['.items.leftovers']}}},
            'I-noeffect': {'#noeffect': {'numerical': {'class': 'table', 'leaves': ['.items.noeffect']}}},
        },
    },
    'families': {
        'A-drizzle': fam('ability', ['drizzle'], ['drizzle'], ['S', 'O'], unreachable=[('S', 'second')]),
        'A-rockhead': fam('ability', ['rockhead'], ['rockhead'], ['S', 'O']),
        'D05': fam('move', ['doubleedge'], ['doubleedge', 'takedown'], ['S', 'M', 'O'], ext=['X'],
                   bases={'takedown': 'DEFINITION_IDENTITY'},
                   spec={'witnesses': ['recoil is one third of the damage'],
                         'cross_family': [{'family': 'A-rockhead', 'obligation': 'recoil blocked'}],
                         'conditional_reproofs': [{'wire_batch': 'W15', 'obligation': 'recoil after the W15 stream'}]}),
        'D06': fam('move', ['gigadrain'], ['absorb', 'gigadrain'], ['S', 'O']),
        'D08': fam('move', ['lockon'], ['lockon'], ['S', 'O'],
                   spec={'cross_family': [{'family': 'SG-reflect', 'obligation': 'Lock-On under Reflect'}],
                         'conditional_reproofs': [{'wire_batch': 'W04', 'obligation': 'semi-invulnerable Lock-On'}]}),
        'I-leftovers': fam('item', ['leftovers'], ['leftovers'], ['S', 'O']),
        'I-noeffect': fam('item', ['#noeffect'], ['#noeffect'], ['S', 'O']),
        'S14': fam('move', ['hiddenpower'], ['hiddenpower', 'hiddenpowerfire'], ['S', 'O']),
        'SG-haze': fam('move', ['haze'], ['haze'], ['S', 'O', 'H']),
        'SG-psywave': fam('move', ['psywave'], ['psywave'], ['S', 'O'], status='WAIT_OWNER_DECISION',
                          spec={'decision': 'X23 owner decision', 'candidate_wire_batch': 'W15'}),
        'SG-reflect': fam('move', ['reflect'], ['reflect'], ['S', 'O'], status='WAIT', wire='W04'),
    },
}

# The D05 lane layout make_record produces (checked by test_d05_layout).
S_FIRST, S_SECOND, M_FIRST, M_SECOND, X_FIRST, X_SECOND, TAKEDOWN, TWIN = range(8)
# The I-leftovers lane layout.
LO_HOLDER, LO_SECOND, LO_CONTROL, LO_TWIN = range(4)


def table_bytes(table=None) -> bytes:
    return json.dumps(TABLE if table is None else table, indent=1).encode('ascii')


def real_table_bytes() -> bytes:
    if not REAL_TABLE_PATH.exists():
        raise unittest.SkipTest(f'{mpv.FAMILY_TABLE_PATH} is not in this tree')
    return REAL_TABLE_PATH.read_bytes()


def write_file(root: Path, rel: str, data: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def write_tree(root: Path, raw: bytes) -> None:
    for rel in mpv.SOURCE_CLOSURE_FILES:
        write_file(root, rel, f'# closure file {rel}\n'.encode('ascii'))
    write_file(root, mpv.VERIFIER_PATH, Path(mpv.__file__).read_bytes())
    write_file(root, 'gpu_engine/extra_engine_module.py', b'# matched by gpu_engine/*.py\n')
    write_file(root, ADMISSION, b'{"admission": "test"}\n')
    write_file(root, PROBE, b'{"probe": "test"}\n')
    write_file(root, 'src/pokezero/data/test_data.json', b'{}\n')
    write_file(root, 'tests/not_in_closure.py', b'# tests are not in the closure\n')
    write_file(root, 'gpu_engine/other_manifest.json', b'{}')     # gpu_engine/*.json is not a closure pattern
    write_file(root, mpv.FAMILY_TABLE_PATH, raw)


def ref(r) -> dict:
    return {'kind': r[0], 'key': r[1]}


def plan_lanes(exp) -> tuple:
    """(lanes, twins, mixed pair or None, control lane per subject, find): one lane per expected obligation."""
    holder = exp.holder_family
    b0, o0 = exp.required_pairs[0]

    def subj(m, role='holder'):
        return {'kind': m[0], 'key': m[1], 'role': role} if holder else None

    plan = [{'mechanic': m, 'branch': b, 'user_order': o or 'first', 'subject': subj(m)}
            for m, b, o in exp.ordered_cells]

    def find(m):
        return next((i for i, p in enumerate(plan) if p['mechanic'] == m and p['subject'] == subj(m)), None)

    for m in exp.members:
        if find(m) is None:
            plan.append({'mechanic': m, 'branch': b0, 'user_order': o0 or 'first', 'subject': subj(m)})
    controls = {}
    for m in exp.subjects:
        plan.append({'mechanic': m, 'branch': b0, 'user_order': o0 or 'first', 'subject': subj(m, 'control')})
        controls[m] = len(plan) - 1
    twins = []
    for m in (exp.full_set if exp.hidden_per_member else exp.full_set[:1]):
        base = find(m)
        plan.append(dict(plan[base], label=base))
        twins.append((base, len(plan) - 1))
    mixed = None
    if exp.mixed_order_required:
        m0 = exp.full_set[0]
        b = next(b for b in exp.lane_branches
                 if (b, 'first') in exp.required_pairs and (b, 'second') in exp.required_pairs)
        mixed = tuple(next(i for i, p in enumerate(plan) if p['mechanic'] == m0 and p['branch'] == b
                           and p['user_order'] == order and p['subject'] == subj(m0)) for order in mpv.USER_ORDERS)
    return plan, twins, mixed, controls, find


def holder_class(exp, m) -> tuple:
    """The record's numerical evidence of a holder member: the specification's class (a table leaf at vocabulary index
    3, or the named witness); an unclassified member gets a table-shaped leaf the derivation must still not accept."""
    chosen = exp.numerical_class.get(m)
    if chosen is None:
        return mpv.TABLE_CLASS, f'.test.{m[1]}[0]'
    if chosen[0] == mpv.TABLE_CLASS:
        return mpv.TABLE_CLASS, f'{chosen[1][0]}[3]'
    return chosen


def executed_of(p) -> list:
    subject = p['subject']
    if subject and subject['role'] == 'control' and (subject['kind'], subject['key']) == p['mechanic']:
        return [{'kind': 'move', 'key': 'tackle'}]
    return [ref(p['mechanic'])]


def key_of(label, o, step) -> str:
    return mpv.comparison_key(CONTRACT_VERSION, mpv.OBSERVERS.index(o), hx(f'req{label}{o}{step}'),
                              hx(f'prefix{label}{o}{step}'), TABLES)


def make_views(i, label, o, branch, executed, mover, raw_index) -> list:
    side = mpv.OBSERVERS.index(o)
    out = []
    for step in range(STEPS + 1):
        boundary = 'initial' if step == 0 else ('terminal' if step == STEPS else 'request')
        out.append({'step': step, 'capture_step': None if step == 0 else step - 1,
                    'capture_step_id': f'run:core:{i}:{"initial" if step == 0 else step - 1}:{side}',
                    'raw_index': next(raw_index), 'boundary': boundary,
                    'request_sha256': None if boundary == 'terminal' else hx(f'req{label}{o}{step}'),
                    'owning_prefix_sha256': hx(f'prefix{label}{o}{step}'),
                    'hidden_state_sha256': hx(f'hidden{i}{step}'),
                    'first_mover': mover if step == 1 else None,
                    'observed_branch': branch if step == 1 else None,
                    'execution_witnesses': list(executed) if step == 1 else [],
                    'status': 'EXACT', 'state_equal': True, 'compared': boundary != 'terminal', 'differences': [],
                    'refusal': None})
    return out


def full_mask() -> dict:
    return {f: mpv.full_mask_hex(f) for f in mpv.COMPARED_FIELDS}


def partial_mask() -> dict:
    mask = {f: mpv.mask_hex([False] * (len(mpv.full_mask_hex(f)) * 4)) for f in mpv.COMPARED_FIELDS}
    cells = 29 * 132
    mask['numeric_features'] = mpv.mask_hex([i == T1_CELL for i in range(cells)])
    for f in mpv.COMPARED_FIELDS:
        n = 1
        for d in mpv.FIELD_SHAPES[f]:
            n *= d
        if f != 'numeric_features':
            mask[f] = mpv.mask_hex([False] * n)
    return mask


def make_case(family, i, label, o, step, keys, whole, *, reducer_ids=(B07_RANDOM,), execution_step=1) -> dict:
    declaration = {'family': family, 'keys': keys, 'capture_sha256': hx('public_capture'), 'scenario': 'core',
                   'lane': i, 'observer': o, 'step': step, 'execution_step': execution_step,
                   'oracle_groups': list(mpv.ORACLE_GROUPS) if whole else ['own_core', 'opponent_core'],
                   'whole_view': whole, 'reducer_case_ids': list(reducer_ids)}
    mask = full_mask()
    k = key_of(label, o, step)
    return {'case_id': f'{family}-{i}-{o}-{step}', 'declaration': declaration,
            'declaration_sha256': mpv.case_declaration_sha256(declaration), 'mask': mask, 'oracle_blocks': [],
            'oracle_mask_sha256': mpv.oracle_mask_sha256(mask, []), 'oracle_plan_sha256': hx('plan'),
            'oracle_consumed_sha256': hx(f'consumed{label}{o}{step}'),
            'inputs': {r: k for r in mpv.READERS},
            'full': {r: hx(f'full{label}{o}{step}') for r in mpv.READERS},
            'masked': {r: hx(f'oracle{label}{o}{step}') for r in mpv.READERS},
            'oracle_sha256': hx(f'oracle{label}{o}{step}'), 'oracle_refusal': None, 'differences': []}


def report_case(case_id, added_by, kind, facts, joint=4) -> dict:
    return {'case_id': case_id, 'added_by': added_by, 'lane_kind': kind, 'blocks': [], 'facts': facts,
            'attempted': joint, 'compared': joint, 'joint_match': joint}


def make_report(sources) -> dict:
    full = [{'name': f, 'field': f, 'rows': None, 'columns': None} for f in mpv.COMPARED_FIELDS]
    cases = [report_case(case_id, 'B07', kind, copy.deepcopy(full)) for case_id, kind in mpv.B07_CASES]
    cases.append(report_case(T1_CASE, 'PV3', 'random_order',
                             [{'name': 'own_hp', 'field': 'numeric_features', 'rows': [1], 'columns': [0]}], 1))
    return {'schema': mpv.REDUCER_SCHEMA, 'passed': True, 'failures': [], 'capture_sha256': hx('reader_capture'),
            'declaration_sha256': None, 'declared_blocks': [],
            'source_bindings': {name: f'{path}@{sources[path]}' for name, path in SOURCE_PATHS.items()},
            'cases': cases}


def make_row(m) -> dict:
    row = {f: None for f in mpv.MOVE_ROW_FIELDS}
    row.update(id=mpv.bridge_key(*m).simulator_ids[0], type='Normal', category='Physical', basePower=120,
               accuracy=100, priority=0, pp=15, target='normal', flags={'contact': 1, 'protect': 1})
    return {'projection': mpv.MOVE_ROW_PROJECTION, 'simulator': row, 'engine': copy.deepcopy(row),
            'handlers': [{'scope': 'move', 'name': 'onHit', 'coverage': 'HANDLED'}]}


def _try(fn):
    try:
        fn()
    except (KeyError, TypeError, AttributeError, IndexError):
        pass


def seal(record: dict) -> dict:
    """Recompute the digests a builder derives mechanically (never the comparison keys, the views or the joins)."""
    def identities():
        ident = {(s['name'], lane['lane']): mpv.lane_identity_sha256(s['name'], s['seed'], lane)
                 for s in record['scenarios'] for lane in s['lanes']}
        for lane in record['numerical']['lanes'] + record['public']['lanes']:
            lane['identity_sha256'] = ident.get((lane['scenario'], lane['lane']), lane['identity_sha256'])

    def cases():
        for c in record['three_reader']['cases']:
            c['declaration_sha256'] = mpv.case_declaration_sha256(c['declaration'])
            c['oracle_mask_sha256'] = mpv.oracle_mask_sha256(c['mask'], c['oracle_blocks'])

    def report():
        record['three_reader']['report_sha256'] = mpv.report_sha256(record['three_reader']['report'])
        record['artifacts']['reducer_report'] = record['three_reader']['report_sha256']

    _try(identities)
    _try(lambda: record['execution'].update(scenario_set_sha256=mpv.scenario_set_sha256(record['scenarios'])))
    _try(cases)
    _try(report)
    _try(lambda: record['artifacts'].update(table_rows=mpv.table_rows_sha256(record['keys'])))
    return record


def make_record(root: Path, family: str = 'D05', mode: str = 'final', raw: bytes | None = None) -> dict:
    raw = table_bytes() if raw is None else raw
    exp = mpv.expected_coverage(mpv.parse_family_table_bytes(raw), family)
    plan, twins, mixed, controls, find = plan_lanes(exp)
    holder = exp.holder_family
    sources = {p: mpv.source_digest(root, p) for p in mpv.source_closure(root)}
    classes = {m: holder_class(exp, m) for m in exp.members} if holder else {}
    keys = []
    for m in exp.members:
        i = find(m)
        entry = {'kind': m[0], 'key': m[1], 'bridge': mpv.bridge_key(*m).as_json(),
                 'table_comparison': None if holder else make_row(m), 'obligations': None,
                 'integration_lane': ['core', i]}
        if holder:
            kind, value = classes[m]
            entry['obligations'] = {
                'control': {'holder': ['core', i], 'control': ['core', controls[m]]},
                'numerical': {'lane': ['core', i], 'mutation_leaf': value if kind == mpv.TABLE_CLASS else None,
                              'witness': value if kind == mpv.NON_TABLE_CLASS else None},
                'reveal': {'lane': ['core', i], 'step': 1},
                'downstream': {'lane': ['core', i], 'step': 2}}
        keys.append(entry)
    accuracy_plan = {'step': 1, 'event': 'accuracy', 'role': 'accuracy', 'coordinate': 'draws.0.6', 'draw': 99,
                     'bound': 100, 'threshold': 85, 'outcome': 'failure'}
    lanes = [{'lane': i, 'mechanic': ref(p['mechanic']), 'branch': p['branch'], 'user_order': p['user_order'],
              'subject': p['subject'], 'lane_kind': 'random_order', 'teams_sha256': hx(f'teams{i}'),
              'driver_sha256': hx('driver'), 'force': {'draws.0.6': 99} if p['branch'] == 'M' else {},
              'chance_plan': [dict(accuracy_plan)] if p['branch'] == 'M' else []}
             for i, p in enumerate(plan)]
    accuracy = {'step': 1, 'event': 'accuracy', 'role': 'accuracy', 'coordinate': 'draws.0.6', 'draw': 99,
                'threshold': 85, 'witnessed': True}
    requirements = [{'name': name, 'kind': kind, 'met': True, 'detail': '',
                     'witnesses': [{'scenario': 'core', 'lane': 0, 'step': 1}],
                     'admission': {'fragment': ADMISSION, 'sha256': sources[ADMISSION]} if name in exp.reproofs
                     else None} for name, kind in exp.requirements]
    requirements.append({'name': 'boundary.hp_floor', 'kind': 'boundary', 'met': True, 'detail': '',
                         'witnesses': [{'scenario': 'core', 'lane': 0, 'step': 2}], 'admission': None})
    effect = {find(m): [classes[m][1]] for m in exp.members if holder and classes[m][0] == mpv.NON_TABLE_CLASS}
    numerical = {'lanes': [{'scenario': 'core', 'lane': i, 'run_id': NUM_RUN, 'identity_sha256': '0' * 64,
                            'terminal': 'EXACT', 'executed': executed_of(p), 'branch_witnesses': [p['branch']],
                            'effect_witnesses': effect.get(i, []), 'requests': STEPS,
                            'comparisons': [{'step': s, 'equal': True} for s in range(1, STEPS + 1)],
                            'chance': [dict(accuracy)] if p['branch'] == 'M' else [], 'unmapped_state': [],
                            'flags': {k: False for k in mpv.NUMERICAL_FLAGS}} for i, p in enumerate(plan)],
                 'requirements': requirements,
                 'deferred': list(exp.deferred),
                 'mutations': [{'leaf': classes[r][1], 'key': ref(r), 'detected': True, 'errored': False}
                               for r in exp.members if classes[r][0] == mpv.TABLE_CLASS] if holder else
                              [{'leaf': f'{mpv.MOVE_ROW_LEAF_PREFIX}{r[1]}.basePower', 'key': ref(r),
                                'detected': True, 'errored': False} for r in exp.members]}
    label = {i: p.get('label', i) for i, p in enumerate(plan)}
    raw_index = itertools.count()
    hidden_controls = [{'observer': o, 'lanes': [['core', base], ['core', twin]], 'steps': [1, 1],
                        'public_input_sha256': [key_of(base, o, 1)] * 2,
                        'hidden_state_sha256': [hx(f'hidden{base}1'), hx(f'hidden{twin}1')],
                        'view_sha256': [hx(f'full{base}{o}1')] * 2}
                       for base, twin in twins for o in mpv.OBSERVERS]
    final = mode == 'final'
    backend = 'gpu' if final else 'cpu'
    public = {'mode': 'compiled' if final else 'eager', 'backend': backend, 'contract_version': CONTRACT_VERSION,
              'execution': {'platform': backend, 'compiled': final, 'device_kind': 'test accelerator',
                            'compiled_functions': 1 if final else 0, 'eager_step_calls': 0 if final else 5,
                            'execution_sha256': hx('public_execution')},
              'table_selection_sha256': TABLES, 'declaration_sha256': EMPTY_DECLARATION,
              'lanes': [{'scenario': 'core', 'lane': i, 'run_id': PUB_RUN, 'identity_sha256': '0' * 64,
                         'observers': {o: make_views(i, label[i], o, p['branch'], executed_of(p),
                                                     0 if p['user_order'] == 'first' else 1, raw_index)
                                       for o in mpv.OBSERVERS}}
                        for i, p in enumerate(plan)],
              'controls': hidden_controls,
              'mixed_order': [{'scenario': 'core', 'step': 1, 'lanes': list(mixed)}] if mixed else []}
    cases = [make_case(family, i, label[i], o, 1, [ref(p['mechanic'])], i == 0)
             for i, p in enumerate(plan) for o in mpv.OBSERVERS]
    if holder:
        cases += [make_case(family, find(m), label[find(m)], o, 2, [ref(m)], False)
                  for m in exp.members for o in mpv.OBSERVERS]
    artifacts = {name: hx(name) for name in mpv.ARTIFACTS}
    record = {
        'schema': mpv.RECORD_SCHEMA, 'mode': mode, 'family': family,
        'family_table_sha256': sha(raw),
        'keys': keys, 'representatives': [ref(r) for r in exp.representatives],
        'simulator': {'showdown_commit': ENGINE_MECHANICS_REVISION, 'compiled_tree': hx('compiled tree'),
                      'checks': {'head_is_pinned': True, 'compiled_tree_matches_pool': True,
                                 'pool_label_is_pinned': True},
                      'certified': True},
        'engine': {'source_commit': 'a' * 40, 'source_clean': True, 'ported_digest': hx('ported'),
                   'pool_sha256': hx('pool'), 'move_table_sha256': hx('move table')},
        'harness': {'name': mpv.HARNESS_NAME, 'version': mpv.HARNESS_VERSION,
                    'policy_sha256': sources[mpv.HARNESS_POLICY_PATH],
                    'contract_sha256': sources[mpv.HARNESS_CONTRACT_PATH]},
        'sources': sources,
        'artifacts': artifacts,
        'execution': {'numerical_run_id': NUM_RUN, 'public_run_id': PUB_RUN, 'scenario_set_sha256': '0' * 64,
                      'admissions': [{'fragment': ADMISSION, 'sha256': sources[ADMISSION]}]},
        'declaration': {'base': dict(V5_BASE), 'blocks': []},
        'scenarios': [{'name': 'core', 'seed': 'seed-1', 'steps': STEPS, 'legs': ['numerical', 'public'],
                       'lanes': lanes}],
        'numerical': numerical,
        'public': public,
        'three_reader': {'capture_version': 'capture.v1', 'reducer_version': 'reducer.v2',
                         'report_sha256': '0' * 64, 'report': make_report(sources),
                         'bindings': {'declaration_sha256': EMPTY_DECLARATION,
                                      'vocabularies_sha256': hx('vocabularies'),
                                      'item_mapping_sha256': hx('item mapping'),
                                      'feature_masks_sha256': hx('feature masks'),
                                      'table_selection_sha256': TABLES},
                         'cases': cases},
        'verdict': {'state': 'PROVEN', 'public': 'PROVEN', 'three_reader': 'PASS'},
    }
    return seal(record)


def case_of(record: dict, lane: int, observer: str, step: int = 1) -> dict:
    for c in record['three_reader']['cases']:
        d = c['declaration']
        if (d['lane'], d['observer'], d['step']) == (lane, observer, step):
            return c
    raise AssertionError(f'no case at lane {lane} {observer} step {step}')


def drop_cases(record: dict, lanes=(), observers=mpv.OBSERVERS) -> None:
    record['three_reader']['cases'] = [c for c in record['three_reader']['cases']
                                       if not (c['declaration']['lane'] in lanes
                                               and c['declaration']['observer'] in observers)]


def key_entry(record: dict, key: str) -> dict:
    return next(k for k in record['keys'] if k['key'] == key)


def lane_index(record: dict, key: str, branch: str, order: str, role=None) -> int:
    for lane in record['scenarios'][0]['lanes']:
        subject = lane['subject']
        if (lane['mechanic']['key'] == key and lane['branch'] == branch and lane['user_order'] == order
                and (subject['role'] if subject else None) == role):
            return lane['lane']
    raise AssertionError(f'no lane {key}/{branch}/{order}/{role}')


def view(record, lane, observer, step) -> dict:
    return record['public']['lanes'][lane]['observers'][observer][step]


_DEFAULT = object()


class _Tree(unittest.TestCase):
    def raw_table(self) -> bytes:
        return table_bytes()

    def setUp(self):
        self.raw = self.raw_table()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_tree(self.root, self.raw)
        self.table_sha = sha(self.raw)

    def tearDown(self):
        self._tmp.cleanup()

    def record(self, family: str = 'D05', mode: str = 'final') -> dict:
        return make_record(self.root, family, mode, self.raw)

    def check(self, record: dict, pin=_DEFAULT, *, seal_it=True, base_pin=V5_PIN):
        if seal_it:
            seal(record)
        return mpv.check_record(mpv.dump_record(record), root=self.root,
                                family_table_pin=self.table_sha if pin is _DEFAULT else pin, v5_base_pin=base_pin)

    def refuses(self, record: dict, error, text=None):
        with self.assertRaises(error) as cm:
            self.check(record, seal_it=False)
        if text is not None:
            self.assertIn(text, str(cm.exception))
        return cm.exception

    def stage(self, record: dict, manifest_entries=None):
        raw = mpv.dump_record(seal(record))
        rel = f'{mpv.RECORDS_DIR}/{record["family"]}.json'
        write_file(self.root, rel, raw)
        entries = {record['family']: sha(raw)} if manifest_entries is None else manifest_entries
        manifest = mpv.dump_manifest(entries)
        mpath = self.root / 'staged_manifest.json'
        mpath.write_bytes(manifest)
        return (Receipt(mpv.HARNESS_NAME, rel, sha(raw), ENGINE_MECHANICS_REVISION, 'PROVEN'), mpath,
                sha(manifest))

    def verify(self, kind, key, receipt, mpath, msha, pin=_DEFAULT, base_pin=V5_PIN):
        return mpv._verify_receipt_at(kind, key, receipt, root=self.root, manifest_path=mpath, manifest_sha256=msha,
                                      family_table_pin=self.table_sha if pin is _DEFAULT else pin,
                                      v5_base_pin=base_pin)

    def assertNotProven(self, record: dict, part: str, text: str, verdict: str | None = None):
        with self.assertRaises(mpv.NotProven) as cm:
            self.check(record)
        derived = cm.exception.derived
        self.assertNotEqual(derived[part], mpv.REQUIRED_VERDICT[part], derived)
        if verdict is not None:
            self.assertEqual(derived[part], verdict, cm.exception.reasons)
        self.assertTrue(any(text in r for r in cm.exception.reasons), cm.exception.reasons)
        return cm.exception


class _RealTree(_Tree):
    def raw_table(self) -> bytes:
        return real_table_bytes()


# ---- Positive controls --------------------------------------------------------------------------------------------


class ValidRecordTests(_Tree):
    def test_d05_layout(self):
        lanes = self.record()['scenarios'][0]['lanes']
        self.assertEqual(len(lanes), 8)
        got = [(lane['mechanic']['key'], lane['branch'], lane['user_order']) for lane in lanes]
        self.assertEqual(got[:TAKEDOWN], [('doubleedge', b, o) for b in 'SMX' for o in mpv.USER_ORDERS])
        self.assertEqual(got[TAKEDOWN][0], 'takedown')
        self.assertEqual(got[TWIN], got[S_FIRST])

    def test_final_record_passes_check_record(self):
        verified = self.check(self.record())
        self.assertEqual(verified.family, 'D05')
        self.assertEqual(verified.mode, 'final')
        self.assertEqual(verified.keys, frozenset({('move', 'doubleedge'), ('move', 'takedown')}))
        self.assertEqual(dict(verified.verdict), dict(mpv.REQUIRED_VERDICT))

    def test_receipt_verifies_exactly_true_for_every_key(self):
        receipt, mpath, msha = self.stage(self.record())
        for kind, key in (('move', 'doubleedge'), ('move', 'takedown')):
            self.assertIs(self.verify(kind, key, receipt, mpath, msha), True)
        with self.assertRaises(mpv.KeyNotCovered):
            self.verify('move', 'tackle', receipt, mpath, msha)

    def test_holder_families(self):
        for family, kind, key in (('I-leftovers', 'item', 'leftovers'), ('A-rockhead', 'ability', 'rockhead')):
            with self.subTest(family):
                receipt, mpath, msha = self.stage(self.record(family))
                self.assertIs(self.verify(kind, key, receipt, mpath, msha), True)

    def test_leftovers_layout(self):
        lanes = self.record('I-leftovers')['scenarios'][0]['lanes']
        self.assertEqual([lane['subject']['role'] for lane in lanes], ['holder', 'holder', 'control', 'holder'])
        self.assertEqual(lanes[LO_SECOND]['user_order'], 'second')
        self.assertEqual(lanes[LO_TWIN]['user_order'], 'first')

    def test_other_families(self):
        for family in ('SG-haze', 'D06', 'A-drizzle', 'S14', 'I-noeffect'):
            with self.subTest(family):
                self.assertEqual(self.check(self.record(family)).family, family)

    def test_order_unreachable_family_needs_no_mixed_group(self):
        record = self.record('A-drizzle')
        self.assertEqual(record['public']['mixed_order'], [])
        self.assertEqual(self.check(record).family, 'A-drizzle')

    def test_derived_verdicts_of_the_valid_record(self):
        table = mpv.parse_family_table_bytes(table_bytes())
        ev = mpv.evidence_of(self.record(), mpv.expected_coverage(table, 'D05'))
        self.assertEqual(mpv.derive_state_verdict(ev), mpv.Derived('PROVEN', ()))
        self.assertEqual(mpv.derive_public_verdict(ev), mpv.Derived('PROVEN', ()))
        self.assertEqual(mpv.derive_three_reader_verdict(ev), mpv.Derived('PASS', ()))

    def test_production_verifier_refuses_while_the_manifest_is_empty(self):
        receipt = Receipt(mpv.HARNESS_NAME, f'{mpv.RECORDS_DIR}/D05.json', hx('record'), ENGINE_MECHANICS_REVISION,
                          'PROVEN')
        with self.assertRaises(mpv.ReceiptRefused):
            mpv.verify_receipt('move', 'doubleedge', receipt)


# ---- V1: final means authenticated compiled-GPU execution ---------------------------------------------------------


class CompiledGpuTests(_Tree):
    def test_provisional_record_checks_but_never_verifies(self):
        record = self.record(mode='provisional')
        self.assertEqual((record['public']['mode'], record['public']['backend']), ('eager', 'cpu'))
        self.assertEqual(self.check(record).mode, 'provisional')
        receipt, mpath, msha = self.stage(record)
        with self.assertRaises(mpv.ProvisionalRecordRefused):
            self.verify('move', 'doubleedge', receipt, mpath, msha)

    def test_final_compiled_cpu_is_refused(self):
        record = self.record()
        record['public']['backend'] = 'cpu'
        record['public']['execution']['platform'] = 'cpu'
        self.refuses(record, mpv.EligibilityRefused, 'compiled GPU')

    def test_final_eager_is_refused(self):
        record = self.record()
        record['public']['mode'] = 'eager'
        record['public']['execution'].update(compiled=False)
        self.refuses(record, mpv.EligibilityRefused, 'compiled GPU')

    def test_eager_run_labelled_compiled(self):
        for edit in ({'eager_step_calls': 3}, {'compiled_functions': 0}):
            record = self.record()
            record['public']['execution'].update(edit)
            with self.subTest(edit):
                self.refuses(record, mpv.EligibilityRefused, 'eager run labelled compiled')

    def test_mode_and_certificate_disagree(self):
        record = self.record()
        record['public']['execution']['compiled'] = False
        self.refuses(record, mpv.EligibilityRefused, 'disagrees with the execution certificate')
        record = self.record()
        record['public']['execution']['platform'] = 'cpu'
        self.refuses(record, mpv.EligibilityRefused, 'execution platform')

    def test_backend_is_a_closed_identity(self):
        for backend in ('GPU', 'cuda:0', 'tpu', 'gpu (compiled)'):
            record = self.record()
            record['public']['backend'] = backend
            with self.subTest(backend):
                self.refuses(record, mpv.MalformedRecord)

    def test_execution_certificate_is_bound_to_its_artifact(self):
        record = self.record()
        record['public']['execution']['execution_sha256'] = hx('another execution')
        self.refuses(record, mpv.CaptureDigestMismatch, 'public_execution')

    def test_unknown_mode(self):
        record = self.record()
        record['mode'] = 'draft'
        self.refuses(record, mpv.EligibilityRefused)


# ---- V2: deferred obligations -------------------------------------------------------------------------------------


class DeferredObligationTests(_Tree):
    def test_expected_deferred_and_retired(self):
        table = mpv.parse_family_table_bytes(table_bytes())
        d08 = mpv.expected_coverage(table, 'D08')
        self.assertEqual(set(d08.deferred), {'cross_family:SG-reflect:Lock-On under Reflect',
                                             'conditional_reproof:W04:semi-invulnerable Lock-On'})
        d05 = mpv.expected_coverage(table, 'D05')
        self.assertEqual(d05.deferred, ())
        self.assertIn(('reproof:W15:recoil after the W15 stream', 'interaction'), d05.requirements)
        self.assertEqual(d05.reproofs, frozenset({'reproof:W15:recoil after the W15 stream'}))

    def test_retirement_turns_a_conditional_into_a_mandatory_reproof(self):
        def land_w04(d):
            d['families']['SG-reflect'].update(status='TODAY', wire_batch=None)
        exp = mpv.expected_coverage(mpv.parse_family_table(changed(TABLE, land_w04)), 'D08')
        self.assertEqual(exp.deferred, ())
        names = dict(exp.requirements)
        self.assertEqual(names['reproof:W04:semi-invulnerable Lock-On'], 'interaction')
        self.assertEqual(names['cross_family:SG-reflect:Lock-On under Reflect'], 'interaction')

    def test_provisional_may_defer_named_obligations(self):
        record = self.record('D08', 'provisional')
        self.assertEqual(len(record['numerical']['deferred']), 2)
        self.assertEqual(self.check(record).mode, 'provisional')

    def test_final_may_not_have_unresolved_deferred_obligations(self):
        self.refuses(self.record('D08'), mpv.DeferredObligationRefused, 'final record')

    def test_deferred_must_be_named_exactly(self):
        for edit in (lambda d: d.pop(), lambda d: d.append('cross_family:SG-reflect:something else')):
            record = self.record('D08', 'provisional')
            edit(record['numerical']['deferred'])
            with self.subTest(edit):
                self.refuses(record, mpv.DeferredObligationRefused, 'name exactly')
        record = self.record('D05')
        record['numerical']['deferred'] = ['cross_family:A-rockhead:recoil blocked']
        self.refuses(record, mpv.DeferredObligationRefused)

    def test_deferred_obligation_is_not_a_requirement(self):
        record = self.record('D08', 'provisional')
        name = record['numerical']['deferred'][0]
        record['numerical']['requirements'].append({'name': name, 'kind': 'interaction', 'met': True, 'detail': '',
                                                    'witnesses': [{'scenario': 'core', 'lane': 0, 'step': 1}],
                                                    'admission': None})
        self.refuses(record, mpv.DeferredObligationRefused, 'recorded as requirements')

    def test_retired_reproof_is_mandatory_and_linked_to_its_admission(self):
        name = 'reproof:W15:recoil after the W15 stream'
        record = self.record()
        record['numerical']['requirements'] = [r for r in record['numerical']['requirements'] if r['name'] != name]
        self.assertNotProven(record, 'state', f'{name!r} (derived from the specification) is not recorded', 'THIN')
        record = self.record()
        next(r for r in record['numerical']['requirements'] if r['name'] == name)['admission'] = None
        self.refuses(record, mpv.EvidenceBindingRefused, 'links its admission fragment')
        record = self.record()
        next(r for r in record['numerical']['requirements'] if r['name'] == name)['admission'] = {
            'fragment': 'gpu_engine/ported/b99_other.json', 'sha256': hx('other')}
        self.refuses(record, mpv.EvidenceBindingRefused, 'not an admission of this execution')
        record = self.record()
        record['numerical']['requirements'][0]['admission'] = {'fragment': ADMISSION,
                                                               'sha256': record['sources'][ADMISSION]}
        self.refuses(record, mpv.EvidenceBindingRefused, 'only a retired conditional re-proof')


# ---- V3: whole view -----------------------------------------------------------------------------------------------


class WholeViewTests(_Tree):
    def test_seven_oracle_groups_are_not_a_whole_view(self):
        record = self.record()
        case = case_of(record, S_FIRST, 'p1')
        self.assertEqual(case['declaration']['oracle_groups'], list(mpv.ORACLE_GROUPS))
        case['mask'] = partial_mask()
        case['declaration']['reducer_case_ids'] = [T1_CASE]
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'asserts every compared cell')

    def test_a_whole_view_names_its_b07_case(self):
        record = self.record()
        case_of(record, S_FIRST, 'p1')['declaration']['reducer_case_ids'] = [T1_CASE]
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'reviewed B07 case')

    def test_one_short_field_is_not_whole(self):
        for field in mpv.COMPARED_FIELDS:
            record = self.record()
            case = case_of(record, S_FIRST, 'p2')
            n = len(case['mask'][field]) * 4
            cells = 1
            for d in mpv.FIELD_SHAPES[field]:
                cells *= d
            case['mask'][field] = mpv.mask_hex([i != cells - 1 for i in range(cells)])
            with self.subTest(field):
                self.refuses(seal(record), mpv.EvidenceBindingRefused)
            self.assertGreaterEqual(n, cells)

    def test_explicitly_partial_t1_case_is_accepted_but_not_whole(self):
        record = self.record()
        case = case_of(record, M_FIRST, 'p1')
        case['mask'] = partial_mask()
        case['declaration']['reducer_case_ids'] = [T1_CASE]
        self.assertEqual(self.check(record).family, 'D05')
        case['declaration']['whole_view'] = True
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'whole-view')

    def test_a_partial_mask_cannot_carry_a_b07_case(self):
        record = self.record()
        case_of(record, M_FIRST, 'p1')['mask'] = partial_mask()
        self.refuses(seal(record), mpv.EvidenceBindingRefused, "required by reducer case 'v5.random_order_lane'")

    def test_whole_view_per_observer(self):
        record = self.record()
        case_of(record, S_FIRST, 'p2')['declaration']['whole_view'] = False
        self.assertNotProven(record, 'three_reader', 'whole-view case for p2', 'FAIL')

    def test_b07_cases_bound_by_name(self):
        edits = {
            'absent': lambda r: r['cases'].pop(0),
            'narrowed': lambda r: r['cases'][1]['facts'].pop(),
            'another batch': lambda r: r['cases'][2].update(added_by='PV3'),
            'no joint match': lambda r: r['cases'][0].update(joint_match=0),
        }
        for name, edit in edits.items():
            record = self.record()
            edit(record['three_reader']['report'])
            with self.subTest(name):
                if name in ('narrowed', 'another batch'):
                    # the random-order cases name the B07 random-order case; with its definition broken the whole-view
                    # claim itself refuses, otherwise the cohort result fails by name
                    try:
                        self.assertNotProven(record, 'three_reader', 'B07', 'FAIL')
                    except mpv.EvidenceBindingRefused:
                        pass
                else:
                    self.assertNotProven(record, 'three_reader', 'B07', 'FAIL')

    def test_cohort_must_pass(self):
        record = self.record()
        record['three_reader']['report'].update(passed=False, failures=['no compared step'])
        self.assertNotProven(record, 'three_reader', 'cohort did not pass', 'FAIL')
        record = self.record()
        record['three_reader']['report']['schema'] = 'pokezero.v6-reader-parity.v1'
        self.assertNotProven(record, 'three_reader', 'reducer schema', 'FAIL')

    def test_declared_blocks_are_part_of_the_whole_view(self):
        record = self.record()
        digest = mpv.declaration_sha256(V5_BASE, [BLOCK])
        record['declaration']['blocks'] = [copy.deepcopy(BLOCK)]
        record['public']['declaration_sha256'] = digest
        record['three_reader']['bindings']['declaration_sha256'] = digest
        record['three_reader']['report'].update(declaration_sha256=digest, declared_blocks=['side_timers.v1'])
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'names every declared block')
        for o in mpv.OBSERVERS:
            case_of(record, S_FIRST, o)['oracle_blocks'] = ['side_timers.v1']
        self.assertEqual(self.check(record).family, 'D05')

    def test_mask_digest_and_bitmap_shape(self):
        record = self.record()
        case_of(record, M_FIRST, 'p1')['oracle_mask_sha256'] = hx('another mask')
        self.refuses(record, mpv.EvidenceBindingRefused, 'oracle_mask_sha256')
        record = self.record()
        case = case_of(record, M_FIRST, 'p1')
        case['mask']['legal_action_mask'] = 'ffff'          # 9 cells: the 16th bit is padding
        self.refuses(seal(record), mpv.MalformedRecord, 'padding bit')
        record = self.record()
        case_of(record, M_FIRST, 'p1')['mask']['attention_mask'] = 'ff'
        self.refuses(seal(record), mpv.MalformedRecord)

    def test_bitmap_helpers(self):
        self.assertEqual(mpv.mask_hex([True, False, False, False, False, False, False, False, True]), '8080')
        self.assertEqual(mpv.full_mask_hex('legal_action_mask'), 'ff80')
        self.assertEqual(len(mpv.full_mask_hex('categorical_ids')), 2 * ((29 * 41 + 7) // 8))


# ---- V4: reader input keys ----------------------------------------------------------------------------------------


class ReaderInputKeyTests(_Tree):
    def test_comparison_key_is_the_reducer_formula(self):
        payload = {'contract_version': 'c', 'observer_side': 1, 'own_request_sha256': 'a' * 64,
                   'owning_prefix_sha256': 'b' * 64, 'table_selection_sha256': 'd' * 64}
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8'))
        self.assertEqual(mpv.comparison_key('c', 1, 'a' * 64, 'b' * 64, 'd' * 64), expected.hexdigest())
        self.assertEqual(mpv.COMPARISON_KEY_FIELDS, tuple(sorted(payload)))

    def test_reducer_source_agrees(self):
        path = mpv.REPO_ROOT / 'src/pokezero/v6_reader_parity.py'
        if not path.exists():
            self.skipTest('src/pokezero/v6_reader_parity.py is not in this tree')
        source = path.read_text(encoding='utf-8')
        found = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('COMPARISON_KEY_FIELDS', 'SCHEMA', 'READERS'):
                    found[node.targets[0].id] = ast.literal_eval(node.value)
        self.assertEqual(found['COMPARISON_KEY_FIELDS'], mpv.COMPARISON_KEY_FIELDS)
        self.assertEqual(found['SCHEMA'], mpv.REDUCER_SCHEMA)
        self.assertEqual(found['READERS'], mpv.READERS)

    def test_one_reader_consumed_another_input(self):
        record = self.record()
        case_of(record, M_FIRST, 'p2')['inputs']['wire_fold'] = hx('another input')
        self.assertNotProven(record, 'three_reader', 'READER_INPUT_KEY', 'FAIL')

    def test_three_copies_of_a_wrong_key(self):
        record = self.record()
        wrong = mpv.comparison_key(CONTRACT_VERSION, 0, hx('reqX'), hx('prefixX'), hx('other tables'))
        case_of(record, M_FIRST, 'p1')['inputs'] = {r: wrong for r in mpv.READERS}
        self.assertNotProven(record, 'three_reader', 'READER_INPUT_KEY', 'FAIL')

    def test_step_fields_change_the_key(self):
        record = self.record()
        view(record, M_FIRST, 'p1', 1)['owning_prefix_sha256'] = hx('another history')
        self.assertNotProven(record, 'three_reader', 'READER_INPUT_KEY', 'FAIL')
        record = self.record()
        record['public']['contract_version'] = 'pokezero.training_contract.v4'
        self.assertNotProven(record, 'three_reader', 'READER_INPUT_KEY', 'FAIL')


# ---- V5 and ruling 12: cases and controls joined to captured steps -------------------------------------------------


class CaptureJoinTests(_Tree):
    def test_case_address_is_unique(self):
        record = self.record()
        twin = copy.deepcopy(case_of(record, M_FIRST, 'p1'))
        twin['case_id'] = 'duplicate address'
        record['three_reader']['cases'].append(twin)
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'already the address')

    def test_case_names_the_bound_capture(self):
        record = self.record()
        case_of(record, M_FIRST, 'p1')['declaration']['capture_sha256'] = hx('another capture')
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'bound public capture')

    def test_reducer_case_ids_are_real(self):
        record = self.record()
        case_of(record, M_FIRST, 'p1')['declaration']['reducer_case_ids'] = ['v5.post_hoc_case']
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'not a case of the bound reducer report')
        record = self.record()
        case_of(record, M_FIRST, 'p1')['declaration']['reducer_case_ids'] = ['v5.scripted_lane']
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'is a scripted case')

    def test_case_bindings(self):
        edits = {
            'declaration digest': lambda c: c['declaration'].update(oracle_groups=['own_core']),
            'another family': lambda c: c['declaration'].update(family='D06'),
            'a key outside the family': lambda c: c['declaration']['keys'].append({'kind': 'move', 'key': 'tackle'}),
            'not a public lane': lambda c: c['declaration'].update(lane=99),
            'not a compared step': lambda c: c['declaration'].update(step=7),
            'a terminal step': lambda c: c['declaration'].update(step=STEPS),
            'execution after the case': lambda c: c['declaration'].update(execution_step=2),
        }
        for name, edit in edits.items():
            record = self.record()
            edit(case_of(record, M_FIRST, 'p1'))
            with self.subTest(name):
                self.refuses(record, mpv.EvidenceBindingRefused)

    def test_declaration_digest_is_recomputed(self):
        record = self.record()
        case_of(record, M_FIRST, 'p1')['declaration']['oracle_groups'] = ['own_core']
        self.assertEqual(self.check(record).family, 'D05')

    def test_controls_name_the_compared_step(self):
        record = self.record()
        record['public']['controls'][0]['steps'] = [STEPS, STEPS]
        self.assertNotProven(record, 'public', 'not a compared, unrefused view', 'THIN')

    def test_control_digests_are_joined(self):
        edits = {
            'not the recomputed comparison keys': lambda c: c['public_input_sha256'].__setitem__(
                1, hx('another input')),
            'not the captured ones': lambda c: c['hidden_state_sha256'].__setitem__(1, hx('another hidden state')),
            'agreed full views': lambda c: c['view_sha256'].__setitem__(1, hx('another view')),
        }
        for text, edit in edits.items():
            record = self.record()
            edit(record['public']['controls'][0])
            with self.subTest(text):
                self.assertNotProven(record, 'public', text, 'THIN')

    def test_control_with_equal_hidden_states(self):
        record = self.record()
        view(record, TWIN, 'p1', 1)['hidden_state_sha256'] = view(record, S_FIRST, 'p1', 1)['hidden_state_sha256']
        record['public']['controls'][0]['hidden_state_sha256'][1] = view(record, S_FIRST, 'p1', 1)[
            'hidden_state_sha256']
        self.assertNotProven(record, 'public', 'hidden states are equal', 'THIN')

    def test_hidden_state_control_per_observer(self):
        record = self.record()
        record['public']['controls'] = [c for c in record['public']['controls'] if c['observer'] != 'p2']
        self.assertNotProven(record, 'public', 'no valid hidden-state control for p2', 'THIN')

    def test_hidden_control_per_member_with_h(self):
        record = self.record('SG-haze')
        record['public']['controls'] = []
        self.assertNotProven(record, 'public', 'branch H', 'THIN')

    def test_mixed_order_uses_captured_first_movers(self):
        record = self.record()
        for o in mpv.OBSERVERS:
            view(record, S_SECOND, o, 1)['first_mover'] = 0
        self.assertEqual(record['scenarios'][0]['lanes'][S_SECOND]['user_order'], 'second')
        self.assertNotProven(record, 'public', 'not both 0 and 1', 'THIN')

    def test_mixed_order_edits(self):
        edits = {'no valid mixed-order step group': lambda r: r['public'].update(mixed_order=[]),
                 'not both 0 and 1': lambda r: r['public']['mixed_order'][0].update(lanes=[S_FIRST, M_FIRST]),
                 'not a random-order lane': lambda r: r['scenarios'][0]['lanes'][S_SECOND].update(
                     lane_kind='scripted'),
                 'different first movers': lambda r: view(r, S_SECOND, 'p2', 1).update(first_mover=0)}
        for text, edit in edits.items():
            record = self.record()
            edit(record)
            with self.subTest(text):
                try:
                    self.assertNotProven(record, 'public', text, 'THIN')
                except mpv.EvidenceBindingRefused:
                    self.assertEqual(text, 'not a random-order lane')   # the lane's B07 case is now another kind

    def test_mixed_order_cases(self):
        record = self.record()
        drop_cases(record, lanes=(S_SECOND,))
        self.assertNotProven(record, 'three_reader', 'mixed-order group', 'FAIL')

    def test_hidden_state_control_cases(self):
        record = self.record()
        drop_cases(record, lanes=(TWIN,))
        self.assertNotProven(record, 'public', 'agreed full views', 'THIN')

    def test_step_domain(self):
        edits = {
            'capture step off by one': lambda r: view(r, M_FIRST, 'p1', 1).update(capture_step=1),
            'initial with a capture step': lambda r: view(r, M_FIRST, 'p1', 0).update(capture_step=0),
            'step 0 not initial': lambda r: view(r, M_FIRST, 'p1', 1).update(step=0, capture_step=None),
            'repeated raw index': lambda r: view(r, M_FIRST, 'p1', 1).update(
                raw_index=view(r, M_FIRST, 'p2', 1)['raw_index']),
            'repeated capture step id': lambda r: view(r, M_FIRST, 'p1', 1).update(
                capture_step_id=view(r, M_FIRST, 'p2', 1)['capture_step_id']),
        }
        for name, edit in edits.items():
            record = self.record()
            edit(record)
            with self.subTest(name):
                self.refuses(seal(record), mpv.StepDomainRefused)

    def test_random_order_initial_without_mover_needs_a_scripted_control(self):
        record = self.record()
        for o in mpv.OBSERVERS:
            view(record, S_FIRST, o, 0).update(compared=False, refusal={'kind': mpv.RANDOM_ORDER_NO_MOVER,
                                                                         'error': 'no first mover'})
        self.assertNotProven(record, 'public', 'no scripted control of the same initial decision', 'THIN')
        lanes = record['scenarios'][0]['lanes']
        lanes[TWIN].update(lane_kind='scripted', teams_sha256=lanes[S_FIRST]['teams_sha256'])
        for o in mpv.OBSERVERS:
            case_of(record, TWIN, o)['declaration']['reducer_case_ids'] = ['v5.scripted_lane']
        self.assertEqual(self.check(record).family, 'D05')

    def test_the_excuse_is_only_for_a_random_order_initial_boundary(self):
        record = self.record()
        view(record, M_FIRST, 'p1', 2).update(compared=False, refusal={'kind': mpv.RANDOM_ORDER_NO_MOVER,
                                                                        'error': 'x'})
        self.assertNotProven(record, 'public', 'required view refused', 'THIN')

    def test_wait_and_terminal_boundaries_are_not_reader_comparisons(self):
        record = self.record()
        view(record, M_FIRST, 'p2', 2).update(boundary='wait', compared=False)
        self.assertEqual(self.check(record).family, 'D05')


# ---- V6: execution witnesses --------------------------------------------------------------------------------------


class ExecutionWitnessTests(_Tree):
    def test_integration_case_needs_a_linked_execution(self):
        record = self.record()
        for o in mpv.OBSERVERS:
            case_of(record, TAKEDOWN, o)['declaration']['execution_step'] = None
        self.assertNotProven(record, 'three_reader', 'linked to an observed execution', 'FAIL')

    def test_a_key_in_the_case_is_not_a_witness(self):
        record = self.record()
        for o in mpv.OBSERVERS:
            view(record, TAKEDOWN, o, 1)['execution_witnesses'] = []
            view(record, TAKEDOWN, o, 2)['execution_witnesses'] = [{'kind': 'move', 'key': 'takedown'}]
        error = self.assertNotProven(record, 'three_reader', 'linked to an observed execution')
        self.assertIn("('move', 'takedown')", ' '.join(error.reasons))

    def test_case_must_sit_at_the_first_actionable_request(self):
        record = self.record()
        for o in mpv.OBSERVERS:
            view(record, TAKEDOWN, o, 0)['execution_witnesses'] = [{'kind': 'move', 'key': 'takedown'}]
            case_of(record, TAKEDOWN, o)['declaration']['execution_step'] = 0
        self.assertNotProven(record, 'three_reader', 'linked to an observed execution', 'FAIL')

    def test_terminal_only_execution(self):
        record = self.record()
        for o in mpv.OBSERVERS:
            view(record, TAKEDOWN, o, 1)['execution_witnesses'] = []
            view(record, TAKEDOWN, o, STEPS)['execution_witnesses'] = [{'kind': 'move', 'key': 'takedown'}]
        self.assertNotProven(record, 'three_reader', 'linked to an observed execution', 'FAIL')

    def test_mechanic_never_observed_publicly(self):
        record = self.record()
        view(record, M_SECOND, 'p2', 1)['execution_witnesses'] = []
        self.assertNotProven(record, 'public', 'never observed executing', 'THIN')

    def test_downstream_must_be_after_the_execution(self):
        record = self.record('I-leftovers')
        key_entry(record, 'leftovers')['obligations']['downstream']['step'] = 1
        self.assertNotProven(record, 'three_reader', 'downstream obligation has no passing p1 case', 'FAIL')

    def test_reveal_and_downstream_need_passing_cases_for_both_observers(self):
        for name in ('reveal', 'downstream'):
            record = self.record('I-leftovers')
            key_entry(record, 'leftovers')['obligations'][name]['step'] = STEPS
            with self.subTest(name):
                self.assertNotProven(record, 'three_reader', f'{name} obligation has no passing p1 case', 'FAIL')


# ---- V7: chance evidence against the pinned scenario contract ------------------------------------------------------


class ChanceContractTests(_Tree):
    def plan(self, record, lane=M_FIRST):
        return record['scenarios'][0]['lanes'][lane]['chance_plan'][0]

    def chance(self, record, lane=M_FIRST):
        return record['numerical']['lanes'][lane]['chance']

    def test_outcome_rule(self):
        self.assertEqual(mpv.chance_outcome(84, 85), 'success')
        self.assertEqual(mpv.chance_outcome(85, 85), 'failure')
        self.assertIsNone(mpv.chance_outcome(3, None))

    def test_inconsistent_contracts(self):
        edits = {
            'inconsistent threshold': lambda p, f: p.update(outcome='success'),
            'outside': lambda p, f: p.update(draw=100) or f.update({'draws.0.6': 100}),
            'no-draw entry': lambda p, f: p.update(draw=None) or f.clear(),
            'force plan': lambda p, f: f.update({'draws.0.6': 3}),
            'does not draw': lambda p, f: f.update({'draws.0.4': 15}),
            'exceeds the bound': lambda p, f: p.update(threshold=101),
        }
        for text, edit in edits.items():
            record = self.record()
            lane = record['scenarios'][0]['lanes'][M_FIRST]
            edit(lane['chance_plan'][0], lane['force'])
            with self.subTest(text):
                self.refuses(seal(record), mpv.ChanceContractRefused, text)

    def test_omitted_required_roll_even_when_others_are_witnessed(self):
        record = self.record()
        self.chance(record).clear()
        self.assertNotProven(record, 'state', 'required roll omitted', 'THIN')

    def test_inconsistent_observed_threshold_with_witnessed_true(self):
        record = self.record()
        self.chance(record)[0].update(threshold=100, witnessed=True)
        self.assertNotProven(record, 'state', 'inconsistent threshold', 'THIN')

    def test_other_draw(self):
        record = self.record()
        self.chance(record)[0]['draw'] = 0
        self.assertNotProven(record, 'state', 'drew 0', 'THIN')

    def test_unplanned_roll(self):
        record = self.record()
        self.chance(record).append({'step': 1, 'event': 'crit', 'role': 'crit', 'coordinate': 'draws.0.4',
                                    'draw': 15, 'threshold': None, 'witnessed': True})
        self.assertNotProven(record, 'state', 'unplanned roll', 'THIN')

    def test_drawn_where_no_draw_is_required(self):
        record = self.record()
        record['scenarios'][0]['lanes'][M_FIRST]['chance_plan'].append(
            {'step': 2, 'event': 'secondary', 'role': 'secondary', 'coordinate': 'secondary.0', 'draw': None,
             'bound': 100, 'threshold': None, 'outcome': None})
        self.chance(record).append({'step': 2, 'event': 'secondary', 'role': 'secondary', 'coordinate': 'secondary.0',
                                    'draw': 5, 'threshold': None, 'witnessed': True})
        self.assertNotProven(record, 'state', 'requires no draw', 'THIN')

    def test_unwitnessed_roll(self):
        record = self.record()
        self.chance(record)[0]['witnessed'] = False
        self.assertNotProven(record, 'state', 'not witnessed', 'THIN')

    def test_miss_lane_needs_a_failing_roll(self):
        record = self.record()
        lane = record['scenarios'][0]['lanes'][M_FIRST]
        lane['chance_plan'][0].update(draw=0, outcome='success')
        lane['force']['draws.0.6'] = 0
        self.chance(record)[0]['draw'] = 0
        self.assertNotProven(record, 'state', 'miss lane without a failing threshold roll', 'THIN')


# ---- V8: the specification chooses mutation or witness ------------------------------------------------------------


class NumericalClassTests(_Tree):
    def check_with(self, family, edit, mode='final'):
        """make_record and check_record under an edited copy of TABLE written to the tree."""
        raw = table_bytes(changed(TABLE, edit))
        write_file(self.root, mpv.FAMILY_TABLE_PATH, raw)
        record = seal(make_record(self.root, family, mode, raw))
        return lambda: mpv.check_record(mpv.dump_record(record), root=self.root, family_table_pin=sha(raw),
                                        v5_base_pin=V5_PIN)

    def test_the_valid_leaf_is_a_listed_leaf_at_an_index(self):
        record = self.record('I-leftovers')
        self.assertEqual(key_entry(record, 'leftovers')['obligations']['numerical']['mutation_leaf'],
                         '.items.leftovers[3]')

    def test_record_cannot_choose_a_witness_over_a_specified_table_leaf(self):
        record = self.record('I-leftovers')
        key_entry(record, 'leftovers')['obligations']['numerical'].update(mutation_leaf=None,
                                                                          witness='the heal line is the witness')
        self.refuses(record, mpv.ObligationEvidenceRefused, 'chooses table')

    def test_record_leaf_must_be_a_specified_leaf(self):
        for leaf in ('.items.other[3]', '.items.leftovers', 'leaf.elsewhere', '.items.leftovers[x]'):
            record = self.record('I-leftovers')
            key_entry(record, 'leftovers')['obligations']['numerical']['mutation_leaf'] = leaf
            with self.subTest(leaf):
                self.refuses(record, mpv.ObligationEvidenceRefused, 'chooses table')

    def test_specified_mutation_must_be_detected_at_the_named_leaf(self):
        record = self.record('I-leftovers')
        record['numerical']['mutations'] = []
        self.assertNotProven(record, 'state', 'no mutation self-test', 'THIN')
        record = self.record('I-leftovers')
        record['numerical']['mutations'][0]['leaf'] = '.items.leftovers[4]'
        self.assertNotProven(record, 'state', "mutation '.items.leftovers[3]' is not a detected mutation", 'THIN')

    def test_specified_witness(self):
        record = self.record('A-rockhead')
        key_entry(record, 'rockhead')['obligations']['numerical'].update(mutation_leaf='.x[0]', witness=None)
        self.refuses(record, mpv.ObligationEvidenceRefused, 'chooses non_table')
        record = self.record('A-rockhead')
        key_entry(record, 'rockhead')['obligations']['numerical']['witness'] = 'another witness'
        self.refuses(record, mpv.ObligationEvidenceRefused, 'chooses non_table')
        record = self.record('A-rockhead')
        for lane in record['numerical']['lanes']:
            lane['effect_witnesses'] = []
        self.assertNotProven(record, 'state', 'is not observed on lane', 'THIN')

    def test_unclassified_member_is_not_proven(self):
        run = self.check_with('I-leftovers', lambda d: d['spec']['member_checks'].pop('I-leftovers'))
        with self.assertRaises(mpv.NotProven) as cm:
            run()
        self.assertTrue(any('does not classify' in r for r in cm.exception.reasons), cm.exception.reasons)

    def test_await_wire_member_makes_a_today_family_unprovable(self):
        def edit(d):
            d['spec']['member_checks']['I-leftovers']['leftovers']['numerical'] = {'class': 'await_wire',
                                                                                     'wire_batch': 'W04'}
        table = mpv.parse_family_table(changed(TABLE, edit))
        with self.assertRaises(mpv.FamilyNotProvable):
            mpv.expected_coverage(table, 'I-leftovers')

    def test_move_row_member_needs_an_own_row_mutation(self):
        record = self.record()
        for m in record['numerical']['mutations']:
            if m['key']['key'] == 'takedown':
                m['leaf'] = 'effects.recoil'
        self.assertNotProven(record, 'state', 'own-row mutation', 'THIN')

    def test_boundaries_are_required_numerical_lanes(self):
        record = self.record()
        record['numerical']['requirements'] = [r for r in record['numerical']['requirements']
                                               if r['name'] != 'boundary:doubleedge:0']
        self.assertNotProven(record, 'state', "'boundary:doubleedge:0'", 'THIN')
        def add_boundary(d):
            d['spec']['member_checks']['D05']['takedown']['boundaries'] = [
                {'case': 'a takedown boundary', 'sim': 'data/moves.ts:40'}]
        self.assertEqual(self.check_with('D05', add_boundary)().family, 'D05')   # make_record records it
        raw = table_bytes(changed(TABLE, add_boundary))
        record = make_record(self.root, 'D05', 'final', raw)
        record['numerical']['requirements'] = [r for r in record['numerical']['requirements']
                                               if r['name'] != 'boundary:takedown:0']
        with self.assertRaises(mpv.NotProven) as cm:
            mpv.check_record(mpv.dump_record(seal(record)), root=self.root, family_table_pin=sha(raw),
                             v5_base_pin=V5_PIN)
        self.assertTrue(any("'boundary:takedown:0'" in r for r in cm.exception.reasons), cm.exception.reasons)


# ---- V9: artifact and source joins --------------------------------------------------------------------------------


class ArtifactJoinTests(_Tree):
    def test_harness_digests_are_closure_entries(self):
        for field in ('policy_sha256', 'contract_sha256'):
            record = self.record()
            record['harness'][field] = hx('another policy')
            with self.subTest(field):
                self.refuses(record, mpv.EvidenceBindingRefused, f'harness.{field}')

    def test_scenarios_are_bound_to_the_execution(self):
        record = self.record()
        record['execution']['scenario_set_sha256'] = hx('other scenarios')
        self.refuses(record, mpv.EvidenceBindingRefused, 'scenario_set_sha256')

    def test_lane_identity_and_run(self):
        record = self.record()
        record['numerical']['lanes'][M_FIRST]['identity_sha256'] = hx('another team')
        self.refuses(record, mpv.EvidenceBindingRefused, 'reviewed identity')
        record = self.record()
        record['public']['lanes'][M_FIRST]['run_id'] = NUM_RUN
        self.refuses(record, mpv.EvidenceBindingRefused, 'run_id')
        record = self.record()
        record['execution']['public_run_id'] = NUM_RUN
        self.refuses(record, mpv.EvidenceBindingRefused, 'separately authenticated')
        record = self.record()
        record['scenarios'][0]['lanes'][M_FIRST]['driver_sha256'] = hx('another driver')
        record['execution']['scenario_set_sha256'] = mpv.scenario_set_sha256(record['scenarios'])
        self.refuses(record, mpv.EvidenceBindingRefused, 'reviewed identity')

    def test_admissions(self):
        record = self.record()
        record['execution']['admissions'][0]['sha256'] = hx('another fragment')
        self.refuses(record, mpv.EvidenceBindingRefused, 'closure entry')
        record = self.record()
        record['execution']['admissions'][0]['fragment'] = 'gpu_engine/other/b00_test.json'
        self.refuses(record, mpv.MalformedRecord)
        record = self.record()
        record['execution']['admissions'] = []
        self.refuses(record, mpv.MalformedRecord)

    def test_report_joins(self):
        record = self.record()
        record['three_reader']['report']['capture_sha256'] = hx('another capture')
        self.refuses(seal(record), mpv.CaptureDigestMismatch, 'reader_capture')
        record = self.record()
        record['three_reader']['report']['failures'] = ['edited after binding']
        self.refuses(record, mpv.CaptureDigestMismatch, 'digest of the bound report')
        record = self.record()
        record['artifacts']['reducer_report'] = hx('another report')
        self.refuses(record, mpv.CaptureDigestMismatch, 'artifacts.reducer_report')

    def test_source_bindings(self):
        record = self.record()
        sb = record['three_reader']['report']['source_bindings']
        sb['wire_fold'] = f'gpu_engine/public_wire.py@{hx("old bytes")}'
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'not a closure entry')
        record = self.record()
        sb = record['three_reader']['report']['source_bindings']
        sb['wire_fold'] = sb['training_device']
        self.refuses(seal(record), mpv.EvidenceBindingRefused, 'not independent')
        record = self.record()
        sb = record['three_reader']['report']['source_bindings']
        sb['live_python'] = f'src/pokezero/live_protocol_actor.py@{record["sources"]["src/pokezero/live_protocol_actor.py"]}'
        self.refuses(seal(record), mpv.EvidenceBindingRefused, mpv.LIVE_ADAPTER_PATH)
        record = self.record()
        record['three_reader']['report']['source_bindings']['oracle'] = 'device engine'
        self.refuses(seal(record), mpv.MalformedRecord)

    def test_record_bindings(self):
        record = self.record()
        record['three_reader']['bindings']['table_selection_sha256'] = hx('another binding')
        self.refuses(record, mpv.EvidenceBindingRefused)


# ---- V10: table equality re-derived -------------------------------------------------------------------------------


class TableEqualityTests(_Tree):
    def test_record_supplied_rows_equal_is_malformed(self):
        record = self.record()
        key_entry(record, 'takedown')['table_comparison'] = {'rows_equal': True, 'unhandled_handlers': []}
        self.refuses(seal(record), mpv.MalformedRecord)

    def test_rows_are_compared_here(self):
        record = self.record()
        key_entry(record, 'takedown')['table_comparison']['engine']['basePower'] = 90
        self.refuses(seal(record), mpv.RidingArgumentRefused, "['basePower']")

    def test_simulator_row_of_another_move(self):
        record = self.record()
        tc = key_entry(record, 'takedown')['table_comparison']
        tc['simulator']['id'] = tc['engine']['id'] = 'tackle'
        self.refuses(seal(record), mpv.RidingArgumentRefused, 'row of')

    def test_handler_coverage(self):
        record = self.record()
        key_entry(record, 'takedown')['table_comparison']['handlers'].append(
            {'scope': 'condition', 'name': 'onResidual', 'coverage': 'UNHANDLED'})
        self.refuses(seal(record), mpv.RidingArgumentRefused, 'onResidual')

    def test_projection_shape(self):
        record = self.record()
        del key_entry(record, 'takedown')['table_comparison']['engine']['heal']
        self.refuses(seal(record), mpv.MalformedRecord)
        record = self.record()
        key_entry(record, 'takedown')['table_comparison']['projection'] = 'move_row.v0'
        self.refuses(seal(record), mpv.MalformedRecord)

    def test_rows_are_bound_by_artifact(self):
        record = self.record()
        key_entry(record, 'takedown')['table_comparison']['handlers'][0]['coverage'] = 'POLICY_EXEMPT'
        self.refuses(record, mpv.CaptureDigestMismatch, 'table_rows')
        self.assertEqual(self.check(record).family, 'D05')


# ---- Ruling 10: the declaration digest ----------------------------------------------------------------------------


class DeclarationDigestTests(_Tree):
    def test_empty_declaration_digest_is_the_canonical_payload(self):
        text = ('{"base":{"contract_descriptor_sha256":"%s","observation_schema":"pokezero.observation.v5",'
                '"training_schema":"pokezero.training_contract.v5"},"blocks":[],'
                '"observation_schema":"pokezero.observation.v6","schema":"pokezero.v6.block_declaration.v1",'
                '"training_schema":"pokezero.training_contract.v6"}') % V5_PIN
        self.assertEqual(mpv.declaration_sha256(V5_BASE, []), sha(text.encode('ascii')))

    def test_v6_contract_constants_agree(self):
        path = mpv.REPO_ROOT / 'src/pokezero/v6_contract.py'
        if not path.exists():
            self.skipTest('src/pokezero/v6_contract.py is not in this tree')
        found = {}
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant):
                    found[node.targets[0].id] = node.value.value
        self.assertEqual(found['V6_DECLARATION_SCHEMA'], mpv.V6_DECLARATION_SCHEMA)
        self.assertEqual(found['OBSERVATION_SCHEMA_VERSION_V6'], mpv.OBSERVATION_SCHEMA_VERSION_V6)
        self.assertEqual(found['TRAINING_CONTRACT_SCHEMA_V6'], mpv.TRAINING_CONTRACT_SCHEMA_V6)

    def test_unpinned_v5_base_refuses(self):
        self.assertIsNone(mpv.V5_BASE_CONTRACT_DESCRIPTOR_SHA256)
        with self.assertRaises(mpv.DeclarationBindingRefused):
            self.check(self.record(), base_pin=None)
        with self.assertRaises(mpv.DeclarationBindingRefused):
            mpv.check_record(mpv.dump_record(self.record()), root=self.root, family_table_pin=self.table_sha)

    def test_another_base(self):
        with self.assertRaises(mpv.DeclarationBindingRefused):
            self.check(self.record(), base_pin=hx('another v5 base'))
        record = self.record()
        record['declaration']['base']['training_schema'] = 'pokezero.training_contract.v4'
        self.refuses(record, mpv.DeclarationBindingRefused)

    def test_no_zero_digest_none_digest_or_hand_typed_v5(self):
        for bad in ('0' * 64, sha(b'null'), sha(b'v5')):
            for where in ('public', 'bindings'):
                record = self.record()
                if where == 'public':
                    record['public']['declaration_sha256'] = bad
                else:
                    record['three_reader']['bindings']['declaration_sha256'] = bad
                with self.subTest(bad=bad, where=where):
                    self.refuses(record, mpv.DeclarationBindingRefused, 're-derived')

    def test_report_carries_null_for_no_blocks(self):
        record = self.record()
        record['three_reader']['report']['declaration_sha256'] = EMPTY_DECLARATION
        self.refuses(seal(record), mpv.DeclarationBindingRefused, 'reducer report')

    def test_nonempty_declaration(self):
        record = self.record()
        digest = mpv.declaration_sha256(V5_BASE, [BLOCK])
        record['declaration']['blocks'] = [copy.deepcopy(BLOCK)]
        record['public']['declaration_sha256'] = digest
        record['three_reader']['bindings']['declaration_sha256'] = digest
        record['three_reader']['report'].update(declaration_sha256=None, declared_blocks=['side_timers.v1'])
        for o in mpv.OBSERVERS:
            case_of(record, S_FIRST, o)['oracle_blocks'] = ['side_timers.v1']
        self.refuses(seal(record), mpv.DeclarationBindingRefused, 'reducer report')
        record['three_reader']['report']['declaration_sha256'] = digest
        self.assertEqual(self.check(record).family, 'D05')
        record['declaration']['blocks'][0]['extra'] = 1
        self.refuses(seal(record), mpv.DeclarationBindingRefused)


# ---- Ruling 13: the strict closure --------------------------------------------------------------------------------


class SourceClosureTests(_Tree):
    def test_closure_expansion(self):
        closure = mpv.source_closure(self.root)
        for rel in mpv.SOURCE_CLOSURE_FILES + ('gpu_engine/extra_engine_module.py', ADMISSION, PROBE,
                                               'src/pokezero/data/test_data.json'):
            self.assertIn(rel, closure)
        for rel in (mpv.FAMILY_TABLE_PATH, mpv.MANIFEST_REL_PATH, 'tests/not_in_closure.py',
                    'gpu_engine/other_manifest.json'):
            self.assertNotIn(rel, closure)

    def test_live_adapter_is_a_required_file(self):
        self.assertIn(mpv.LIVE_ADAPTER_PATH, mpv.SOURCE_CLOSURE_FILES)
        record = self.record()
        (self.root / mpv.LIVE_ADAPTER_PATH).unlink()
        with self.assertRaises(mpv.SourceClosureRefused):
            self.check(record, seal_it=False)
        with self.assertRaises(mpv.SourceClosureRefused):
            mpv.source_closure(self.root)

    def test_effect_probe_catalog_is_in_the_closure(self):
        self.assertIn('gpu_engine/effect_probes/*.json', mpv.SOURCE_CLOSURE_PATTERNS)
        record = self.record()
        write_file(self.root, PROBE, b'{"probe": "edited"}\n')
        self.refuses(record, mpv.SourceDigestMismatch)
        record = self.record()
        write_file(self.root, 'gpu_engine/effect_probes/p01_new.json', b'{}\n')
        self.refuses(record, mpv.SourceClosureRefused)

    def test_record_omits_or_adds_a_file(self):
        record = self.record()
        del record['sources']['gpu_engine/extra_engine_module.py']
        self.refuses(record, mpv.SourceClosureRefused)
        record = self.record()
        record['sources']['tests/not_in_closure.py'] = sha((self.root / 'tests/not_in_closure.py').read_bytes())
        self.refuses(record, mpv.SourceClosureRefused)

    def test_changed_file(self):
        record = self.record()
        write_file(self.root, 'gpu_engine/transition.py', b'# a later wire edit\n')
        self.refuses(record, mpv.SourceDigestMismatch)

    def test_named_file_missing(self):
        record = self.record()
        (self.root / 'gpu_engine/proof_oracle.py').unlink()
        self.refuses(record, mpv.SourceClosureRefused)

    def test_repinning_the_manifest_changes_no_record(self):
        record = self.record()
        path = self.root / mpv.VERIFIER_PATH
        data = path.read_bytes()
        line = f"MANIFEST_SHA256 = '{mpv.MANIFEST_SHA256}'".encode('ascii')
        self.assertEqual(data.count(line), 1)
        path.write_bytes(data.replace(line, f"MANIFEST_SHA256 = '{hx('a later manifest')}'".encode('ascii')))
        self.assertEqual(self.check(record).family, 'D05')

    def test_any_other_verifier_byte_stales_the_record(self):
        record = self.record()
        path = self.root / mpv.VERIFIER_PATH
        path.write_bytes(path.read_bytes() + b'\n# a logic change\n')
        self.refuses(record, mpv.SourceDigestMismatch)

    def test_verifier_needs_exactly_one_pin_line(self):
        data = Path(mpv.__file__).read_bytes()
        mpv.verifier_logic_sha256(data)
        with self.assertRaises(mpv.SourceDigestMismatch):
            mpv.verifier_logic_sha256(data + b"\nMANIFEST_SHA256 = '" + b'1' * 64 + b"'\n")
        with self.assertRaises(mpv.SourceDigestMismatch):
            mpv.verifier_logic_sha256(data.replace(b'MANIFEST_SHA256 = ', b'MANIFEST_SHA256  = ', 1))

    def test_committed_pin_line_is_the_manifest_pin(self):
        found = re.findall(rb"^MANIFEST_SHA256 = '([0-9a-f]{64})'$", Path(mpv.__file__).read_bytes(), re.M)
        self.assertEqual(found, [mpv.MANIFEST_SHA256.encode('ascii')])


# ---- The pinned, bound family specification -----------------------------------------------------------------------


class FamilySpecificationPinTests(_Tree):
    def test_literal_pin_governs_by_default(self):
        with self.assertRaises(mpv.FamilyTableNotPinned if mpv.FAMILY_TABLE_SHA256 is None
                               else mpv.FamilyTablePinMismatch):
            mpv.check_record(mpv.dump_record(self.record()), root=self.root)

    def test_unpinned_specification_refuses(self):
        with self.assertRaises(mpv.FamilyTableNotPinned):
            self.check(self.record(), pin=None)
        receipt, mpath, msha = self.stage(self.record())
        with self.assertRaises(mpv.FamilyTableNotPinned):
            self.verify('move', 'doubleedge', receipt, mpath, msha, pin=None)

    def test_pin_mismatch(self):
        with self.assertRaises(mpv.FamilyTablePinMismatch):
            self.check(self.record(), pin=hx('another table'))
        record = self.record()
        record['family_table_sha256'] = hx('another table')
        self.refuses(record, mpv.FamilyTablePinMismatch)

    def test_table_changed_after_the_record(self):
        record = self.record()
        write_file(self.root, mpv.FAMILY_TABLE_PATH, table_bytes(changed(TABLE, lambda d: d.update(note='edited'))))
        self.refuses(record, mpv.FamilyTablePinMismatch)

    def test_committed_pins_stay_none(self):
        self.assertIsNone(mpv.FAMILY_TABLE_SHA256, 'the lead sets the pin after review; until then it stays None')
        self.assertIsNone(mpv.V5_BASE_CONTRACT_DESCRIPTOR_SHA256)


# ---- Expected coverage comes from the specification ---------------------------------------------------------------


class CoverageFromSpecificationTests(_Tree):
    def test_member_sets(self):
        for edit, error in ((lambda r: r.update(keys=[k for k in r['keys'] if k['key'] != 'takedown']),
                             mpv.FamilyMismatch),
                            (lambda r: r['keys'].append(copy.deepcopy(r['keys'][0])), mpv.MalformedRecord),
                            (lambda r: r.update(representatives=[{'kind': 'move', 'key': 'takedown'}]),
                             mpv.FamilyMismatch)):
            record = self.record()
            edit(record)
            with self.subTest(error.__name__):
                self.refuses(record, error)

    def test_lane_declarations_outside_the_family(self):
        for field, value in (('mechanic', {'kind': 'move', 'key': 'tackle'}), ('branch', 'F'), ('branch', 'R'),
                             ('subject', {'kind': 'ability', 'key': 'rockhead', 'role': 'holder'})):
            record = self.record()
            record['scenarios'][0]['lanes'][TAKEDOWN][field] = value
            with self.subTest(field=field, value=value):
                self.refuses(seal(record), mpv.MalformedRecord)

    def test_waiting_and_exception_families_cannot_be_proven(self):
        for family in ('SG-reflect', 'SG-psywave', 'X-doubles-only'):
            record = self.record()
            record['family'] = family
            with self.subTest(family=family):
                self.refuses(record, mpv.FamilyNotProvable)

    def test_missing_ordered_cell(self):
        record = self.record()
        record['scenarios'][0]['lanes'][S_SECOND]['user_order'] = 'first'
        self.assertNotProven(record, 'public', 'doubleedge/S/second')

    def test_missing_extension_cell(self):
        record = self.record()
        record['scenarios'][0]['lanes'][X_SECOND]['user_order'] = 'first'
        self.assertNotProven(record, 'state', 'doubleedge/X/second', 'THIN')

    def test_derived_requirements(self):
        record = self.record()
        name = 'cross_family:A-rockhead:recoil blocked'
        record['numerical']['requirements'] = [r for r in record['numerical']['requirements'] if r['name'] != name]
        self.assertNotProven(record, 'state', 'is not recorded', 'THIN')
        record = self.record()
        next(r for r in record['numerical']['requirements'] if r['name'] == name)['kind'] = 'coverage'
        self.assertNotProven(record, 'state', 'recorded as coverage', 'THIN')
        record = self.record()
        record['numerical']['requirements'] = [r for r in record['numerical']['requirements']
                                               if not r['name'].startswith('boundary:')]
        self.assertNotProven(record, 'state', 'boundary:doubleedge:0', 'THIN')

    def test_requirement_witness_is_bound_to_a_lane_and_step(self):
        record = self.record()
        record['numerical']['requirements'][0]['witnesses'] = []
        self.assertNotProven(record, 'state', 'no witness bound', 'THIN')
        record = self.record()
        record['numerical']['requirements'][0]['witnesses'] = [{'scenario': 'core', 'lane': 0, 'step': 9}]
        self.assertNotProven(record, 'state', 'not a compared step of a good numerical lane', 'THIN')

    def test_empty_evidence(self):
        edits = {
            'scenarios': lambda r: r.update(scenarios=[]),
            'numerical lanes': lambda r: r['numerical'].update(lanes=[]),
            'public lanes': lambda r: r['public'].update(lanes=[]),
            'three-reader cases': lambda r: r['three_reader'].update(cases=[]),
            'executed': lambda r: r['numerical']['lanes'][0].update(executed=[]),
            'views': lambda r: r['public']['lanes'][0]['observers'].update(p1=[]),
        }
        for name, edit in edits.items():
            record = self.record()
            edit(record)
            with self.subTest(name):
                self.refuses(record, mpv.MalformedRecord)


# ---- Numerical evidence: per lane, not counts ---------------------------------------------------------------------


class NumericalEvidenceTests(_Tree):
    def lane(self, record, index=S_FIRST):
        return record['numerical']['lanes'][index]

    def test_counts_alone_are_malformed(self):
        record = self.record()
        record['numerical'] = {'status_counts': {'EXACT': 8}, 'requests_compared': 16, 'uses': 8}
        self.refuses(record, mpv.MalformedRecord)

    def test_terminals_flags_and_comparisons(self):
        cases = (('DEFERRED', 'terminal', 'HARNESS_GAP'), ('MISMATCH', 'terminal', 'FAILED'))
        for value, field, verdict in cases:
            record = self.record()
            self.lane(record)[field] = value
            with self.subTest(value):
                self.assertNotProven(record, 'state', value, verdict)
        for flag in mpv.NUMERICAL_FLAGS:
            record = self.record()
            self.lane(record)['flags'][flag] = True
            with self.subTest(flag=flag):
                self.assertNotProven(record, 'state', flag, 'HARNESS_GAP')
        record = self.record()
        self.lane(record)['requests'] = STEPS + 1
        self.assertNotProven(record, 'state', 'state comparisons', 'HARNESS_GAP')
        record = self.record()
        self.lane(record)['comparisons'][1]['equal'] = False
        self.assertNotProven(record, 'state', 'not equal', 'FAILED')

    def test_branch_and_mechanic(self):
        record = self.record()
        self.lane(record, M_FIRST)['branch_witnesses'] = ['S']
        self.assertNotProven(record, 'state', 'branch M was not witnessed', 'THIN')
        record = self.record()
        self.lane(record, TAKEDOWN)['executed'] = [{'kind': 'move', 'key': 'doubleedge'}]
        self.assertNotProven(record, 'state', 'was not executed', 'THIN')

    def test_mutations(self):
        record = self.record('D06')
        record['numerical']['mutations'] = [m for m in record['numerical']['mutations'] if m['key']['key'] != 'absorb']
        self.assertNotProven(record, 'state', "attributed to ('move', 'absorb')", 'THIN')
        record = self.record()
        record['numerical']['mutations'][0]['errored'] = True
        self.assertNotProven(record, 'state', 'errored', 'HARNESS_GAP')


# ---- Public evidence ----------------------------------------------------------------------------------------------


class PublicEvidenceTests(_Tree):
    def test_unproven_and_failed_statuses(self):
        for status, verdict in (('B2_LIMIT', 'THIN'), ('NOT_COMPARED', 'THIN'), ('MISMATCH', 'FAILED')):
            record = self.record()
            view(record, S_FIRST, 'p1', 1)['status'] = status
            with self.subTest(status):
                self.assertNotProven(record, 'public', status, verdict)

    def test_refused_and_uncompared_views(self):
        record = self.record()
        view(record, M_SECOND, 'p2', 2)['refusal'] = {'kind': 'LANE_CLOSED:MISMATCH', 'error': 7}
        self.assertNotProven(record, 'public', 'required view refused (LANE_CLOSED:MISMATCH)', 'THIN')
        record = self.record()
        view(record, M_SECOND, 'p2', 2)['refusal'] = {'kind': 'b2', 'error': 7}
        self.refuses(record, mpv.MalformedRecord)
        record = self.record()
        view(record, M_SECOND, 'p1', 2)['compared'] = False
        self.assertNotProven(record, 'public', 'view not compared', 'THIN')

    def test_missing_views_and_requests(self):
        record = self.record()
        record['public']['lanes'][M_SECOND]['observers']['p2'].pop()
        self.assertNotProven(record, 'public', 'without a terminal view', 'THIN')
        record = self.record()
        view(record, M_SECOND, 'p1', 2)['request_sha256'] = None
        self.assertNotProven(record, 'public', 'no owning request', 'THIN')

    def test_branch_not_observed(self):
        record = self.record()
        view(record, M_FIRST, 'p2', 1)['observed_branch'] = 'S'
        self.assertNotProven(record, 'public', 'branch M not observed', 'THIN')


# ---- Three-reader evidence ----------------------------------------------------------------------------------------


class ThreeReaderEvidenceTests(_Tree):
    def test_oracle_refusal_and_shape(self):
        record = self.record()
        case_of(record, S_FIRST, 'p2').update(oracle_sha256=None,
                                              oracle_refusal='ORACLE_WHOLE_VIEW_NOT_COVERED: categorical uncovered')
        self.assertNotProven(record, 'three_reader', 'oracle refused (ORACLE_WHOLE_VIEW_NOT_COVERED', 'FAIL')
        edits = {'both null': lambda c: c.update(oracle_sha256=None),
                 'both set': lambda c: c.update(oracle_refusal='ORACLE_PLAN'),
                 'unnamed refusal': lambda c: c.update(oracle_sha256=None, oracle_refusal='it failed'),
                 'answer without its plan': lambda c: c.update(oracle_plan_sha256=None)}
        for name, edit in edits.items():
            record = self.record()
            edit(case_of(record, M_FIRST, 'p1'))
            with self.subTest(name):
                self.refuses(record, mpv.MalformedRecord)

    def test_reader_views(self):
        for field in ('inputs', 'full', 'masked'):
            record = self.record()
            case_of(record, S_FIRST, 'p1')[field]['live_python'] = None
            with self.subTest(field):
                self.assertNotProven(record, 'three_reader', 'view refused', 'FAIL')
        record = self.record()
        for reader in mpv.READERS:
            case_of(record, S_FIRST, 'p1')['masked'][reader] = hx('the same wrong value')
        self.assertNotProven(record, 'three_reader', 'differs from the oracle', 'FAIL')
        record = self.record()
        case_of(record, S_FIRST, 'p1')['full']['wire_fold'] = hx('different full view')
        self.assertNotProven(record, 'three_reader', 'full views differ', 'FAIL')

    def test_every_key_needs_a_case(self):
        record = self.record()
        drop_cases(record, lanes=(TAKEDOWN,))
        self.assertNotProven(record, 'three_reader', "key ('move', 'takedown') is in no passing case", 'FAIL')

    def test_oracle_group_names_match_the_oracle(self):
        path = mpv.REPO_ROOT / 'gpu_engine' / 'proof_oracle.py'
        if not path.exists():
            self.skipTest('gpu_engine/proof_oracle.py is not in this tree')
        names = tuple(node.args[0].value for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'CellGroup'
                      and node.args and isinstance(node.args[0], ast.Constant))
        self.assertEqual(names, mpv.ORACLE_GROUPS)

    def test_reader_names_match_the_capture(self):
        path = mpv.REPO_ROOT / 'gpu_engine' / 'proof_capture.py'
        if not path.exists():
            self.skipTest('gpu_engine/proof_capture.py is not in this tree')
        source = path.read_text(encoding='utf-8')
        found = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('READERS', 'LANE_KINDS', 'COMPARISON_KEY_FIELDS'):
                    found[node.targets[0].id] = ast.literal_eval(node.value)
        self.assertEqual(found.get('READERS'), mpv.READERS)
        self.assertEqual(found.get('LANE_KINDS'), mpv.LANE_KINDS)
        self.assertEqual(found.get('COMPARISON_KEY_FIELDS'), mpv.COMPARISON_KEY_FIELDS)
        self.assertIn(repr(mpv.RANDOM_ORDER_NO_MOVER), source)


# ---- Holder obligations and integration lanes ---------------------------------------------------------------------


class ObligationEvidenceTests(_Tree):
    def test_holder_member_shapes(self):
        edits = {
            'no obligations': lambda e: e.update(obligations=None),
            'a table comparison': lambda e: e.update(table_comparison=make_row(('move', 'tackle'))),
            'an obligation missing': lambda e: e['obligations'].pop('reveal'),
            'control lanes swapped': lambda e: e['obligations'].update(
                control={'holder': ['core', LO_CONTROL], 'control': ['core', LO_HOLDER]}),
            'numerical names both': lambda e: e['obligations']['numerical'].update(witness='heal line'),
            'numerical on the control lane': lambda e: e['obligations']['numerical'].update(
                lane=['core', LO_CONTROL]),
            'downstream at the initial step': lambda e: e['obligations']['downstream'].update(step=0),
        }
        for name, edit in edits.items():
            record = self.record('I-leftovers')
            edit(key_entry(record, 'leftovers'))
            with self.subTest(name):
                self.refuses(seal(record), mpv.ObligationEvidenceRefused)

    def test_control_lane_executing_the_holder(self):
        record = self.record('I-leftovers')
        record['numerical']['lanes'][LO_CONTROL]['executed'].append({'kind': 'item', 'key': 'leftovers'})
        self.assertNotProven(record, 'state', 'control obligation control lane', 'THIN')

    def test_integration_lane(self):
        record = self.record()
        key_entry(record, 'takedown')['integration_lane'] = ['core', S_FIRST]
        self.refuses(seal(record), mpv.ObligationEvidenceRefused)
        record = self.record()
        drop_cases(record, lanes=(TAKEDOWN,), observers=('p2',))
        self.assertNotProven(record, 'three_reader', 'no passing p2 case on its NUM+P1+P2 integration lane', 'FAIL')


# ---- Forged verdicts, diagnostics, record bytes, simulator pin, receipts ------------------------------------------


class ForgedVerdictAndBytesTests(_Tree):
    def test_stored_verdict(self):
        record = self.record()
        record['verdict']['public'] = 'THIN'
        self.refuses(record, mpv.VerdictMismatch)
        record = self.record()
        record['public']['mixed_order'] = []
        self.assertNotProven(record, 'public', 'mixed-order')

    def test_diagnostics_and_schemas(self):
        for flag in ('diagnostic', 'promotable', 'registry_eligible'):
            record = self.record()
            record[flag] = True
            with self.subTest(flag):
                self.refuses(record, mpv.DiagnosticRecordRefused)
        for schema, error in ((mpv.DIAGNOSTIC_RECORD_SCHEMAS[0], mpv.DiagnosticRecordRefused),
                              (mpv.HISTORICAL_RECORD_SCHEMA, mpv.HistoricalRecordRefused),
                              ('pokezero.mechanic_proof.record.v0', mpv.MalformedRecord)):
            record = self.record()
            record['schema'] = schema
            with self.subTest(schema):
                self.refuses(record, error)

    def test_bytes(self):
        raw = mpv.dump_record(self.record()) + b' '
        with self.assertRaises(mpv.MalformedRecord):
            mpv.check_record(raw, root=self.root, family_table_pin=self.table_sha, v5_base_pin=V5_PIN)
        record = self.record()
        record['public']['execution']['device_kind'] = '/an/absolute/path'
        self.refuses(record, mpv.MalformedRecord)
        record = self.record()
        record['engine']['source_clean'] = False
        self.refuses(record, mpv.DirtyTreeRefused)

    def test_simulator_pin(self):
        record = self.record()
        record['simulator']['showdown_commit'] = 'b' * 40
        self.refuses(record, mpv.SimulatorPinMismatch)
        receipt, mpath, msha = self.stage(self.record())
        with self.assertRaises(mpv.SimulatorPinMismatch):
            self.verify('move', 'doubleedge', receipt._replace(showdown_commit='b' * 40), mpath, msha)

    def test_manifest_and_receipts(self):
        self.assertEqual(dict(mpv.load_manifest()), {})
        self.assertEqual(sha(b'{}'), mpv.MANIFEST_SHA256)
        receipt, mpath, msha = self.stage(self.record())
        with self.assertRaises(mpv.ManifestDigestMismatch):
            self.verify('move', 'doubleedge', receipt, mpath, hx('not the manifest'))
        for bad in (receipt._replace(harness='move_proof.v2'), receipt._replace(verdict='THIN'),
                    receipt._replace(record='gpu_engine/move_proofs/D05.json')):
            with self.subTest(receipt=bad), self.assertRaises(mpv.ReceiptRefused):
                self.verify('move', 'doubleedge', bad, mpath, msha)
        receipt, mpath, msha = self.stage(self.record(), manifest_entries={'D05': hx('another record')})
        with self.assertRaises(mpv.RecordHashMismatch):
            self.verify('move', 'doubleedge', receipt, mpath, msha)


# ---- Key bridges --------------------------------------------------------------------------------------------------


class BridgeTests(_Tree):
    def test_hidden_power(self):
        self.assertEqual(mpv.bridge_key('move', 'hiddenpowerfire'), mpv.Bridge(('hiddenpower',), 'Fire'))
        with self.assertRaises(mpv.BridgeRefused):
            mpv.bridge_key('move', 'hiddenpowernormal')
        for hp_type in mpv.HIDDEN_POWER_TYPES:
            self.assertEqual(mpv.key_of_simulator('move', 'hiddenpower', hp_type), 'hiddenpower' + hp_type.lower())
        self.assertEqual(mpv.hidden_power_type_of_ivs(HP_IVS['hiddenpowerfire'][1]), 'Fire')
        receipt, mpath, msha = self.stage(self.record('S14'))
        self.assertIs(self.verify('move', 'hiddenpowerfire', receipt, mpath, msha), True)
        record = self.record('S14')
        key_entry(record, 'hiddenpowerfire')['bridge'] = {'simulator_ids': ['hiddenpowerfire'],
                                                          'hidden_power_type': None}
        self.refuses(record, mpv.BridgeRefused)

    def test_noeffect(self):
        self.assertEqual(mpv.NOEFFECT_NAMES, ported.GEN3_NOEFFECT_ITEMS)
        self.assertEqual(mpv.BATTLE_ITEMS, ported.GEN3_EFFECT_ITEMS | {ported.MAIL})
        receipt, mpath, msha = self.stage(self.record('I-noeffect'))
        self.assertIs(self.verify('item', '#noeffect', receipt, mpath, msha), True)
        record = self.record('I-noeffect')
        with mock.patch.object(ported, 'GEN3_NOEFFECT_ITEMS', frozenset(sorted(mpv.NOEFFECT_NAMES)[1:])):
            with self.assertRaises(mpv.BridgeRefused):
                self.check(record)


# ---- The family specification loader ------------------------------------------------------------------------------


def changed(document: dict, edit) -> dict:
    document = copy.deepcopy(document)
    edit(document)
    return document


def family_of(document: dict, fid: str) -> dict:
    return document['families'][fid]


class FamilyTableTests(unittest.TestCase):
    def test_parse_and_lookups(self):
        table = mpv.parse_family_table_bytes(table_bytes())
        self.assertEqual(table.digest, sha(table_bytes()))
        self.assertEqual(table.family_of('ability', 'rockhead'), 'A-rockhead')
        self.assertEqual(table.family_of('move', 'helpinghand'), 'X-doubles-only')
        self.assertEqual(table.order_models['A-drizzle'],
                         mpv.OrderModel('entry_handler', 'entry_lines', {('S', 'second'): 'entry_first'}, {}, {}))
        self.assertEqual(table.order_models['D05'].branches, {'X': ('action', 'action_lines')})
        self.assertEqual(table.member_checks['D05'][('move', 'doubleedge')],
                         mpv.MemberCheck(('move_row', None), (('recoil floors at 1 HP', 'data/moves.ts:30-31'),)))
        self.assertEqual(table.member_checks['I-leftovers'][('item', 'leftovers')].numerical,
                         ('table', ('.items.leftovers',)))
        self.assertEqual(table.families['D05'].conditional_reproofs, (('W15', 'recoil after the W15 stream'),))
        self.assertIsNone(mpv.parse_family_table(copy.deepcopy(TABLE)).digest)

    def test_optional_sections_are_optional(self):
        def strip(d):
            for k in mpv._TOP_SPEC_OPTIONAL:
                d['spec'].pop(k)
        table = mpv.parse_family_table(changed(TABLE, strip))
        self.assertEqual((dict(table.order_models), dict(table.member_checks)), ({}, {}))
        self.assertEqual(dict(mpv.expected_coverage(table, 'I-leftovers').numerical_class),
                         {('item', 'leftovers'): None})

    def test_optional_format_fields_are_strict(self):
        def spec(edit):
            return changed(TABLE, lambda d: edit(d['spec']))

        def check(fid, key):
            return lambda s: s['member_checks'][fid][key]

        cases = {
            'unknown top-level spec key': spec(lambda s: s.update(order_model={})),
            'order subjects not the four': spec(lambda s: s['order_subjects'].pop('holder')),
            'order witness id': spec(lambda s: s['order_witnesses'].update({'Action Lines': 'x'})),
            'rule without a citation': spec(lambda s: s['order_infeasibility_rules']['entry_first'].update(sim='x')),
            'rule extra key': spec(lambda s: s['order_infeasibility_rules']['entry_first'].update(note='x')),
            'numerical classes not the four': spec(lambda s: s['numerical_classes'].update(witness='x')),
            'boundary rule not a str': spec(lambda s: s.update(boundary_rule=1)),
            'order models without rules': spec(lambda s: s.pop('order_infeasibility_rules')),
            'order model of an unknown family': spec(lambda s: s['order_models'].update(
                {'D99': {'subject': 'action', 'witness': 'action_lines'}})),
            'order model subject': spec(lambda s: s['order_models']['D05'].update(subject='turn')),
            'order model witness': spec(lambda s: s['order_models']['D05'].update(witness='entry')),
            'order model extra key': spec(lambda s: s['order_models']['D05'].update(cells=[])),
            'infeasible cell not mirrored': spec(lambda s: s['order_models']['A-drizzle'].update(infeasible=[])),
            'infeasible cell not unreachable': spec(lambda s: s['order_models']['D05'].update(
                infeasible=[{'branch': 'M', 'order': 'first', 'rule': 'entry_first'}])),
            'infeasible rule unknown': spec(lambda s: s['order_models']['A-drizzle']['infeasible'][0].update(
                rule='speed')),
            'unreachable reason not the rule\'s': changed(TABLE, lambda d: family_of(d, 'A-drizzle')['spec'][
                'order_unreachable'][0].update(reason='another reason')),
            'dropped branch still listed': spec(lambda s: s['order_models']['D05'].update(
                dropped=[{'branch': 'M', 'rule': 'entry_first'}])),
            'branch override not a lane branch': spec(lambda s: s['order_models']['D05']['branches'].update(
                {'P': {'subject': 'action', 'witness': 'action_lines'}})),
            'member checks without classes': spec(lambda s: s.pop('numerical_classes')),
            'member check of an unknown family': spec(lambda s: s['member_checks'].update(
                {'D99': {'x': {'numerical': {'class': 'move_row'}}}})),
            'member check of a non-member': spec(lambda s: s['member_checks']['D05'].update(
                {'tackle': {'numerical': {'class': 'move_row'}}})),
            'move member classified table': spec(lambda s: check('D05', 'takedown')(s).update(
                numerical={'class': 'table', 'leaves': ['.x']})),
            'holder member classified move_row': spec(lambda s: check('I-leftovers', 'leftovers')(s).update(
                numerical={'class': 'move_row'})),
            'unknown class': spec(lambda s: check('I-leftovers', 'leftovers')(s).update(
                numerical={'class': 'mutation', 'leaf': 'x'})),
            'table without leaves': spec(lambda s: check('I-leftovers', 'leftovers')(s).update(
                numerical={'class': 'table', 'leaves': []})),
            'table leaf with an index': spec(lambda s: check('I-leftovers', 'leftovers')(s).update(
                numerical={'class': 'table', 'leaves': ['.items.leftovers[3]']})),
            'table with a witness': spec(lambda s: check('I-leftovers', 'leftovers')(s).update(
                numerical={'class': 'table', 'leaves': ['.x'], 'witness': 'y'})),
            'non_table without a witness': spec(lambda s: check('A-rockhead', 'rockhead')(s).update(
                numerical={'class': 'non_table', 'leaves': ['.x']})),
            'await_wire at an unknown batch': spec(lambda s: check('A-rockhead', 'rockhead')(s).update(
                numerical={'class': 'await_wire', 'wire_batch': 'W03'})),
            'move_row with a leaf': spec(lambda s: check('D05', 'takedown')(s).update(
                numerical={'class': 'move_row', 'leaves': ['.x']})),
            'boundary without a citation': spec(lambda s: check('D05', 'doubleedge')(s).update(
                boundaries=[{'case': 'x', 'sim': 'no citation'}])),
            'boundary repeated': spec(lambda s: check('D05', 'doubleedge')(s).update(
                boundaries=[{'case': 'x', 'sim': 'a.ts:1'}, {'case': 'x', 'sim': 'a.ts:2'}])),
            'boundaries empty': spec(lambda s: check('D05', 'doubleedge')(s).update(boundaries=[])),
            'member check extra key': spec(lambda s: check('D05', 'doubleedge')(s).update(note='x')),
            'reproof extra key': changed(TABLE, lambda d: family_of(d, 'D05')['spec']['conditional_reproofs'][0].update(
                admission_fragment='gpu_engine/ported/b00_test.json')),
        }
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises(mpv.FamilyTableRefused):
                mpv.parse_family_table(document)

    def test_refusals(self):
        cases = {
            'unknown top-level key': changed(TABLE, lambda d: d.update(extra=1)),
            'wrong schema': changed(TABLE, lambda d: d.update(schema='pokezero.proof_families.v1')),
            'simulator commit not the pin': changed(TABLE, lambda d: d['spec'].update(simulator_commit='deadbeef')),
            'unknown family spec key': changed(TABLE, lambda d: family_of(d, 'D05')['spec'].update(riding={})),
            'key assigned twice': changed(TABLE, lambda d: family_of(d, 'SG-haze')['members'].append(
                mref('move', 'takedown'))),
            'no O': changed(TABLE, lambda d: family_of(d, 'SG-haze').update(branches=['S', 'H'])),
            'exception proven': changed(TABLE, lambda d: d['spec']['exceptions'][0].update(proven=True)),
            'reproof at an unknown batch': changed(TABLE, lambda d: family_of(d, 'D06')['spec'].update(
                conditional_reproofs=[{'wire_batch': 'W03', 'obligation': 'x'}])),
            'Hidden Power IVs of another type': changed(TABLE, lambda d: family_of(d, 'S14')['spec']['members'][
                'hiddenpowerfire']['iv'].update(spd=30)),
        }
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises(mpv.FamilyTableRefused):
                mpv.parse_family_table(document)

    def test_lettered_wire_batch_ids(self):
        """A wire batch id is W + two digits with at most one lowercase letter suffix (W03b, W04b)."""
        def with_batches(extra, wait=None):
            def edit(d):
                d['spec']['wire_batches'].update(extra)
                if wait is not None:
                    family_of(d, 'SG-reflect')['wire_batch'] = wait
                    d['spec']['wire_batches'][wait] = d['spec']['wire_batches'].get(wait, f'{wait}-wire')
            return changed(TABLE, edit)
        for short in ('W03b', 'W04b'):
            with self.subTest(short):
                table = mpv.parse_family_table(with_batches({short: f'{short}-M02-wire'}, wait=short))
                self.assertEqual(table.families['SG-reflect'].wire_batch, short)
                self.assertIn(short, mpv.pending_wire_batches(table))
        mpv.parse_family_table(with_batches({'W03b': 'W03b'}))     # the full name may be the id itself
        refused = {'W3': 'W3-wire', 'W003': 'W003-wire', 'W03B': 'W03B-wire', 'W03bb': 'W03bb-wire',
                   'W03-': 'W03--wire', 'w03b': 'w03b-wire'}
        for short, full in refused.items():
            with self.subTest(short), self.assertRaises(mpv.FamilyTableRefused):
                mpv.parse_family_table(with_batches({short: full}))
        # A full name must be the id or the id + '-': a two-digit id may not take a lettered sub-batch's name.
        for short, full in (('W05', 'W05b-M01-wire'), ('W03b', 'W03bb-wire'), ('W03b', 'W03B-wire')):
            with self.subTest(f'{short} -> {full}'), self.assertRaises(mpv.FamilyTableRefused):
                mpv.parse_family_table(with_batches({short: full}))
        # A WAIT family may not name a lettered id that spec.wire_batches does not list.
        with self.assertRaises(mpv.FamilyTableRefused):
            mpv.parse_family_table(changed(TABLE, lambda d: family_of(d, 'SG-reflect').update(wire_batch='W04b')))

    def test_expected_coverage(self):
        table = mpv.parse_family_table_bytes(table_bytes())
        d05 = mpv.expected_coverage(table, 'D05')
        de = ('move', 'doubleedge')
        self.assertEqual(d05.lane_branches, ('S', 'M', 'X'))
        self.assertEqual(d05.ordered_cells, tuple((de, b, o) for b in 'SMX' for o in mpv.USER_ORDERS))
        self.assertEqual(dict(d05.requirements), {'witness:recoil is one third of the damage': 'coverage',
                                                  'cross_family:A-rockhead:recoil blocked': 'interaction',
                                                  'reproof:W15:recoil after the W15 stream': 'interaction',
                                                  'boundary:doubleedge:0': 'boundary'})
        self.assertEqual(dict(d05.numerical_class), {de: ('move_row', None), ('move', 'takedown'): ('move_row', None)})
        rockhead = mpv.expected_coverage(table, 'A-rockhead')
        self.assertEqual(dict(rockhead.numerical_class), {('ability', 'rockhead'): ('non_table', ROCKHEAD_WITNESS)})
        for fid in ('SG-reflect', 'SG-psywave', 'X-doubles-only'):
            with self.subTest(fid), self.assertRaises(mpv.FamilyNotProvable):
                mpv.expected_coverage(table, fid)


# ---- The REAL committed family table ------------------------------------------------------------------------------


class RealFamilyTableTests(unittest.TestCase):
    def setUp(self):
        self.raw = real_table_bytes()
        self.doc = json.loads(self.raw.decode('ascii'))
        self.table = mpv.parse_family_table_bytes(self.raw)

    def test_committed_table_loads(self):
        table = mpv.load_family_table()
        self.assertEqual(table.digest, sha(self.raw))
        self.assertEqual(set(table.families), set(self.doc['families']))

    def test_every_today_family_yields_expected_coverage(self):
        for fid, entry in self.table.families.items():
            checks = self.table.member_checks.get(fid, {})
            waiting = any(c.numerical[0] == mpv.AWAIT_WIRE_CLASS for c in checks.values())
            with self.subTest(fid):
                if entry.status == mpv.TODAY and not waiting:
                    exp = mpv.expected_coverage(self.table, fid)
                    self.assertTrue(exp.ordered_cells)
                    self.assertEqual(set(exp.full_set) | set(exp.cited), set(exp.members))
                    pending = mpv.pending_wire_batches(self.table)
                    for wire, obligation in entry.conditional_reproofs:
                        name = (f'conditional_reproof:{wire}:{obligation}' if wire in pending
                                else f'reproof:{wire}:{obligation}')
                        self.assertTrue(name in exp.deferred or name in dict(exp.requirements), name)
                    boundaries = sum(len(c.boundaries) for c in checks.values())
                    self.assertEqual(sum(kind == 'boundary' for _, kind in exp.requirements), boundaries)
                else:
                    with self.assertRaises(mpv.FamilyNotProvable):
                        mpv.expected_coverage(self.table, fid)

    def test_optional_sections_parse_in_the_committed_table(self):
        if 'member_checks' not in self.doc['spec']:
            self.skipTest('this table carries no member_checks')
        for fid, members in self.doc['spec']['member_checks'].items():
            kind = self.table.families[fid].kind
            for key, check in members.items():
                parsed = self.table.member_checks[fid][(kind, key)]
                self.assertEqual(parsed.numerical[0], check['numerical']['class'])
                self.assertEqual(len(parsed.boundaries), len(check.get('boundaries', [])))
        for fid in self.doc['spec'].get('order_models', {}):
            self.assertEqual(set(self.table.order_models[fid].infeasible),
                             set(self.table.families[fid].order_unreachable))


class RealFamilyRecordTests(_RealTree):
    def test_real_move_record_passes(self):
        self.assertEqual(self.check(self.record('D05')).family, 'D05')

    def test_real_holder_records(self):
        table = mpv.parse_family_table_bytes(self.raw)
        for family in ('I-leftovers', 'A-atkdouble'):
            with self.subTest(family):
                exp = mpv.expected_coverage(table, family)
                if exp.deferred:
                    self.skipTest(f'{family} has deferred obligations in this table')
                if any(c is None for c in exp.numerical_class.values()):
                    self.assertNotProven(self.record(family), 'state', 'does not classify', 'THIN')
                else:
                    self.assertEqual(self.check(self.record(family)).family, family)

    def test_real_extension_cell(self):
        # The verifier plans lanes for the full set only (representatives and UNRESOLVED members,
        # mechanic_proof_verify.expected_coverage). Since the EQ merge D05 submission is REVIEWED_EQUIVALENCE, a cited
        # member with no lane of its own, so the extension cell is taken on the representative doubleedge.
        exp = mpv.expected_coverage(mpv.parse_family_table_bytes(self.raw), 'D05')
        self.assertIn(('move', 'doubleedge'), exp.full_set)
        self.assertNotIn(('move', 'submission'), exp.full_set)
        record = self.record('D05')
        lane = lane_index(record, 'doubleedge', 'X', 'second')
        record['scenarios'][0]['lanes'][lane]['user_order'] = 'first'
        self.assertNotProven(record, 'state', 'doubleedge/X/second', 'THIN')

    def test_real_cited_member_has_no_lane(self):
        # Negative control for the fix above: a cited (non-full-set) member gets no planned lane.
        record = self.record('D05')
        with self.assertRaises(AssertionError):
            lane_index(record, 'submission', 'X', 'second')


class ImportRuleTests(unittest.TestCase):
    def test_module_imports_stdlib_and_mechanics_pin_only(self):
        source = Path(mpv.__file__).read_text(encoding='utf-8')
        allowed = {'__future__', 'hashlib', 'importlib', 'json', 'pathlib', 're', 'types', 'typing'}
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split('.')[0], allowed)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    self.assertEqual((node.level, node.module), (1, 'mechanics_pin'))
                else:
                    self.assertIn(node.module.split('.')[0], allowed)


_FLIP_HEX = str.maketrans('0123456789abcdef', '123456789abcdef0')


class SimulatorCommitPinRefusalTests(unittest.TestCase):
    """The family table's ``spec.simulator_commit`` must be a hex prefix of ENGINE_MECHANICS_REVISION. The branch now
    raises FamilyTableRefused directly instead of calling ``_fail`` (ruling: a bare raise, so the replay structural
    guard counts the revision branch as a refusal). The refusal itself is unchanged: same exception type, same
    message ``_fail`` built, ``f'{where}: {message}'`` with where ``'family table.spec.simulator_commit'``."""

    WHERE = 'family table.spec.simulator_commit'

    def refusal(self, commit):
        document = changed(TABLE, lambda d: d['spec'].update(simulator_commit=commit))
        with self.assertRaises(mpv.FamilyTableRefused) as caught:
            mpv.parse_family_table(document)
        return caught.exception

    def test_wrong_pin_refusal_type_and_message_are_unchanged(self):
        # A well-formed hex prefix that is not a prefix of the pin: the first character flipped.
        wrong = ENGINE_MECHANICS_REVISION[0].translate(_FLIP_HEX) + ENGINE_MECHANICS_REVISION[1:8]
        self.assertFalse(ENGINE_MECHANICS_REVISION.startswith(wrong))
        cases = {
            'wrong prefix': (wrong, f"'{wrong}'"),
            'not hex': ('not-a-commit', "'not-a-commit'"),
            'too short': (ENGINE_MECHANICS_REVISION[:6], f"'{ENGINE_MECHANICS_REVISION[:6]}'"),
            'not a str': (1234567, '1234567'),
        }
        for name, (commit, shown) in cases.items():
            with self.subTest(name):
                exc = self.refusal(commit)
                # Exactly the base class, as _fail(FamilyTableRefused, ...) raised it; not a subclass.
                self.assertIs(type(exc), mpv.FamilyTableRefused)
                self.assertEqual(str(exc), f'{self.WHERE}: {shown} is not a prefix of the engine pin '
                                           f'{ENGINE_MECHANICS_REVISION}')

    def test_message_matches_what_fail_builds(self):
        wrong = ENGINE_MECHANICS_REVISION[0].translate(_FLIP_HEX) + ENGINE_MECHANICS_REVISION[1:8]
        with self.assertRaises(mpv.FamilyTableRefused) as via_fail:
            mpv._fail(mpv.FamilyTableRefused, self.WHERE,
                      f'{wrong!r} is not a prefix of the engine pin {ENGINE_MECHANICS_REVISION}')
        exc = self.refusal(wrong)
        self.assertEqual((type(exc), exc.args), (type(via_fail.exception), via_fail.exception.args))

    def test_positive_control_prefixes_of_the_pin_parse(self):
        for n in sorted({7, 8, 12, len(ENGINE_MECHANICS_REVISION)} & set(range(min(40, len(ENGINE_MECHANICS_REVISION)) + 1))):
            with self.subTest(n):
                document = changed(TABLE, lambda d: d['spec'].update(simulator_commit=ENGINE_MECHANICS_REVISION[:n]))
                table = mpv.parse_family_table(document)
                self.assertIsNone(table.digest)
                self.assertIn('D05', table.families)

    def test_revision_branch_is_a_bare_raise(self):
        """Structural: in _parse_top_spec the one If whose test names ENGINE_MECHANICS_REVISION has a body of exactly
        one ``raise FamilyTableRefused(...)`` and no else (the shape the structural guard counts as a refusal)."""
        tree = ast.parse(Path(mpv.__file__).read_text(encoding='utf-8'))
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_parse_top_spec')
        branches = [n for n in ast.walk(func) if isinstance(n, ast.If)
                    and any(isinstance(s, ast.Name) and s.id == 'ENGINE_MECHANICS_REVISION' for s in ast.walk(n.test))]
        self.assertEqual(len(branches), 1)
        branch = branches[0]
        self.assertEqual(branch.orelse, [])
        self.assertEqual(len(branch.body), 1)
        stmt = branch.body[0]
        self.assertIsInstance(stmt, ast.Raise)
        self.assertIsInstance(stmt.exc, ast.Call)
        self.assertIsInstance(stmt.exc.func, ast.Name)
        self.assertEqual(stmt.exc.func.id, 'FamilyTableRefused')


if __name__ == '__main__':
    unittest.main()
