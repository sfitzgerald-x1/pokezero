"""Tests of the proof-lane verifier core (gpu_engine/mechanic_proof_verify.py).

Stdlib only, no simulator, no JAX. Records are hand-built in a temporary tree whose files the test writes, and every
digest is computed here at run time. Two family tables are used:

- a small synthetic table in the committed format (``TABLE`` below), for the record-level positive controls and
  negatives;
- the REAL committed ``gpu_engine/proof_families.json``, loaded from the tree (never copied into this file): it must
  parse, its TODAY families must yield expected coverage, records built for real families must pass, and mutated
  copies of the loaded document carry the negatives for each family-table rule.

Each binding of the design verdict (section 1) has a positive control and negatives that must refuse by name or fail
to derive PROVEN/PROVEN/PASS.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_mechanic_proof_verify
"""
from __future__ import annotations

import ast
import copy
import hashlib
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


# ---- The synthetic table (committed format) -----------------------------------------------------------------------

CITED = {'equivalence': 'same recoil handler, dispatch and encodings', 'engine': 'gpu_engine/effects.py:10',
         'sim': 'data/moves.ts:20-24'}
HP_IVS = {'hiddenpower': ('Dark', {'hp': 31, 'atk': 31, 'def': 31, 'spa': 31, 'spd': 31, 'spe': 31}),
          'hiddenpowerfire': ('Fire', {'hp': 30, 'atk': 31, 'def': 30, 'spa': 30, 'spd': 31, 'spe': 30})}


def mref(kind, key) -> dict:
    return {'kind': kind, 'key': key}


def member_spec(kind, key, basis, **extra) -> dict:
    spec = {'basis': basis, 'lane': mpv.LANE_OBLIGATION}
    if kind in mpv.HOLDER_KINDS:
        spec['obligations'] = {o: f'{o} of {key}' for o in mpv.OBLIGATIONS}
    spec.update(extra)
    return spec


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
        s['order_unreachable'] = [{'branch': b, 'order': o, 'reason': 'the entry effect precedes moves'}
                                  for b, o in unreachable]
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
    },
    'families': {
        'A-drizzle': fam('ability', ['drizzle'], ['drizzle'], ['S', 'O'], unreachable=[('S', 'second')]),
        'A-rockhead': fam('ability', ['rockhead'], ['rockhead'], ['S', 'O']),
        'D05': fam('move', ['doubleedge'], ['doubleedge', 'takedown'], ['S', 'M', 'O'], ext=['X'],
                   bases={'takedown': 'DEFINITION_IDENTITY'},
                   spec={'witnesses': ['recoil is one third of the damage'],
                         'cross_family': [{'family': 'A-rockhead', 'obligation': 'recoil blocked'},
                                          {'family': 'SG-reflect', 'obligation': 'recoil under Reflect'}]}),
        'D06': fam('move', ['gigadrain'], ['absorb', 'gigadrain'], ['S', 'O']),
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


def real_document() -> dict:
    return json.loads(real_table_bytes().decode('ascii'))


def write_file(root: Path, rel: str, data: bytes) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def write_tree(root: Path, raw: bytes) -> None:
    for rel in mpv.SOURCE_CLOSURE_FILES:
        write_file(root, rel, f'# closure file {rel}\n'.encode('ascii'))
    write_file(root, mpv.VERIFIER_PATH, Path(mpv.__file__).read_bytes())
    write_file(root, 'gpu_engine/extra_engine_module.py', b'# matched by gpu_engine/*.py\n')
    write_file(root, 'gpu_engine/ported/b00_test.json', b'{}\n')
    write_file(root, 'src/pokezero/data/test_data.json', b'{}\n')
    write_file(root, 'tests/not_in_closure.py', b'# tests are not in the closure\n')
    write_file(root, 'gpu_engine/other_manifest.json', b'{}')     # gpu_engine/*.json is not a closure pattern
    write_file(root, mpv.FAMILY_TABLE_PATH, raw)


def ref(r) -> dict:
    return {'kind': r[0], 'key': r[1]}


def plan_lanes(exp) -> tuple:
    """(lanes, twins, mixed pair or None, control lane per subject): one lane per expected obligation, one scenario."""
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
            plan.append({'mechanic': m, 'branch': b0, 'user_order': o0, 'subject': subj(m)})
    controls = {}
    for m in exp.subjects:
        plan.append({'mechanic': m, 'branch': b0, 'user_order': o0, 'subject': subj(m, 'control')})
        controls[m] = len(plan) - 1
    twins = []
    for m in (exp.full_set if exp.hidden_per_member else exp.full_set[:1]):
        base = find(m)
        plan.append(dict(plan[base]))
        twins.append((base, len(plan) - 1))
    mixed = None
    if exp.mixed_order_required:
        m0 = exp.full_set[0]
        b = next(b for b in exp.lane_branches
                 if (b, 'first') in exp.required_pairs and (b, 'second') in exp.required_pairs)
        mixed = tuple(next(i for i, p in enumerate(plan) if p['mechanic'] == m0 and p['branch'] == b
                           and p['user_order'] == order and p['subject'] == subj(m0)) for order in mpv.USER_ORDERS)
    return plan, twins, mixed, controls, find


def executed_of(p) -> list:
    subject = p['subject']
    if subject and subject['role'] == 'control' and (subject['kind'], subject['key']) == p['mechanic']:
        return [{'kind': 'move', 'key': 'tackle'}]
    return [ref(p['mechanic'])]


def views(i, o, branch) -> list:
    base = {'status': 'EXACT', 'state_equal': True, 'compared': True, 'differences': [], 'refusal': None}
    return [dict(base, step=0, boundary='initial', request_sha256=hx(f'req{i}{o}0'), observed_branch=None),
            dict(base, step=1, boundary='request', request_sha256=hx(f'req{i}{o}1'), observed_branch=branch),
            dict(base, step=2, boundary='terminal', request_sha256=None, observed_branch=None)]


def make_case(family, i, o, keys, whole) -> dict:
    groups = list(mpv.ORACLE_GROUPS) if whole else ['own_core', 'opponent_core']
    declaration = {'family': family, 'keys': keys, 'scenario': 'core', 'lane': i, 'observer': o, 'step': 1,
                   'oracle_groups': groups, 'whole_view': whole}
    return {'case_id': f'{family}-{i}-{o}', 'declaration': declaration,
            'declaration_sha256': mpv.case_declaration_sha256(declaration),
            'oracle_mask_sha256': hx(f'mask{i}{o}'),
            'inputs': {r: hx(f'input{i}{o}') for r in mpv.READERS},
            'full': {r: hx(f'full{i}{o}') for r in mpv.READERS},
            'masked': {r: hx(f'oracle{i}{o}') for r in mpv.READERS},
            'oracle_sha256': hx(f'oracle{i}{o}'), 'oracle_refusal': None, 'differences': []}


def make_record(root: Path, family: str = 'D05', mode: str = 'final', raw: bytes | None = None) -> dict:
    raw = table_bytes() if raw is None else raw
    exp = mpv.expected_coverage(mpv.parse_family_table_bytes(raw), family)
    plan, twins, mixed, controls, find = plan_lanes(exp)
    holder = exp.holder_family
    keys = []
    for m in exp.members:
        i = find(m)
        entry = {'kind': m[0], 'key': m[1], 'bridge': mpv.bridge_key(*m).as_json(),
                 'table_comparison': None if holder else {'rows_equal': True, 'unhandled_handlers': []},
                 'obligations': None, 'integration_lane': ['core', i]}
        if holder:
            entry['obligations'] = {
                'control': {'holder': ['core', i], 'control': ['core', controls[m]]},
                'numerical': {'lane': ['core', i], 'mutation_leaf': f'leaf.{m[1]}', 'witness': None},
                'reveal': {'lane': ['core', i], 'step': 1},
                'downstream': {'lane': ['core', i], 'step': 1}}
        keys.append(entry)
    lanes = [{'lane': i, 'mechanic': ref(p['mechanic']), 'branch': p['branch'], 'user_order': p['user_order'],
              'subject': p['subject'], 'lane_kind': 'random_order', 'teams_sha256': hx(f'teams{i}'),
              'driver_sha256': hx('driver'), 'force': {'draws.0.1': 0} if p['branch'] == 'M' else {}}
             for i, p in enumerate(plan)]
    accuracy = {'event': 'accuracy', 'role': 'accuracy', 'coordinate': 'draws.0.1', 'draw': 99, 'threshold': 85,
                'witnessed': True}
    requirements = [{'name': name, 'kind': kind, 'met': True, 'detail': ''} for name, kind in exp.requirements]
    requirements.append({'name': 'boundary.hp_floor', 'kind': 'boundary', 'met': True, 'detail': ''})
    numerical = {'lanes': [{'scenario': 'core', 'lane': i, 'terminal': 'EXACT', 'executed': executed_of(p),
                            'branch_witnesses': [p['branch']], 'requests': 2,
                            'comparisons': [{'step': 1, 'equal': True}, {'step': 2, 'equal': True}],
                            'chance': [dict(accuracy)] if p['branch'] == 'M' else [], 'unmapped_state': [],
                            'flags': {k: False for k in mpv.NUMERICAL_FLAGS}} for i, p in enumerate(plan)],
                 'requirements': requirements,
                 'mutations': [{'leaf': f'leaf.{r[1]}', 'key': ref(r), 'detected': True, 'errored': False}
                               for r in (exp.members if holder else exp.full_set)]}
    hidden_controls = [{'observer': o, 'lanes': [['core', base], ['core', twin]],
                        'public_input_sha256': [hx(f'in{base}{o}')] * 2,
                        'hidden_state_sha256': [hx(f'hidden{base}'), hx(f'hidden{twin}')],
                        'view_sha256': [hx(f'view{base}{o}')] * 2}
                       for base, twin in twins for o in mpv.OBSERVERS]
    public = {'mode': 'compiled' if mode == 'final' else 'eager', 'backend': 'cpu',
              'table_selection_sha256': hx('tables'), 'declaration_sha256': hx('declaration'),
              'lanes': [{'scenario': 'core', 'lane': i, 'observers': {o: views(i, o, p['branch'])
                                                                       for o in mpv.OBSERVERS}}
                        for i, p in enumerate(plan)],
              'controls': hidden_controls,
              'mixed_order': [{'scenario': 'core', 'step': 1, 'lanes': list(mixed)}] if mixed else []}
    cases = [make_case(family, i, o, [ref(p['mechanic'])], i == 0) for i, p in enumerate(plan) for o in mpv.OBSERVERS]
    return {
        'schema': mpv.RECORD_SCHEMA, 'mode': mode, 'family': family,
        'family_table_sha256': sha(raw),
        'keys': keys, 'representatives': [ref(r) for r in exp.representatives],
        'simulator': {'showdown_commit': ENGINE_MECHANICS_REVISION, 'compiled_tree': hx('compiled tree'),
                      'checks': {'head_is_pinned': True, 'compiled_tree_matches_pool': True,
                                 'pool_label_is_pinned': True},
                      'certified': True},
        'engine': {'source_commit': 'a' * 40, 'source_clean': True, 'ported_digest': hx('ported'),
                   'pool_sha256': hx('pool'), 'move_table_sha256': hx('move table')},
        'harness': {'name': mpv.HARNESS_NAME, 'version': mpv.HARNESS_VERSION, 'policy_sha256': hx('policy'),
                    'contract_sha256': hx('contract')},
        'sources': {p: mpv.source_digest(root, p) for p in mpv.source_closure(root)},
        'artifacts': {name: hx(name) for name in mpv.ARTIFACTS},
        'scenarios': [{'name': 'core', 'seed': 'seed-1', 'steps': 2, 'legs': ['numerical', 'public'],
                       'lanes': lanes}],
        'numerical': numerical,
        'public': public,
        'three_reader': {'reducer_schema': mpv.REDUCER_SCHEMA, 'reducer_verdict': 'PASS',
                         'capture_version': 'capture.v1', 'reducer_version': 'reducer.v2',
                         'report_sha256': hx('reducer_report'),
                         'bindings': {'declaration_sha256': hx('declaration'),
                                      'vocabularies_sha256': hx('vocabularies'),
                                      'item_mapping_sha256': hx('item mapping'),
                                      'feature_masks_sha256': hx('feature masks'),
                                      'table_selection_sha256': hx('tables')},
                         'cases': cases},
        'verdict': {'state': 'PROVEN', 'public': 'PROVEN', 'three_reader': 'PASS'},
    }


def case_index(lane: int, observer: str) -> int:
    return 2 * lane + mpv.OBSERVERS.index(observer)


def redeclare(case: dict) -> None:
    case['declaration_sha256'] = mpv.case_declaration_sha256(case['declaration'])


def key_entry(record: dict, key: str) -> dict:
    return next(k for k in record['keys'] if k['key'] == key)


def lane_index(record: dict, key: str, branch: str, order: str, role=None) -> int:
    for lane in record['scenarios'][0]['lanes']:
        subject = lane['subject']
        if (lane['mechanic']['key'] == key and lane['branch'] == branch and lane['user_order'] == order
                and (subject['role'] if subject else None) == role):
            return lane['lane']
    raise AssertionError(f'no lane {key}/{branch}/{order}/{role}')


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

    def check(self, record: dict, pin=_DEFAULT):
        return mpv.check_record(mpv.dump_record(record), root=self.root,
                                family_table_pin=self.table_sha if pin is _DEFAULT else pin)

    def stage(self, record: dict, manifest_entries=None):
        raw = mpv.dump_record(record)
        rel = f'{mpv.RECORDS_DIR}/{record["family"]}.json'
        write_file(self.root, rel, raw)
        entries = {record['family']: sha(raw)} if manifest_entries is None else manifest_entries
        manifest = mpv.dump_manifest(entries)
        mpath = self.root / 'staged_manifest.json'
        mpath.write_bytes(manifest)
        return (Receipt(mpv.HARNESS_NAME, rel, sha(raw), ENGINE_MECHANICS_REVISION, 'PROVEN'), mpath,
                sha(manifest))

    def verify(self, kind, key, receipt, mpath, msha, pin=_DEFAULT):
        return mpv._verify_receipt_at(kind, key, receipt, root=self.root, manifest_path=mpath, manifest_sha256=msha,
                                      family_table_pin=self.table_sha if pin is _DEFAULT else pin)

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
    """The temporary tree carries the exact bytes of the committed family table."""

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

    def test_hidden_state_family(self):
        self.assertEqual(self.check(self.record('SG-haze')).family, 'SG-haze')

    def test_unresolved_member_family(self):
        self.assertEqual(self.check(self.record('D06')).family, 'D06')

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


# ---- Eligibility: provisional / final -----------------------------------------------------------------------------


class EligibilityTests(_Tree):
    def test_provisional_record_checks_but_never_verifies(self):
        record = self.record(mode='provisional')
        self.assertEqual(record['public']['mode'], 'eager')
        self.assertEqual(self.check(record).mode, 'provisional')
        receipt, mpath, msha = self.stage(record)
        with self.assertRaises(mpv.ProvisionalRecordRefused):
            self.verify('move', 'doubleedge', receipt, mpath, msha)

    def test_provisional_with_compiled_evidence_still_never_verifies(self):
        record = self.record(mode='provisional')
        record['public']['mode'] = 'compiled'
        receipt, mpath, msha = self.stage(record)
        with self.assertRaises(mpv.ProvisionalRecordRefused):
            self.verify('move', 'doubleedge', receipt, mpath, msha)

    def test_final_record_needs_compiled_public_evidence(self):
        record = self.record()
        record['public']['mode'] = 'eager'
        with self.assertRaises(mpv.EligibilityRefused):
            self.check(record)

    def test_unknown_mode(self):
        record = self.record()
        record['mode'] = 'draft'
        with self.assertRaises(mpv.EligibilityRefused):
            self.check(record)


# ---- The pinned, bound family specification -----------------------------------------------------------------------


class FamilySpecificationPinTests(_Tree):
    def test_literal_pin_governs_by_default(self):
        record_bytes = mpv.dump_record(self.record())
        expected = mpv.FamilyTableNotPinned if mpv.FAMILY_TABLE_SHA256 is None else mpv.FamilyTablePinMismatch
        with self.assertRaises(expected):
            mpv.check_record(record_bytes, root=self.root)

    def test_unpinned_specification_refuses(self):
        with self.assertRaises(mpv.FamilyTableNotPinned):
            self.check(self.record(), pin=None)
        receipt, mpath, msha = self.stage(self.record())
        with self.assertRaises(mpv.FamilyTableNotPinned):
            self.verify('move', 'doubleedge', receipt, mpath, msha, pin=None)

    def test_pin_mismatch(self):
        with self.assertRaises(mpv.FamilyTablePinMismatch):
            self.check(self.record(), pin=hx('another table'))

    def test_record_binds_another_table(self):
        record = self.record()
        record['family_table_sha256'] = hx('another table')
        with self.assertRaises(mpv.FamilyTablePinMismatch):
            self.check(record)

    def test_table_changed_after_the_record(self):
        record = self.record()
        changed = copy.deepcopy(TABLE)
        changed['note'] = 'edited after the record'
        write_file(self.root, mpv.FAMILY_TABLE_PATH, table_bytes(changed))
        with self.assertRaises(mpv.FamilyTablePinMismatch):
            self.check(record)

    def test_committed_pin_matches_the_committed_table(self):
        self.assertIsNone(mpv.FAMILY_TABLE_SHA256, 'the lead sets the pin after review; until then it stays None')
        if mpv.FAMILY_TABLE_SHA256 is None:
            self.skipTest('FAMILY_TABLE_SHA256 is not pinned yet (fail closed); nothing to compare')


# ---- Expected coverage comes from the specification ---------------------------------------------------------------


class CoverageFromSpecificationTests(_Tree):
    def test_omitted_member(self):
        record = self.record()
        record['keys'] = [k for k in record['keys'] if k['key'] != 'takedown']
        with self.assertRaises(mpv.FamilyMismatch):
            self.check(record)

    def test_unexpected_member(self):
        record = self.record()
        record['keys'].append({'kind': 'move', 'key': 'tackle', 'bridge': mpv.bridge_key('move', 'tackle').as_json(),
                               'table_comparison': {'rows_equal': True, 'unhandled_handlers': []},
                               'obligations': None, 'integration_lane': ['core', 0]})
        with self.assertRaises(mpv.FamilyMismatch):
            self.check(record)

    def test_duplicate_member(self):
        record = self.record()
        record['keys'].append(copy.deepcopy(record['keys'][0]))
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_representatives_must_equal_the_specification(self):
        record = self.record()
        record['representatives'] = [{'kind': 'move', 'key': 'takedown'}]
        with self.assertRaises(mpv.FamilyMismatch):
            self.check(record)

    def test_riding_argument(self):
        for tc in ({'rows_equal': False, 'unhandled_handlers': []},
                   {'rows_equal': True, 'unhandled_handlers': ['onTryHit']}):
            record = self.record()
            key_entry(record, 'takedown')['table_comparison'] = tc
            with self.subTest(tc=tc), self.assertRaises(mpv.RidingArgumentRefused):
                self.check(record)

    def test_lane_mechanic_outside_the_family(self):
        record = self.record()
        record['scenarios'][0]['lanes'][TAKEDOWN]['mechanic'] = {'kind': 'move', 'key': 'tackle'}
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_lane_branch_outside_the_family(self):
        for branch in ('F', 'K', 'O', 'H', 'R'):
            record = self.record()
            record['scenarios'][0]['lanes'][TAKEDOWN]['branch'] = branch
            with self.subTest(branch), self.assertRaises(mpv.MalformedRecord):
                self.check(record)

    def test_lane_subject_in_a_move_family(self):
        record = self.record()
        record['scenarios'][0]['lanes'][TAKEDOWN]['subject'] = {'kind': 'ability', 'key': 'rockhead',
                                                                 'role': 'holder'}
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_waiting_and_exception_families_cannot_be_proven(self):
        for family in ('SG-reflect', 'SG-psywave', 'X-doubles-only'):
            record = self.record()
            record['family'] = family
            with self.subTest(family=family), self.assertRaises(mpv.FamilyNotProvable):
                self.check(record)

    def test_family_not_in_the_specification(self):
        record = self.record()
        record['family'] = 'D99'
        with self.assertRaises(mpv.FamilyTableRefused):
            self.check(record)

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
                                               if not r['name'].startswith('witness:')]
        self.assertNotProven(record, 'state', 'witness:recoil is one third', 'THIN')
        record = self.record()
        record['numerical']['requirements'].append(copy.deepcopy(record['numerical']['requirements'][0]))
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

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
            with self.subTest(name), self.assertRaises(mpv.MalformedRecord):
                self.check(record)

    def test_omitted_and_duplicate_ledger_lanes(self):
        edits = {
            'numerical lane omitted': lambda r: r['numerical']['lanes'].pop(),
            'numerical lane duplicated': lambda r: r['numerical']['lanes'].append(
                copy.deepcopy(r['numerical']['lanes'][0])),
            'public lane omitted': lambda r: r['public']['lanes'].pop(),
            'public lane duplicated': lambda r: r['public']['lanes'].append(copy.deepcopy(r['public']['lanes'][0])),
            'observer omitted': lambda r: r['public']['lanes'][0]['observers'].pop('p2'),
            'case id repeated': lambda r: r['three_reader']['cases'][1].update(
                case_id=r['three_reader']['cases'][0]['case_id']),
        }
        for name, edit in edits.items():
            record = self.record()
            edit(record)
            with self.subTest(name), self.assertRaises(mpv.MalformedRecord):
                self.check(record)


# ---- Numerical evidence: per lane, not counts ---------------------------------------------------------------------


class NumericalEvidenceTests(_Tree):
    def lane(self, record, index=S_FIRST):
        return record['numerical']['lanes'][index]

    def test_counts_alone_are_malformed(self):
        record = self.record()
        record['numerical'] = {'status_counts': {'EXACT': 8}, 'requests_compared': 16, 'uses': 8}
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_deferred_lane(self):
        record = self.record()
        self.lane(record)['terminal'] = 'DEFERRED'
        self.assertNotProven(record, 'state', 'DEFERRED', 'HARNESS_GAP')

    def test_failed_terminal(self):
        record = self.record()
        self.lane(record)['terminal'] = 'MISMATCH'
        self.assertNotProven(record, 'state', 'MISMATCH', 'FAILED')

    def test_flags(self):
        for flag in mpv.NUMERICAL_FLAGS:
            record = self.record()
            self.lane(record)['flags'][flag] = True
            with self.subTest(flag=flag):
                self.assertNotProven(record, 'state', flag, 'HARNESS_GAP')

    def test_missing_comparison(self):
        record = self.record()
        self.lane(record)['requests'] = 3
        self.assertNotProven(record, 'state', '3 requests but 2 state comparisons', 'HARNESS_GAP')

    def test_unequal_comparison(self):
        record = self.record()
        self.lane(record)['comparisons'][1]['equal'] = False
        self.assertNotProven(record, 'state', 'not equal', 'FAILED')

    def test_unmapped_state(self):
        record = self.record()
        self.lane(record)['unmapped_state'] = ['volatile:foresight']
        self.assertNotProven(record, 'state', 'unmapped state', 'HARNESS_GAP')

    def test_branch_not_witnessed(self):
        record = self.record()
        self.lane(record, M_FIRST)['branch_witnesses'] = ['S']
        self.assertNotProven(record, 'state', 'branch M was not witnessed', 'THIN')

    def test_extension_branch_not_witnessed(self):
        record = self.record()
        self.lane(record, X_SECOND)['branch_witnesses'] = ['S']
        self.assertNotProven(record, 'state', 'branch X was not witnessed', 'THIN')

    def test_mechanic_not_executed(self):
        record = self.record()
        self.lane(record, TAKEDOWN)['executed'] = [{'kind': 'move', 'key': 'doubleedge'}]
        error = self.assertNotProven(record, 'state', 'was not executed', 'THIN')
        self.assertTrue(any('member' in r and 'takedown' in r for r in error.reasons), error.reasons)

    def test_miss_lane_without_chance_witness(self):
        record = self.record()
        self.lane(record, M_SECOND)['chance'] = []
        self.assertNotProven(record, 'state', 'chance witness', 'THIN')

    def test_unwitnessed_chance_event(self):
        record = self.record()
        self.lane(record, M_SECOND)['chance'][0]['witnessed'] = False
        self.assertNotProven(record, 'state', 'not witnessed', 'THIN')

    def test_full_set_member_without_attributed_mutation(self):
        record = self.record()
        record['numerical']['mutations'] = [m for m in record['numerical']['mutations']
                                            if m['key']['key'] != 'doubleedge']
        self.assertNotProven(record, 'state', 'no mutation self-test', 'THIN')
        record = self.record('D06')
        record['numerical']['mutations'] = [m for m in record['numerical']['mutations'] if m['key']['key'] != 'absorb']
        self.assertNotProven(record, 'state', "attributed to ('move', 'absorb')", 'THIN')

    def test_mutation_errored_or_undetected(self):
        record = self.record()
        record['numerical']['mutations'][0]['errored'] = True
        self.assertNotProven(record, 'state', 'errored', 'HARNESS_GAP')
        record = self.record()
        record['numerical']['mutations'][0]['detected'] = False
        self.assertNotProven(record, 'state', 'not detected', 'THIN')

    def test_requirements(self):
        record = self.record()
        record['numerical']['requirements'] = []
        self.assertNotProven(record, 'state', 'no boundary or interaction requirement', 'THIN')
        record = self.record()
        record['numerical']['requirements'][0]['met'] = False
        self.assertNotProven(record, 'state', 'not met', 'THIN')


# ---- Public evidence: per lane, per observer, per step ------------------------------------------------------------


class PublicEvidenceTests(_Tree):
    def view(self, record, lane, observer, step):
        return record['public']['lanes'][lane]['observers'][observer][step]

    def test_b2_limit_never_earns_proven(self):
        record = self.record()
        self.view(record, S_FIRST, 'p1', 1)['status'] = 'B2_LIMIT'
        self.assertNotProven(record, 'public', 'never earns PROVEN', 'THIN')

    def test_not_compared_status(self):
        record = self.record()
        self.view(record, S_FIRST, 'p2', 1)['status'] = 'NOT_COMPARED'
        self.assertNotProven(record, 'public', 'never earns PROVEN', 'THIN')

    def test_refused_view_cannot_pass(self):
        record = self.record()
        self.view(record, M_SECOND, 'p2', 0)['refusal'] = {'kind': 'LANE_CLOSED:MISMATCH', 'error': 7}
        self.assertNotProven(record, 'public', 'required view refused (LANE_CLOSED:MISMATCH)', 'THIN')

    def test_refusal_kind_is_a_named_code(self):
        record = self.record()
        self.view(record, M_SECOND, 'p2', 0)['refusal'] = {'kind': 'b2', 'error': 7}
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_uncompared_initial_view(self):
        record = self.record()
        self.view(record, M_SECOND, 'p1', 0)['compared'] = False
        self.assertNotProven(record, 'public', 'view not compared', 'THIN')

    def test_failed_views(self):
        edits = {'state_equal': lambda v: v.update(state_equal=False),
                 'device mismatch': lambda v: v.update(status='MISMATCH'),
                 'differences': lambda v: v.update(differences=['hp'])}
        for name, edit in edits.items():
            record = self.record()
            edit(self.view(record, M_SECOND, 'p1', 1))
            with self.subTest(name):
                self.assertNotProven(record, 'public', 'public', 'FAILED')

    def test_missing_step_view(self):
        record = self.record()
        del record['public']['lanes'][M_SECOND]['observers']['p2'][1]
        del record['three_reader']['cases'][case_index(M_SECOND, 'p2')]
        self.assertNotProven(record, 'public', 'one per step', 'THIN')

    def test_views_stop_without_terminal(self):
        record = self.record()
        record['public']['lanes'][M_SECOND]['observers']['p2'].pop()
        self.assertNotProven(record, 'public', 'without a terminal view', 'THIN')

    def test_no_owning_request(self):
        record = self.record()
        self.view(record, M_SECOND, 'p1', 1)['request_sha256'] = None
        self.assertNotProven(record, 'public', 'no owning request', 'THIN')

    def test_branch_not_observed_by_one_observer(self):
        record = self.record()
        self.view(record, M_FIRST, 'p2', 1)['observed_branch'] = 'S'
        self.assertNotProven(record, 'public', 'branch M not observed', 'THIN')

    def test_hidden_state_control_per_observer(self):
        record = self.record()
        record['public']['controls'] = [c for c in record['public']['controls'] if c['observer'] != 'p2']
        self.assertNotProven(record, 'public', 'no valid hidden-state control for p2', 'THIN')

    def test_invalid_controls(self):
        edits = {'public inputs differ': lambda c: c['public_input_sha256'].__setitem__(1, hx('other input')),
                 'hidden states are equal': lambda c: c['hidden_state_sha256'].__setitem__(
                     1, c['hidden_state_sha256'][0]),
                 'hidden state leaks': lambda c: c['view_sha256'].__setitem__(1, hx('other view'))}
        for text, edit in edits.items():
            record = self.record()
            edit(record['public']['controls'][0])
            with self.subTest(text):
                self.assertNotProven(record, 'public', text, 'THIN')

    def test_hidden_control_per_member_with_h(self):
        record = self.record('SG-haze')
        record['public']['controls'] = []
        self.assertNotProven(record, 'public', 'branch H', 'THIN')

    def test_mixed_order(self):
        edits = {'no valid mixed-order step group': lambda r: r['public'].update(mixed_order=[]),
                 'both user orders': lambda r: r['public']['mixed_order'][0].update(lanes=[S_FIRST, M_FIRST]),
                 'not a random-order lane': lambda r: r['scenarios'][0]['lanes'][S_SECOND].update(
                     lane_kind='scripted')}
        for text, edit in edits.items():
            record = self.record()
            edit(record)
            with self.subTest(text):
                self.assertNotProven(record, 'public', text, 'THIN')


# ---- Capture-ledger interface (PV4) -------------------------------------------------------------------------------


class CaptureInterfaceTests(_Tree):
    def view(self, record, lane, observer, step):
        return record['public']['lanes'][lane]['observers'][observer][step]

    def test_random_order_initial_without_mover_is_excused(self):
        record = self.record()
        for observer in mpv.OBSERVERS:
            view = self.view(record, S_FIRST, observer, 0)
            view.update(compared=False, refusal={'kind': mpv.RANDOM_ORDER_NO_MOVER, 'error': 'no first mover'})
        self.assertEqual(self.check(record).family, 'D05')

    def test_the_excuse_is_only_for_a_random_order_initial_boundary(self):
        record = self.record()
        record['scenarios'][0]['lanes'][M_FIRST]['lane_kind'] = 'scripted'
        self.view(record, M_FIRST, 'p1', 0).update(compared=False, refusal={'kind': mpv.RANDOM_ORDER_NO_MOVER,
                                                                             'error': 'x'})
        self.assertNotProven(record, 'public', 'required view refused', 'THIN')

    def test_recorded_lane_kind_is_accepted(self):
        record = self.record()
        record['scenarios'][0]['lanes'][TAKEDOWN]['lane_kind'] = 'recorded'
        self.assertEqual(self.check(record).family, 'D05')

    def test_wait_and_terminal_boundaries_are_not_reader_comparisons(self):
        record = self.record()
        self.view(record, M_FIRST, 'p1', 2).update(compared=False)
        self.view(record, M_FIRST, 'p2', 2).update(boundary='wait', compared=False, request_sha256=hx('wait request'))
        self.assertEqual(self.check(record).family, 'D05')

    def test_a_case_must_sit_on_a_compared_unrefused_step(self):
        record = self.record()
        self.view(record, M_FIRST, 'p1', 1)['compared'] = False
        with self.assertRaises(mpv.EvidenceBindingRefused):
            self.check(record)

    def test_reader_names_match_the_capture(self):
        path = mpv.REPO_ROOT / 'gpu_engine' / 'proof_capture.py'
        if not path.exists():
            self.skipTest('gpu_engine/proof_capture.py is not in this tree')
        source = path.read_text(encoding='utf-8')
        found = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('READERS', 'LANE_KINDS'):
                    found[node.targets[0].id] = ast.literal_eval(node.value)
        self.assertEqual(found.get('READERS'), mpv.READERS)
        self.assertEqual(found.get('LANE_KINDS'), mpv.LANE_KINDS)
        self.assertIn(repr(mpv.RANDOM_ORDER_NO_MOVER), source)


# ---- Three-reader evidence bound to this family; the oracle's interface (PV3) -------------------------------------


class ThreeReaderEvidenceTests(_Tree):
    def case(self, record, lane=S_FIRST, observer='p1'):
        return record['three_reader']['cases'][case_index(lane, observer)]

    def test_case_bindings(self):
        edits = {
            'declaration digest': lambda c: c['declaration'].update(oracle_groups=['own_core']),
            'another family': lambda c: c['declaration'].update(family='D06'),
            'a key outside the family': lambda c: c['declaration']['keys'].append({'kind': 'move', 'key': 'tackle'}),
            'not a public lane': lambda c: c['declaration'].update(lane=99),
            'not a compared step': lambda c: c['declaration'].update(step=7),
            'a terminal step': lambda c: c['declaration'].update(step=2),
        }
        for name, edit in edits.items():
            record = self.record()
            edit(self.case(record, M_FIRST))
            with self.subTest(name), self.assertRaises(mpv.EvidenceBindingRefused):
                self.check(record)

    def test_declaration_digest_is_recomputed(self):
        record = self.record()
        case = self.case(record, M_FIRST)
        case['declaration']['oracle_groups'] = ['own_core']
        redeclare(case)
        self.assertEqual(self.check(record).family, 'D05')

    def test_oracle_groups_are_the_oracle_names(self):
        record = self.record()
        case = self.case(record, M_FIRST)
        case['declaration']['oracle_groups'] = ['own_core', 'belief']
        redeclare(case)
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_whole_view_declares_every_oracle_group(self):
        record = self.record()
        case = self.case(record, S_FIRST)
        case['declaration']['oracle_groups'] = list(mpv.ORACLE_GROUPS[:-1])
        redeclare(case)
        with self.assertRaises(mpv.EvidenceBindingRefused):
            self.check(record)

    def test_oracle_refusal_fails_the_case_by_name(self):
        record = self.record()
        case = self.case(record, S_FIRST, 'p2')
        case.update(oracle_sha256=None, oracle_refusal='ORACLE_WHOLE_VIEW_NOT_COVERED: categorical_all uncovered')
        self.assertNotProven(record, 'three_reader', 'oracle refused (ORACLE_WHOLE_VIEW_NOT_COVERED', 'FAIL')

    def test_oracle_answer_and_refusal_shape(self):
        edits = {'both null': lambda c: c.update(oracle_sha256=None),
                 'both set': lambda c: c.update(oracle_refusal='ORACLE_PLAN'),
                 'unnamed refusal': lambda c: c.update(oracle_sha256=None, oracle_refusal='it failed')}
        for name, edit in edits.items():
            record = self.record()
            edit(self.case(record, M_FIRST))
            with self.subTest(name), self.assertRaises(mpv.MalformedRecord):
                self.check(record)

    def test_oracle_group_names_match_the_oracle(self):
        path = mpv.REPO_ROOT / 'gpu_engine' / 'proof_oracle.py'
        if not path.exists():
            self.skipTest('gpu_engine/proof_oracle.py is not in this tree')
        names = tuple(node.args[0].value for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'CellGroup'
                      and node.args and isinstance(node.args[0], ast.Constant))
        self.assertEqual(names, mpv.ORACLE_GROUPS)

    def test_record_bindings(self):
        for key in ('declaration_sha256', 'table_selection_sha256'):
            record = self.record()
            record['three_reader']['bindings'][key] = hx('another binding')
            with self.subTest(key), self.assertRaises(mpv.EvidenceBindingRefused):
                self.check(record)
        record = self.record()
        record['three_reader']['report_sha256'] = hx('another report')
        with self.assertRaises(mpv.CaptureDigestMismatch):
            self.check(record)

    def test_refused_reader_view_cannot_pass(self):
        for field in ('inputs', 'full', 'masked'):
            record = self.record()
            self.case(record)[field]['live_python'] = None
            with self.subTest(field):
                self.assertNotProven(record, 'three_reader', 'view refused', 'FAIL')

    def test_missing_reader_is_malformed(self):
        record = self.record()
        del self.case(record)['full']['wire_fold']
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_three_readers_agreeing_on_a_wrong_value(self):
        record = self.record()
        for reader in mpv.READERS:
            self.case(record)['masked'][reader] = hx('the same wrong value')
        self.assertNotProven(record, 'three_reader', 'differs from the oracle', 'FAIL')

    def test_readers_full_views_differ(self):
        record = self.record()
        self.case(record)['full']['wire_fold'] = hx('different full view')
        self.assertNotProven(record, 'three_reader', 'full views differ', 'FAIL')

    def test_case_differences(self):
        record = self.record()
        self.case(record)['differences'] = ['hp']
        self.assertNotProven(record, 'three_reader', 'differences', 'FAIL')

    def test_every_key_needs_a_case(self):
        record = self.record()
        drop = {case_index(TAKEDOWN, o) for o in mpv.OBSERVERS}
        record['three_reader']['cases'] = [c for i, c in enumerate(record['three_reader']['cases']) if i not in drop]
        self.assertNotProven(record, 'three_reader', "key ('move', 'takedown') is in no passing case", 'FAIL')

    def test_whole_view_per_observer(self):
        record = self.record()
        case = self.case(record, S_FIRST, 'p2')
        case['declaration']['whole_view'] = False
        redeclare(case)
        self.assertNotProven(record, 'three_reader', 'whole-view case for p2', 'FAIL')

    def test_mixed_order_cases(self):
        record = self.record()
        drop = {case_index(S_SECOND, o) for o in mpv.OBSERVERS}
        record['three_reader']['cases'] = [c for i, c in enumerate(record['three_reader']['cases']) if i not in drop]
        self.assertNotProven(record, 'three_reader', 'mixed-order group', 'FAIL')

    def test_hidden_state_control_cases(self):
        record = self.record()
        drop = {case_index(TWIN, o) for o in mpv.OBSERVERS}
        record['three_reader']['cases'] = [c for i, c in enumerate(record['three_reader']['cases']) if i not in drop]
        self.assertNotProven(record, 'three_reader', 'hidden-state control', 'FAIL')

    def test_case_on_a_lane_without_good_public_evidence(self):
        record = self.record()
        record['public']['lanes'][M_SECOND]['observers']['p1'][1]['status'] = 'B2_LIMIT'
        self.assertNotProven(record, 'three_reader', 'no good public evidence', 'FAIL')

    def test_reducer_result(self):
        for key, value in (('reducer_verdict', 'FAIL'), ('reducer_schema', 'pokezero.v6-reader-parity.v1')):
            record = self.record()
            record['three_reader'][key] = value
            with self.subTest(key):
                self.assertNotProven(record, 'three_reader', 'reducer', 'FAIL')


# ---- Item 4: no riders; ability and item members carry the four obligations ---------------------------------------


class ObligationEvidenceTests(_Tree):
    def test_rider_field_is_refused(self):
        record = self.record()
        key_entry(record, 'takedown')['rider'] = {'contract_entry': 'x', 'encountered': 1}
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)
        self.assertFalse(hasattr(mpv, 'RiderEvidenceRefused'))

    def test_holder_member_shapes(self):
        edits = {
            'no obligations': lambda e: e.update(obligations=None),
            'a table comparison': lambda e: e.update(table_comparison={'rows_equal': True, 'unhandled_handlers': []}),
            'an obligation missing': lambda e: e['obligations'].pop('reveal'),
            'control lanes swapped': lambda e: e['obligations'].update(
                control={'holder': ['core', LO_CONTROL], 'control': ['core', LO_HOLDER]}),
            'control lanes of another order': lambda e: e['obligations']['control'].update(
                holder=['core', LO_SECOND]),
            'numerical names both': lambda e: e['obligations']['numerical'].update(witness='heal line'),
            'numerical names neither': lambda e: e['obligations']['numerical'].update(mutation_leaf=None),
            'numerical on the control lane': lambda e: e['obligations']['numerical'].update(
                lane=['core', LO_CONTROL]),
            'downstream at the initial step': lambda e: e['obligations']['downstream'].update(step=0),
            'reveal lane not a lane': lambda e: e['obligations']['reveal'].update(lane=['core', 99]),
        }
        for name, edit in edits.items():
            record = self.record('I-leftovers')
            edit(key_entry(record, 'leftovers'))
            with self.subTest(name), self.assertRaises(mpv.ObligationEvidenceRefused):
                self.check(record)

    def test_move_member_carries_no_obligations(self):
        record = self.record()
        key_entry(record, 'takedown')['obligations'] = {o: {} for o in mpv.OBLIGATIONS}
        with self.assertRaises(mpv.ObligationEvidenceRefused):
            self.check(record)

    def test_numerical_obligation_needs_an_attributed_mutation(self):
        record = self.record('I-leftovers')
        key_entry(record, 'leftovers')['obligations']['numerical']['mutation_leaf'] = 'leaf.elsewhere'
        self.assertNotProven(record, 'state', "mutation 'leaf.elsewhere' is not a detected mutation", 'THIN')

    def test_numerical_obligation_may_name_a_witness_instead(self):
        record = self.record('I-leftovers')
        key_entry(record, 'leftovers')['obligations']['numerical'].update(mutation_leaf=None,
                                                                          witness='the switch mask is the witness')
        record['numerical']['mutations'] = []
        self.assertEqual(self.check(record).family, 'I-leftovers')

    def test_control_lane_executing_the_holder(self):
        record = self.record('I-leftovers')
        record['numerical']['lanes'][LO_CONTROL]['executed'].append({'kind': 'item', 'key': 'leftovers'})
        self.assertNotProven(record, 'state', 'control obligation control lane', 'THIN')

    def test_control_lane_without_public_evidence(self):
        record = self.record('I-leftovers')
        record['public']['lanes'][LO_CONTROL]['observers']['p1'][1]['status'] = 'B2_LIMIT'
        self.assertNotProven(record, 'public', 'control obligation control lane', 'THIN')

    def test_reveal_and_downstream_need_passing_cases_for_both_observers(self):
        for name in ('reveal', 'downstream'):
            record = self.record('I-leftovers')
            key_entry(record, 'leftovers')['obligations'][name]['step'] = 2
            with self.subTest(name):
                self.assertNotProven(record, 'three_reader', f'{name} obligation has no passing p1 case', 'FAIL')

    def test_holder_subject_must_be_a_member(self):
        record = self.record('I-leftovers')
        record['scenarios'][0]['lanes'][LO_CONTROL]['subject']['key'] = 'shellbell'
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)


# ---- Item 6: one NUM+P1+P2 integration lane per member ------------------------------------------------------------


class IntegrationLaneTests(_Tree):
    def test_every_key_names_its_integration_lane(self):
        record = self.record()
        del key_entry(record, 'takedown')['integration_lane']
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_integration_lane_must_execute_the_member(self):
        record = self.record()
        key_entry(record, 'takedown')['integration_lane'] = ['core', S_FIRST]
        with self.assertRaises(mpv.ObligationEvidenceRefused):
            self.check(record)

    def test_integration_lane_must_run_both_legs(self):
        record = self.record()
        key_entry(record, 'takedown')['integration_lane'] = ['elsewhere', 0]
        with self.assertRaises(mpv.ObligationEvidenceRefused):
            self.check(record)

    def test_integration_lane_numerical_result(self):
        record = self.record()
        record['numerical']['lanes'][TAKEDOWN]['branch_witnesses'] = []
        self.assertNotProven(record, 'state', 'integration lane', 'THIN')

    def test_integration_lane_needs_both_observer_views(self):
        record = self.record()
        drop = {case_index(TAKEDOWN, 'p2')}
        record['three_reader']['cases'] = [c for i, c in enumerate(record['three_reader']['cases']) if i not in drop]
        self.assertNotProven(record, 'three_reader', 'no passing p2 case on its NUM+P1+P2 integration lane', 'FAIL')

    def test_integration_lane_public_evidence(self):
        record = self.record()
        record['public']['lanes'][TAKEDOWN]['observers']['p2'][0]['status'] = 'NOT_COMPARED'
        self.assertNotProven(record, 'public', 'integration lane', 'THIN')


# ---- Item 5: the riding basis -------------------------------------------------------------------------------------


class RidingBasisTests(_Tree):
    def test_unresolved_member_needs_its_own_full_branch_set(self):
        exp = mpv.expected_coverage(mpv.parse_family_table_bytes(table_bytes()), 'D06')
        self.assertEqual(exp.full_set, (('move', 'absorb'), ('move', 'gigadrain')))
        record = self.record('D06')
        lane = lane_index(record, 'absorb', 'S', 'second')
        record['scenarios'][0]['lanes'][lane]['user_order'] = 'first'
        self.assertNotProven(record, 'state', 'absorb/S/second', 'THIN')

    def test_cited_member_needs_only_its_integration_lane(self):
        exp = mpv.expected_coverage(mpv.parse_family_table_bytes(table_bytes()), 'D05')
        self.assertEqual(exp.full_set, (('move', 'doubleedge'),))
        self.assertEqual(exp.cited, (('move', 'takedown'),))
        self.assertFalse(any(m == ('move', 'takedown') for m, _, _ in exp.ordered_cells))


# ---- Source closure: the reviewed fixed list ----------------------------------------------------------------------


class SourceClosureTests(_Tree):
    def test_closure_expansion(self):
        closure = mpv.source_closure(self.root)
        for rel in mpv.SOURCE_CLOSURE_FILES + ('gpu_engine/extra_engine_module.py', 'gpu_engine/ported/b00_test.json',
                                               'src/pokezero/data/test_data.json'):
            self.assertIn(rel, closure)
        for rel in (mpv.FAMILY_TABLE_PATH, mpv.MANIFEST_REL_PATH, 'tests/not_in_closure.py',
                    'gpu_engine/other_manifest.json'):
            self.assertNotIn(rel, closure)

    def test_record_omits_a_closure_file(self):
        record = self.record()
        del record['sources']['gpu_engine/extra_engine_module.py']
        with self.assertRaises(mpv.SourceClosureRefused):
            self.check(record)

    def test_record_adds_a_file(self):
        record = self.record()
        record['sources']['tests/not_in_closure.py'] = sha((self.root / 'tests/not_in_closure.py').read_bytes())
        with self.assertRaises(mpv.SourceClosureRefused):
            self.check(record)

    def test_changed_file(self):
        record = self.record()
        write_file(self.root, 'gpu_engine/transition.py', b'# a later wire edit\n')
        with self.assertRaises(mpv.SourceDigestMismatch):
            self.check(record)

    def test_new_file_in_the_closure(self):
        record = self.record()
        write_file(self.root, 'gpu_engine/new_callbacks.py', b'# new\n')
        with self.assertRaises(mpv.SourceClosureRefused):
            self.check(record)

    def test_named_file_missing(self):
        record = self.record()
        (self.root / 'gpu_engine/proof_oracle.py').unlink()
        with self.assertRaises(mpv.SourceClosureRefused):
            self.check(record)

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
        with self.assertRaises(mpv.SourceDigestMismatch):
            self.check(record)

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


# ---- Forged verdicts, diagnostics, record bytes, simulator pin ----------------------------------------------------


class ForgedVerdictTests(_Tree):
    def test_stored_verdict_differs_from_derived(self):
        record = self.record()
        record['verdict']['public'] = 'THIN'
        with self.assertRaises(mpv.VerdictMismatch):
            self.check(record)

    def test_stored_proven_over_thin_evidence(self):
        record = self.record()
        record['public']['mixed_order'] = []
        self.assertEqual(record['verdict'], {'state': 'PROVEN', 'public': 'PROVEN', 'three_reader': 'PASS'})
        self.assertNotProven(record, 'public', 'mixed-order')

    def test_verdict_with_extra_field(self):
        record = self.record()
        record['verdict']['promoted'] = True
        with self.assertRaises(mpv.VerdictMismatch):
            self.check(record)


class DiagnosticAndBytesTests(_Tree):
    def test_record_carrying_diagnostic_flags(self):
        for flag in ('diagnostic', 'promotable', 'registry_eligible'):
            record = self.record()
            record[flag] = True
            with self.subTest(flag), self.assertRaises(mpv.DiagnosticRecordRefused):
                self.check(record)

    def test_diagnostic_historical_and_unknown_schemas(self):
        for schema, error in ((mpv.DIAGNOSTIC_RECORD_SCHEMAS[0], mpv.DiagnosticRecordRefused),
                              (mpv.HISTORICAL_RECORD_SCHEMA, mpv.HistoricalRecordRefused),
                              ('pokezero.mechanic_proof.record.v0', mpv.MalformedRecord)):
            record = self.record()
            record['schema'] = schema
            with self.subTest(schema), self.assertRaises(error):
                self.check(record)

    def test_non_canonical_bytes(self):
        raw = mpv.dump_record(self.record()) + b' '
        with self.assertRaises(mpv.MalformedRecord):
            mpv.check_record(raw, root=self.root, family_table_pin=self.table_sha)

    def test_duplicate_json_key(self):
        raw = mpv.dump_record(self.record())
        raw = raw.replace(b'{\n "artifacts"', b'{\n "mode": "final",\n "artifacts"', 1)
        with self.assertRaises(mpv.MalformedRecord):
            mpv.check_record(raw, root=self.root, family_table_pin=self.table_sha)

    def test_absolute_path_refused(self):
        record = self.record()
        record['public']['backend'] = '/an/absolute/path'
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_dirty_tree(self):
        record = self.record()
        record['engine']['source_clean'] = False
        with self.assertRaises(mpv.DirtyTreeRefused):
            self.check(record)

    def test_simulator_pin(self):
        record = self.record()
        record['simulator']['showdown_commit'] = 'b' * 40
        with self.assertRaises(mpv.SimulatorPinMismatch):
            self.check(record)
        record = self.record()
        record['simulator']['checks']['head_is_pinned'] = False
        with self.assertRaises(mpv.SimulatorPinMismatch):
            self.check(record)
        receipt, mpath, msha = self.stage(self.record())
        with self.assertRaises(mpv.SimulatorPinMismatch):
            self.verify('move', 'doubleedge', receipt._replace(showdown_commit='b' * 40), mpath, msha)


# ---- Receipt and manifest -----------------------------------------------------------------------------------------


class ReceiptAndManifestTests(_Tree):
    def test_committed_manifest_matches_its_literal_pin(self):
        self.assertEqual(dict(mpv.load_manifest()), {})
        self.assertEqual(mpv.MANIFEST_PATH.read_bytes(), mpv.dump_manifest({}))
        self.assertEqual(sha(b'{}'), mpv.MANIFEST_SHA256)

    def test_manifest_digest_mismatch(self):
        with self.assertRaises(mpv.ManifestDigestMismatch):
            mpv._load_manifest_at(mpv.MANIFEST_PATH, hx('not the manifest'))
        receipt, mpath, msha = self.stage(self.record())
        with self.assertRaises(mpv.ManifestDigestMismatch):
            self.verify('move', 'doubleedge', receipt, mpath, hx('not the manifest'))
        self.assertIs(self.verify('move', 'doubleedge', receipt, mpath, msha), True)

    def test_non_canonical_manifest(self):
        path = self.root / 'loose_manifest.json'
        path.write_bytes(b'{ }')
        with self.assertRaises(mpv.ManifestRefused):
            mpv._load_manifest_at(path, sha(b'{ }'))

    def test_manifest_pins_another_record(self):
        receipt, mpath, msha = self.stage(self.record(), manifest_entries={'D05': hx('another record')})
        with self.assertRaises(mpv.RecordHashMismatch):
            self.verify('move', 'doubleedge', receipt, mpath, msha)

    def test_record_bytes_changed_after_pinning(self):
        receipt, mpath, msha = self.stage(self.record())
        (self.root / receipt.record).write_bytes(mpv.dump_record(self.record()) + b' ')
        with self.assertRaises(mpv.RecordHashMismatch):
            self.verify('move', 'doubleedge', receipt, mpath, msha)

    def test_family_not_pinned(self):
        receipt, mpath, msha = self.stage(self.record(), manifest_entries={})
        with self.assertRaises(mpv.ReceiptRefused):
            self.verify('move', 'doubleedge', receipt, mpath, msha)

    def test_receipt_fields(self):
        receipt, mpath, msha = self.stage(self.record())
        for bad in (receipt._replace(harness='move_proof.v2'), receipt._replace(verdict='THIN'),
                    receipt._replace(record='gpu_engine/move_proofs/D05.json'),
                    receipt._replace(record_sha256='abc')):
            with self.subTest(receipt=bad), self.assertRaises(mpv.ReceiptRefused):
                self.verify('move', 'doubleedge', bad, mpath, msha)


# ---- Key bridges --------------------------------------------------------------------------------------------------


class HiddenPowerBridgeTests(_Tree):
    def test_forward_bridge(self):
        self.assertEqual(mpv.bridge_key('move', 'hiddenpowerfire'), mpv.Bridge(('hiddenpower',), 'Fire'))
        self.assertEqual(mpv.bridge_key('move', 'hiddenpower'), mpv.Bridge(('hiddenpower',), None))
        self.assertEqual(mpv.bridge_key('move', 'tackle'), mpv.Bridge(('tackle',), None))
        with self.assertRaises(mpv.BridgeRefused):
            mpv.bridge_key('move', 'hiddenpowernormal')

    def test_reverse_bridge_and_round_trip(self):
        self.assertEqual(len(mpv.HIDDEN_POWER_TYPES), 16)
        for hp_type in mpv.HIDDEN_POWER_TYPES:
            key = mpv.key_of_simulator('move', 'hiddenpower', hp_type)
            self.assertEqual(key, 'hiddenpower' + hp_type.lower())
            self.assertEqual(mpv.bridge_key('move', key), mpv.Bridge(('hiddenpower',), hp_type))
        self.assertEqual(mpv.key_of_simulator('move', 'hiddenpower'), 'hiddenpower')
        for args in (('hiddenpowerfire',), ('hiddenpower', 'Normal'), ('tackle', 'Fire')):
            with self.subTest(args=args), self.assertRaises(mpv.BridgeRefused):
                mpv.key_of_simulator('move', *args)

    def test_iv_type_formula(self):
        # Hand checks (sim/dex.ts:344-354): all 31 is Dark, all 30 is Fighting, x = 2 + 32 = 34 -> 510 // 63 = 8 Fire.
        self.assertEqual(mpv.hidden_power_type_of_ivs(dict.fromkeys(('hp', 'atk', 'def', 'spa', 'spd', 'spe'), 31)),
                         'Dark')
        self.assertEqual(mpv.hidden_power_type_of_ivs(dict.fromkeys(('hp', 'atk', 'def', 'spa', 'spd', 'spe'), 30)),
                         'Fighting')
        self.assertEqual(mpv.hidden_power_type_of_ivs(HP_IVS['hiddenpowerfire'][1]), 'Fire')

    def test_typed_hidden_power_record(self):
        receipt, mpath, msha = self.stage(self.record('S14'))
        self.assertIs(self.verify('move', 'hiddenpowerfire', receipt, mpath, msha), True)
        self.assertIs(self.verify('move', 'hiddenpower', receipt, mpath, msha), True)
        with self.assertRaises(mpv.KeyNotCovered):
            self.verify('move', 'hiddenpowerwater', receipt, mpath, msha)

    def test_unbridged_typed_hidden_power_record(self):
        for bridge in ({'simulator_ids': ['hiddenpowerfire'], 'hidden_power_type': None},
                       {'simulator_ids': ['hiddenpower'], 'hidden_power_type': None},
                       {'simulator_ids': ['hiddenpower'], 'hidden_power_type': 'Water'}):
            record = self.record('S14')
            key_entry(record, 'hiddenpowerfire')['bridge'] = bridge
            with self.subTest(bridge=bridge), self.assertRaises(mpv.BridgeRefused):
                self.check(record)


class NoEffectBridgeTests(_Tree):
    def test_names_equal_the_ported_list(self):
        self.assertEqual(mpv.NOEFFECT_NAMES, ported.GEN3_NOEFFECT_ITEMS)
        self.assertEqual(len(mpv.NOEFFECT_NAMES), 54)
        self.assertEqual(mpv.SHARED_ITEM_KEY, ported.SHARED_NOEFFECT_ITEM)
        self.assertEqual(mpv.BATTLE_ITEMS, ported.GEN3_EFFECT_ITEMS | {ported.MAIL})
        self.assertEqual(len(mpv.BATTLE_ITEMS), 61)
        self.assertEqual(mpv.ITEM_KEYS, tuple(ported.LINEAGE2_ITEMS[1:]))

    def test_forward_and_reverse_bridge(self):
        self.assertEqual(mpv.bridge_key('item', '#noeffect'),
                         mpv.Bridge(tuple(sorted(ported.GEN3_NOEFFECT_ITEMS)), None))
        for name in sorted(mpv.NOEFFECT_NAMES):
            self.assertEqual(mpv.key_of_simulator('item', name), '#noeffect')
        self.assertEqual(mpv.key_of_simulator('item', 'leftovers'), 'leftovers')
        with self.assertRaises(mpv.BridgeRefused):
            mpv.check_key('item', 'pokeball')
        with self.assertRaises(mpv.KeyRefused):
            mpv.key_of_simulator('item', 'berryjuice')

    def test_noeffect_record(self):
        receipt, mpath, msha = self.stage(self.record('I-noeffect'))
        self.assertIs(self.verify('item', '#noeffect', receipt, mpath, msha), True)
        with self.assertRaises(mpv.BridgeRefused):
            self.verify('item', 'pokeball', receipt, mpath, msha)

    def test_noeffect_record_with_wrong_names(self):
        record = self.record('I-noeffect')
        record['keys'][0]['bridge']['simulator_ids'] = sorted(mpv.NOEFFECT_NAMES)[1:]
        with self.assertRaises(mpv.BridgeRefused):
            self.check(record)

    def test_noeffect_refused_when_the_ported_list_differs(self):
        record = self.record('I-noeffect')
        self.assertEqual(self.check(record).family, 'I-noeffect')
        with mock.patch.object(ported, 'GEN3_NOEFFECT_ITEMS', frozenset(sorted(mpv.NOEFFECT_NAMES)[1:])):
            with self.assertRaises(mpv.BridgeRefused):
                self.check(record)


# ---- The family specification loader (synthetic table) ------------------------------------------------------------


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
        self.assertEqual(table.family_of('move', 'hiddenpowerfire'), 'S14')
        self.assertEqual(table.family_of('move', 'helpinghand'), 'X-doubles-only')
        self.assertEqual(table.families['SG-psywave'].decision, 'X23 owner decision')
        self.assertEqual(table.families['SG-psywave'].candidate_wire_batch, 'W15')
        self.assertEqual(table.families['D05'].branches_ext, ('X',))
        self.assertEqual(table.wire_batches['W04'], 'W04-M05-wire')
        with self.assertRaises(mpv.FamilyTableRefused):
            table.family_of('move', 'tackle')
        self.assertIsNone(mpv.parse_family_table(copy.deepcopy(TABLE)).digest)
        self.assertEqual(mpv.parse_family_table_text(table_bytes().decode('ascii')).digest, table.digest)

    def test_refusals(self):
        cases = {
            'unknown top-level key': changed(TABLE, lambda d: d.update(extra=1)),
            'top-level riders': changed(TABLE, lambda d: d.update(riders=[])),
            'missing note': changed(TABLE, lambda d: d.pop('note')),
            'wrong schema': changed(TABLE, lambda d: d.update(schema='pokezero.proof_families.v1')),
            'simulator commit not the pin': changed(TABLE, lambda d: d['spec'].update(simulator_commit='deadbeef')),
            'unknown top spec key': changed(TABLE, lambda d: d['spec'].update(extra='x')),
            'missing top spec key': changed(TABLE, lambda d: d['spec'].pop('order_rule')),
            'branch codes incomplete': changed(TABLE, lambda d: d['spec']['branch_codes'].pop('H')),
            'extension codes incomplete': changed(TABLE, lambda d: d['spec']['branch_codes_ext'].pop('L')),
            'universe item keys': changed(TABLE, lambda d: d['spec']['universe'].update(item_keys=61)),
            'wire batch name': changed(TABLE, lambda d: d['spec']['wire_batches'].update(W04='W05-M01-wire')),
            'unknown family field': changed(TABLE, lambda d: family_of(d, 'D05').update(forced={})),
            'missing family spec': changed(TABLE, lambda d: family_of(d, 'D05').pop('spec')),
            'unknown family spec key': changed(TABLE, lambda d: family_of(d, 'D05')['spec'].update(riding={})),
            'spec members differ': changed(TABLE, lambda d: family_of(d, 'D05')['spec']['members'].pop('takedown')),
            'key assigned twice': changed(TABLE, lambda d: family_of(d, 'SG-haze')['members'].append(
                mref('move', 'takedown'))),
            'representative not a member': changed(TABLE, lambda d: family_of(d, 'D05')['representatives'].append(
                mref('move', 'tackle'))),
            'mixed kinds': changed(TABLE, lambda d: family_of(d, 'I-leftovers')['members'].append(
                mref('move', 'tackle'))),
            'TODAY with wire batch': changed(TABLE, lambda d: family_of(d, 'D05').update(wire_batch='W04')),
            'WAIT without wire batch': changed(TABLE, lambda d: family_of(d, 'SG-reflect').update(wire_batch=None)),
            'WAIT with an unknown batch': changed(TABLE, lambda d: family_of(d, 'SG-reflect').update(
                wire_batch='W27')),
            'no S': changed(TABLE, lambda d: family_of(d, 'SG-haze').update(branches=['O', 'H'])),
            'no O': changed(TABLE, lambda d: family_of(d, 'SG-haze').update(branches=['S', 'H'])),
            'unknown code': changed(TABLE, lambda d: family_of(d, 'SG-haze').update(branches=['S', 'O', 'X'])),
            'raw no-effect name as a key': changed(TABLE, lambda d: family_of(d, 'I-leftovers')['members'].append(
                mref('item', 'pokeball'))),
            'exception proven': changed(TABLE, lambda d: d['spec']['exceptions'][0].update(proven=True)),
            'cross family to an unknown family': changed(TABLE, lambda d: family_of(d, 'D05')['spec'][
                'cross_family'].append({'family': 'D99', 'obligation': 'x'})),
            'cross family to itself': changed(TABLE, lambda d: family_of(d, 'D05')['spec']['cross_family'].append(
                {'family': 'D05', 'obligation': 'x'})),
            'reproof at an unknown batch': changed(TABLE, lambda d: family_of(d, 'D05')['spec'].update(
                conditional_reproofs=[{'wire_batch': 'W03', 'obligation': 'x'}])),
            'non-representatives without varying': changed(TABLE, lambda d: family_of(d, 'D06')['spec'].pop(
                'varying')),
            'Hidden Power IVs of another type': changed(TABLE, lambda d: family_of(d, 'S14')['spec']['members'][
                'hiddenpowerfire']['iv'].update(spd=30)),
            'Hidden Power without IVs': changed(TABLE, lambda d: family_of(d, 'S14')['spec']['members'][
                'hiddenpowerfire'].pop('iv')),
            'type on a non-Hidden-Power key': changed(TABLE, lambda d: family_of(d, 'SG-haze')['spec']['members'][
                'haze'].update(type='Ice')),
        }
        self.assertIsInstance(mpv.parse_family_table(copy.deepcopy(TABLE)), mpv.FamilyTable)
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises(mpv.FamilyTableRefused):
                mpv.parse_family_table(document)
        with self.assertRaises(mpv.FamilyTableRefused):
            mpv.parse_family_table_text('{"schema": "a", "schema": "b"}')
        with self.assertRaises(mpv.FamilyTableRefused):
            mpv.parse_family_table_bytes(table_bytes().replace(b'test family table', 'café'.encode('utf-8')))

    def test_expected_coverage(self):
        table = mpv.parse_family_table_bytes(table_bytes())
        d05 = mpv.expected_coverage(table, 'D05')
        de = ('move', 'doubleedge')
        self.assertEqual(d05.keys, frozenset({de, ('move', 'takedown')}))
        self.assertEqual(d05.lane_branches, ('S', 'M', 'X'))
        self.assertEqual(d05.ordered_cells, tuple((de, b, o) for b in 'SMX' for o in mpv.USER_ORDERS))
        self.assertEqual(d05.requirements, (('witness:recoil is one third of the damage', 'coverage'),
                                            ('cross_family:A-rockhead:recoil blocked', 'interaction')))
        self.assertEqual(d05.deferred, ('cross_family:SG-reflect:recoil under Reflect',))
        self.assertFalse(d05.holder_family)
        self.assertTrue(d05.mixed_order_required)
        leftovers = mpv.expected_coverage(table, 'I-leftovers')
        self.assertTrue(leftovers.holder_family)
        self.assertEqual(leftovers.subjects, (('item', 'leftovers'),))
        drizzle = mpv.expected_coverage(table, 'A-drizzle')
        self.assertEqual(drizzle.required_pairs, (('S', 'first'),))
        self.assertFalse(drizzle.mixed_order_required)
        self.assertTrue(mpv.expected_coverage(table, 'SG-haze').hidden_per_member)
        self.assertEqual(mpv.branch_requirements(table, 'D05'), ('S', 'M', 'O'))
        for fid in ('SG-reflect', 'SG-psywave', 'X-doubles-only'):
            with self.subTest(fid), self.assertRaises(mpv.FamilyNotProvable):
                mpv.expected_coverage(table, fid)
        with self.assertRaises(mpv.FamilyTableRefused):
            mpv.expected_coverage(table, 'D99')


# ---- The REAL committed family table ------------------------------------------------------------------------------


class RealFamilyTableTests(unittest.TestCase):
    """The committed gpu_engine/proof_families.json, loaded (never copied), and mutated copies of it."""

    def setUp(self):
        self.raw = real_table_bytes()
        self.doc = json.loads(self.raw.decode('ascii'))
        self.table = mpv.parse_family_table_bytes(self.raw)

    def refuses(self, edit, text=None):
        document = changed(self.doc, edit)
        with self.assertRaises(mpv.FamilyTableRefused) as cm:
            mpv.parse_family_table(document)
        if text is not None:
            self.assertIn(text, str(cm.exception))

    def test_committed_table_loads(self):
        table = mpv.load_family_table()
        self.assertEqual(table.digest, sha(self.raw))
        self.assertEqual(set(table.families), set(self.doc['families']))

    def test_assignments_are_the_members_and_the_exception(self):
        expected = {(m['kind'], m['key']): fid for fid, f in self.doc['families'].items() for m in f['members']}
        for exc in self.doc['spec']['exceptions']:
            expected.update({(exc['kind'], key): exc['id'] for key in exc['members']})
        self.assertEqual(dict(self.table.assignments), expected)

    def test_pv2_core_fields_read_the_same(self):
        for fid, f in self.doc['families'].items():
            with self.subTest(fid):
                self.assertEqual(mpv.branch_requirements(self.table, fid), tuple(f['branches']))
                entry = self.table.families[fid]
                self.assertEqual(entry.status, f['status'])
                self.assertEqual(entry.branches_ext, tuple(f['spec'].get('branches_ext', ())))

    def test_every_today_family_yields_expected_coverage(self):
        for fid, entry in self.table.families.items():
            with self.subTest(fid):
                if entry.status == mpv.TODAY:
                    exp = mpv.expected_coverage(self.table, fid)
                    self.assertTrue(exp.ordered_cells)
                    self.assertEqual(set(exp.full_set) | set(exp.cited), set(exp.members))
                else:
                    with self.assertRaises(mpv.FamilyNotProvable):
                        mpv.expected_coverage(self.table, fid)

    # item 1: the top-level and per-family spec objects, strictly
    def test_item1_spec_objects_are_strict(self):
        self.refuses(lambda d: d['spec'].update(unknown='x'), 'family table.spec')
        self.refuses(lambda d: d['spec'].pop('wire_batches'))
        self.refuses(lambda d: d['spec'].pop('noeffect'))
        self.refuses(lambda d: d.pop('spec'))
        self.refuses(lambda d: d.update(riders=[]))
        self.refuses(lambda d: d['families']['D05']['spec'].update(riding={}), "['D05'].spec")
        self.refuses(lambda d: d['families']['D05'].pop('spec'))
        self.refuses(lambda d: d['families']['D05']['spec'].pop('census'))
        self.refuses(lambda d: d['families']['D05']['spec']['members'].pop('takedown'), 'must name exactly')
        self.refuses(lambda d: d['families']['D05']['spec']['members']['takedown'].update(row='VERIFIED_READ'))

    def test_item1_a_projection_without_spec_is_refused(self):
        projection = {'schema': self.doc['schema'], 'note': self.doc['note'],
                      'families': {fid: {k: v for k, v in f.items() if k != 'spec'}
                                   for fid, f in self.doc['families'].items()}}
        with self.assertRaises(mpv.FamilyTableRefused):
            mpv.parse_family_table(projection)

    # item 2: WAIT_OWNER_DECISION never verifies
    def test_item2_owner_decision(self):
        psywave = self.table.families['SG-psywave']
        self.assertEqual(psywave.status, mpv.WAIT_OWNER_DECISION)
        self.assertIsNone(psywave.wire_batch)
        self.assertTrue(psywave.decision)
        with self.assertRaises(mpv.FamilyNotProvable):
            mpv.expected_coverage(self.table, 'SG-psywave')
        self.refuses(lambda d: d['families']['SG-psywave']['spec'].pop('decision'))
        self.refuses(lambda d: d['families']['SG-psywave']['spec'].pop('candidate_wire_batch'))
        self.refuses(lambda d: d['families']['SG-psywave'].update(wire_batch='W15'))
        self.refuses(lambda d: d['families']['SG-psywave']['spec'].update(candidate_wire_batch='W03'))
        self.refuses(lambda d: d['families']['D05']['spec'].update(decision='x'))

    # item 3: extension codes and the order rule
    def test_item3_required_pairs(self):
        d05 = dict.fromkeys(mpv.required_pairs(self.table, 'D05'))
        lane_branches = [b for b in self.doc['families']['D05']['branches'] if b not in 'OH']
        lane_branches += self.doc['families']['D05']['spec'].get('branches_ext', [])
        self.assertEqual(list(d05), [(b, o) for b in lane_branches for o in mpv.USER_ORDERS])
        for fid, f in self.doc['families'].items():
            unreachable = {(e['branch'], e['order']) for e in f['spec'].get('order_unreachable', [])}
            with self.subTest(fid):
                pairs = set(mpv.required_pairs(self.table, fid))
                self.assertFalse(pairs & unreachable)
                for code in f['spec'].get('branches_ext', []):
                    self.assertTrue(any(b == code for b, _ in pairs))

    def test_item3_refusals(self):
        self.refuses(lambda d: d['families']['D05']['spec'].update(branches_ext=['Q']))
        self.refuses(lambda d: d['families']['D05']['spec'].update(branches_ext=['S']))
        self.refuses(lambda d: d['families']['D05']['spec'].update(branches_ext=['X', 'X']))
        self.refuses(lambda d: d['families']['A-drizzle']['spec']['order_unreachable'][0].update(reason=' '),
                     'carries no reason')
        self.refuses(lambda d: d['families']['A-drizzle']['spec']['order_unreachable'].append(
            {'branch': 'S', 'order': 'first', 'reason': 'x'}), 'both orders')
        self.refuses(lambda d: d['families']['A-drizzle']['spec']['order_unreachable'][0].update(branch='H'))
        self.refuses(lambda d: d['families']['A-drizzle']['spec']['order_unreachable'][0].update(branch='K'))
        self.refuses(lambda d: d['families']['A-drizzle']['spec']['order_unreachable'][0].update(order='third'))

    # item 4: no riders
    def test_item4_no_riders(self):
        self.assertTrue(all(not f['riders'] for f in self.doc['families'].values()))
        self.refuses(lambda d: d['families']['D05'].update(riders=[mref('ability', 'rockhead')]), 'no rider')
        self.refuses(lambda d: d['families']['D05']['branches'].append('R'), 'unused')
        self.refuses(lambda d: d['families']['A-static']['spec']['members']['static'].pop('obligations'))
        self.refuses(lambda d: d['families']['A-static']['spec']['members']['static']['obligations'].pop('reveal'))
        self.refuses(lambda d: d['families']['I-leftovers']['spec']['members']['leftovers']['obligations'].update(
            downstream=' '))
        self.refuses(lambda d: d['families']['D05']['spec']['members']['takedown'].update(
            obligations={o: 'x' for o in mpv.OBLIGATIONS}))

    # item 5: the riding basis
    def test_item5_riding_basis(self):
        exp = mpv.expected_coverage(self.table, 'A-atkdouble')
        self.assertIn(('ability', 'purepower'), exp.full_set)
        self.assertEqual(exp.cited, ())
        cited = changed(self.doc, lambda d: d['families']['A-atkdouble']['spec']['members']['purepower'].update(
            basis='REVIEWED_EQUIVALENCE', **CITED))
        exp = mpv.expected_coverage(mpv.parse_family_table(cited), 'A-atkdouble')
        self.assertEqual(exp.full_set, (('ability', 'hugepower'),))
        self.assertEqual(exp.cited, (('ability', 'purepower'),))
        member = lambda d: d['families']['A-atkdouble']['spec']['members']['purepower']  # noqa: E731
        self.refuses(lambda d: member(d).update(basis='DEFINITION_IDENTITY'), "needs its 'equivalence'")
        self.refuses(lambda d: member(d).update(basis='DEFINITION_IDENTITY', **dict(CITED, engine='see the engine')),
                     'not a path:line citation')
        self.refuses(lambda d: member(d).update(basis='DEFINITION_IDENTITY', **dict(CITED, sim='')))
        self.refuses(lambda d: member(d).update(**CITED), 'belong only')
        self.refuses(lambda d: member(d).update(basis='REPRESENTATIVE'), 'disagrees with the representatives')
        self.refuses(lambda d: member(d).update(basis='MAYBE'))

    # item 6: the lane obligation
    def test_item6_lane_obligation(self):
        for fid, entry in self.table.families.items():
            for spec in entry.member_specs.values():
                self.assertEqual(spec.lane, mpv.LANE_OBLIGATION, fid)
        self.refuses(lambda d: d['families']['D05']['spec']['members']['takedown'].update(lane='NUM'), 'NUM+P1+P2')
        self.refuses(lambda d: d['families']['D05']['spec']['members']['takedown'].pop('lane'))

    # item 7: #noeffect and the doubles-only exception
    def test_item7_noeffect_and_exceptions(self):
        self.assertEqual(self.table.family_of('item', '#noeffect'), 'I-noeffect')
        self.assertEqual(self.table.families['I-noeffect'].members, (('item', '#noeffect'),))
        self.assertEqual({key for _, key in self.table.exceptions['X-doubles-only'].members},
                         set(mpv.DOUBLES_ONLY_MOVES))
        for key in mpv.DOUBLES_ONLY_MOVES:
            self.assertEqual(self.table.family_of('move', key), 'X-doubles-only')
            with self.assertRaises(mpv.FamilyNotProvable):
                mpv.expected_coverage(self.table, 'X-doubles-only')
        self.refuses(lambda d: d['spec']['noeffect'].update(names_count=53), 'no-effect names')
        self.refuses(lambda d: d['spec']['noeffect'].update(key='pokeball'))

        def mail_into_noeffect(d):
            del d['families']['I-mail']
            for f in d['families'].values():     # other families name I-mail in cross_family; drop those entries
                if 'cross_family' in f['spec']:
                    f['spec']['cross_family'] = [e for e in f['spec']['cross_family'] if e['family'] != 'I-mail']
            d['families']['I-noeffect']['members'].append(mref('item', 'mail'))
            d['families']['I-noeffect']['spec']['members']['mail'] = member_spec('item', 'mail', 'UNRESOLVED')
            d['families']['I-noeffect']['spec'].update(candidate_equivalence='x', varying=['x'])
        self.refuses(mail_into_noeffect, 'must be the only member')
        self.refuses(lambda d: d['families']['I-leftovers']['members'].append(mref('item', 'pokeball')),
                     'no-effect name')
        exc = lambda d: d['spec']['exceptions'][0]  # noqa: E731
        self.refuses(lambda d: exc(d)['members'].pop('followme'), 'doubles-only')
        self.refuses(lambda d: exc(d).update(proven=True), 'never proven')
        self.refuses(lambda d: exc(d).update(kind='item'))
        self.refuses(lambda d: exc(d).update(status='EXCEPTION'))
        self.refuses(lambda d: exc(d)['members']['followme'].update(singles_behaviour=''))
        self.refuses(lambda d: exc(d).update(id='D05'), 'not unique')
        self.refuses(lambda d: exc(d)['members'].update(splash={'singles_behaviour': 'x'}), 'already assigned')

    def test_universe_states_the_registry(self):
        self.refuses(lambda d: d['spec']['universe'].update(items=60))
        self.refuses(lambda d: d['spec']['universe'].update(shared_noeffect_key='noeffect'))
        self.refuses(lambda d: d['spec']['universe'].update(move_keys=354))


class RealFamilyRecordTests(_RealTree):
    """Records built for real families of the committed table, in a tree that holds its exact bytes."""

    def test_real_records_pass(self):
        for family in ('D05', 'I-leftovers', 'A-drizzle', 'A-atkdouble'):
            with self.subTest(family):
                verified = self.check(self.record(family))
                self.assertEqual(verified.family, family)

    def test_real_receipt(self):
        receipt, mpath, msha = self.stage(self.record('A-atkdouble'))
        for key in ('hugepower', 'purepower'):
            self.assertIs(self.verify('ability', key, receipt, mpath, msha), True)

    def test_real_unresolved_member_needs_its_cells(self):
        record = self.record('A-atkdouble')
        lane = lane_index(record, 'purepower', 'S', 'second', 'holder')
        record['scenarios'][0]['lanes'][lane]['user_order'] = 'first'
        self.assertNotProven(record, 'public', 'purepower/S/second', 'THIN')

    def test_real_extension_cell(self):
        record = self.record('D05')
        lane = lane_index(record, 'submission', 'X', 'second')
        record['scenarios'][0]['lanes'][lane]['user_order'] = 'first'
        self.assertNotProven(record, 'state', 'submission/X/second', 'THIN')

    def test_real_unreachable_order_is_never_declared(self):
        record = self.record('A-drizzle')
        record['scenarios'][0]['lanes'][0]['user_order'] = 'second'
        with self.assertRaises(mpv.MalformedRecord):
            self.check(record)

    def test_real_cross_family_requirement(self):
        exp = mpv.expected_coverage(mpv.parse_family_table_bytes(self.raw), 'D05')
        self.assertIn(('cross_family:A-rockhead:recoil blocked', 'interaction'), exp.requirements)
        record = self.record('D05')
        record['numerical']['requirements'] = [r for r in record['numerical']['requirements']
                                               if not r['name'].startswith('cross_family:')]
        self.assertNotProven(record, 'state', 'cross_family:A-rockhead', 'THIN')

    def test_real_waiting_and_owner_decision_families(self):
        for family in ('SG-psywave', 'I-noeffect', 'X-doubles-only'):
            record = self.record('D05')
            record['family'] = family
            with self.subTest(family), self.assertRaises(mpv.FamilyNotProvable):
                self.check(record)

    def test_real_holder_member_obligations(self):
        record = self.record('I-leftovers')
        key_entry(record, 'leftovers')['obligations'] = None
        with self.assertRaises(mpv.ObligationEvidenceRefused):
            self.check(record)


class ImportRuleTests(unittest.TestCase):
    def test_module_imports_stdlib_and_mechanics_pin_only(self):
        source = Path(mpv.__file__).read_text(encoding='utf-8')
        allowed = {'__future__', 'hashlib', 'importlib', 'json', 'pathlib', 're', 'types', 'typing'}
        seen = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    seen.add(alias.name.split('.')[0])
                    self.assertIn(alias.name.split('.')[0], allowed)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    self.assertEqual((node.level, node.module), (1, 'mechanics_pin'))
                else:
                    seen.add(node.module.split('.')[0])
                    self.assertIn(node.module.split('.')[0], allowed)
        self.assertIn('hashlib', seen)


if __name__ == '__main__':
    unittest.main()
