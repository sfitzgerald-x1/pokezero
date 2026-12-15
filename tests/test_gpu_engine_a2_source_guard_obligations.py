"""Tests for the independent allowlist-to-evidence obligation checker (L5 / F6)."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpu_engine import a2_source_guard_obligations as O

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / 'gpu_engine' / 'a2_source_guard_branch_spec.json'


@dataclass(frozen=True)
class UnitIdentity:
    """Matches F1's approved UnitIdentity contract."""
    role: str
    branch: str
    context: str
    assignment: tuple[tuple[str, str, str | None], ...]

    @property
    def template(self) -> str:
        return O.template_of(self.branch, self.context)


@dataclass(frozen=True)
class ComparisonReceipt:
    """Matches F1's approved ComparisonReceipt contract."""
    unit: UnitIdentity
    job_sha256: str
    recording_sha256: str
    attempts: int
    seed: tuple[int, int, int, int]
    worker_receipt: str
    observed: tuple[tuple[tuple[int, str, str, str], tuple[str, int, bool]], ...]
    semantic_witness: str | None = None
    predicates: tuple[str, ...] | None = None


def _sig(
    kind: str,
    token: str,
    *,
    facts: dict[str, Any] | None = None,
    handlers: list[str] | None = None,
    calls: list[str] | None = None,
    dependency_calls: list[str] | None = None,
    unresolved: list[str] | None = None,
    dynamic_calls: list[str] | None = None,
    classes: list[str] | None = None,
) -> dict[str, Any]:
    sig: dict[str, Any] = {
        'kind': kind,
        'id': token,
        'facts': facts or {},
        'handlers': list(handlers or ()),
        'calls': list(calls or ()),
        'direct_dependencies': {},
        'dependency_calls': list(dependency_calls or ()),
        'dependencies': {},
        'unresolved': list(unresolved or ()),
        'dynamic_calls': list(dynamic_calls or ()),
    }
    sig['sha256'] = hashlib.sha256(
        json.dumps(sig, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()
    if classes is not None:
        sig['classes'] = list(classes)
    return sig


def _receipt(
    role: str,
    branch: str,
    context: str,
    assignment: tuple[tuple[str, str, str | None], ...] = (),
    *,
    job_sha: str | None = None,
    rec_sha: str | None = None,
    observed_count: int = 2,
    semantic_witness: str | None = None,
    predicates: tuple[str, ...] | None = None,
) -> ComparisonReceipt:
    unit = UnitIdentity(role=role, branch=branch, context=context, assignment=assignment)
    tag = f'{role}|{branch}|{context}|{assignment}'
    jsha = job_sha or hashlib.sha256(('job:' + tag).encode()).hexdigest()
    rsha = rec_sha or hashlib.sha256(('rec:' + tag).encode()).hexdigest()
    obs = tuple(
        ((0, 'own_moves' if i % 2 == 0 else 'wire', 'p1', f'move{i}'), (f'move{i}', 10, True))
        for i in range(observed_count)
    )
    return ComparisonReceipt(
        unit=unit,
        job_sha256=jsha,
        recording_sha256=rsha,
        attempts=1,
        seed=(1, 2, 3, 4),
        worker_receipt='w' * 64,
        observed=obs,
        semantic_witness=semantic_witness,
        predicates=predicates,
    )


def _inert_ob(entry_sig: str, carrier_vids: list[str], *, reason: str = 'audited inert: no PP effect') -> dict[str, Any]:
    return {
        'kind': 'inert',
        'reason': reason,
        'signature_sha256': entry_sig,
        'carrier_census': {
            'carrier_count': len(carrier_vids),
            'carrier_variant_ids_sha256': O.carrier_variant_ids_sha256(carrier_vids),
        },
    }


def _build_fixture(
    *,
    tackle_obligations: list[dict[str, Any]] | None = None,
    tackle_corrupt_classes: list[str] | None = None,
    include_primary_freeze_move: bool = False,
) -> tuple[dict, dict, dict, dict]:
    """Build a small, realistic synthetic census + allowlist + registration + spec."""
    spec = json.loads(SPEC_PATH.read_text())

    rows = [
        {
            'variant_id': 'suicune-1-variant-1',
            'species': 'Suicune',
            'index': 1,
            'ability': 'pressure',
            'item': 'leftovers',
            'types': ['Water'],
            'moves': ['tackle', 'agility', 'sleeptalk', 'hiddenpowerfire'],
        },
        {
            'variant_id': 'rhydon-1-variant-1',
            'species': 'Rhydon',
            'index': 1,
            'ability': 'rockhead',
            'item': 'lumberry',
            'types': ['Ground', 'Rock'],
            'moves': ['doubleedge', 'tackle'],
        },
        {
            'variant_id': 'tauros-1-variant-1',
            'species': 'Tauros',
            'index': 1,
            'ability': 'blaze',
            'item': 'leftovers',
            'types': ['Normal'],
            'moves': ['doubleedge', 'bodyslam'],
        },
        {
            'variant_id': 'magcargo-1-variant-1',
            'species': 'Magcargo',
            'index': 1,
            'ability': 'magmaarmor',
            'item': 'leftovers',
            'types': ['Fire', 'Rock'],
            'moves': ['tackle'],
        },
        {
            'variant_id': 'weezing-1-variant-1',
            'species': 'Weezing',
            'index': 1,
            'ability': 'levitate',
            'item': 'leftovers',
            'types': ['Poison'],
            'moves': ['tackle'],
        },
    ]
    if include_primary_freeze_move:
        rows[3]['moves'] = ['tackle', 'freezemove']

    sigs_moves = {
        'tackle': _sig('move', 'tackle', facts={'target': 'normal', 'flags': {}, 'pp': 35}, classes=tackle_corrupt_classes),
        'agility': _sig('move', 'agility', facts={'target': 'self', 'flags': {}, 'pp': 30}),
        'hiddenpowerfire': _sig('move', 'hiddenpowerfire', facts={'target': 'normal', 'flags': {}, 'pp': 15}),
        'doubleedge': _sig('move', 'doubleedge', facts={'target': 'normal', 'flags': {}, 'pp': 15, 'recoil': [33, 100]}),
        'bodyslam': _sig('move', 'bodyslam', facts={'target': 'normal', 'flags': {}, 'pp': 15}),
        'sleeptalk': _sig(
            'move',
            'sleeptalk',
            facts={'target': 'self', 'flags': {'nosleeptalk': 1}, 'pp': 10},
            calls=['use_move', 'random_move'],
            dynamic_calls=['useMove(move)'],
        ),
        'struggle': _sig('move', 'struggle', facts={'target': 'randomNormal', 'flags': {}, 'pp': 1}),
    }
    if include_primary_freeze_move:
        sigs_moves['freezemove'] = _sig('move', 'freezemove', facts={'target': 'normal', 'flags': {}, 'pp': 10})

    sigs_abilities = {
        'pressure': _sig('ability', 'pressure', calls=['deduct_pp_event']),
        'rockhead': _sig('ability', 'rockhead'),
        'blaze': _sig('ability', 'blaze', handlers=['onBasePower']),
        'magmaarmor': _sig('ability', 'magmaarmor'),
        'levitate': _sig('ability', 'levitate'),
    }
    sigs_items = {
        'leftovers': _sig('item', 'leftovers', handlers=['onResidual']),
        'lumberry': _sig('item', 'lumberry', handlers=['onEat'], dependency_calls=['lock_move', 'random_move']),
    }

    def count_carriers(kind: str, tok: str) -> int:
        if kind == 'move':
            return sum(1 for r in rows if tok in r['moves'])
        if kind == 'ability':
            return sum(1 for r in rows if r['ability'] == tok)
        return sum(1 for r in rows if r['item'] == tok)

    inventory = {
        m: {'target': sigs_moves[m]['facts'].get('target'), 'flags': list((sigs_moves[m]['facts'].get('flags') or {}).keys()), 'primary': {}, 'secondaries': []}
        for m in sigs_moves
    }
    if include_primary_freeze_move:
        inventory['freezemove']['primary'] = {'status': 'frz'}

    census: dict[str, Any] = {
        'rows': rows,
        'inventory': inventory,
        'tokens': {
            'moves': {m: {'rows': count_carriers('move', m), 'signature': s} for m, s in sigs_moves.items()},
            'abilities': {a: {'rows': count_carriers('ability', a), 'signature': s} for a, s in sigs_abilities.items()},
            'items': {i: {'rows': count_carriers('item', i), 'signature': s} for i, s in sigs_items.items()},
        },
    }
    census['identity'] = {'sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}

    entries = [
        {
            'kind': 'move',
            'id': 'tackle',
            'signature_sha256': sigs_moves['tackle']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['MOVE_COST_TARGET'],
            'obligations': tackle_obligations if tackle_obligations is not None else [
                {'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
        },
        {
            'kind': 'move',
            'id': 'agility',
            'signature_sha256': sigs_moves['agility']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['MOVE_COST_SELF'],
            'obligations': [
                {'kind': 'slot', 'branches': ['MOVE_COST_SELF'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
        },
        {
            'kind': 'move',
            'id': 'hiddenpowerfire',
            'signature_sha256': sigs_moves['hiddenpowerfire']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['MOVE_COST_HIDDENPOWER'],
            'obligations': [
                {'kind': 'slot', 'branches': ['MOVE_COST_HIDDENPOWER'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
        },
        {
            'kind': 'move',
            'id': 'doubleedge',
            'signature_sha256': sigs_moves['doubleedge']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['MOVE_COST_TARGET', 'INTERRUPT_RECOIL'],
            'obligations': [
                {'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
                {'kind': 'slot', 'branches': ['INTERRUPT_RECOIL'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
        },
        {
            'kind': 'move',
            'id': 'bodyslam',
            'signature_sha256': sigs_moves['bodyslam']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['MOVE_COST_TARGET', 'FAILED_BEFORE_PAYMENT'],
            'obligations': [
                {'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
                {'kind': 'fixed', 'template': 'FAILED_BEFORE_PAYMENT', 'context': 'pressure', 'semantic_witness': 'FAILED_BEFORE_PAYMENT_PRESSURE'},
                {'kind': 'fixed', 'template': 'FAILED_BEFORE_PAYMENT', 'context': 'plain', 'semantic_witness': 'FAILED_BEFORE_PAYMENT_PLAIN'},
            ],
        },
        {
            'kind': 'move',
            'id': 'sleeptalk',
            'signature_sha256': sigs_moves['sleeptalk']['sha256'],
            'verdict': 'SUPPORTED',
            'dependencies_audited': True,
            'branches': ['CALLER_SLEEPTALK_FOE_CALL', 'CALLER_SLEEPTALK_NONFOE_CALL', 'CALLER_SLEEPTALK_ZERO_PP', 'PAID_BUT_FAILED'],
            'obligations': [
                {'kind': 'slot', 'branches': ['CALLER_SLEEPTALK_FOE_CALL', 'CALLER_SLEEPTALK_NONFOE_CALL', 'CALLER_SLEEPTALK_ZERO_PP'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
                {'kind': 'fixed', 'template': 'PAID_BUT_FAILED', 'context': 'pressure', 'semantic_witness': 'PAID_BUT_FAILED_PRESSURE'},
                {'kind': 'fixed', 'template': 'PAID_BUT_FAILED', 'context': 'plain', 'semantic_witness': 'PAID_BUT_FAILED_PLAIN'},
            ],
        },
        {
            'kind': 'move',
            'id': 'struggle',
            'signature_sha256': sigs_moves['struggle']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['STRUGGLE'],
            'obligations': [
                {'kind': 'fixed', 'template': 'STRUGGLE', 'context': 'pressure', 'semantic_witness': 'STRUGGLE_PRESSURE'},
                {'kind': 'fixed', 'template': 'STRUGGLE', 'context': 'plain', 'semantic_witness': 'STRUGGLE_PLAIN'},
            ],
        },
        {
            'kind': 'ability',
            'id': 'pressure',
            'signature_sha256': sigs_abilities['pressure']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['PRESSURE_FOE_HOLDER', 'PRESSURE_FOE_NONHOLDER', 'ACQUIRED_PRESSURE_LOSS_TRANSFORM'],
            'obligations': [
                {
                    'kind': 'holder',
                    'branches': ['PRESSURE_FOE_HOLDER'],
                    'contexts': ['-'],
                    'role': 'FOE',
                    'mechanism': 'active foe Pressure adds +1 PP surcharge to foe-targeted moves',
                    'representative': None,
                },
                {
                    'kind': 'fixed',
                    'template': 'PRESSURE_FOE_NONHOLDER',
                    'context': '-',
                    'semantic_witness': 'PRESSURE_FOE_NONHOLDER',
                },
                {'kind': 'closed', 'closure': 'ACQUIRED_PRESSURE_LOSS_TRANSFORM'},
            ],
        },
        {
            'kind': 'ability',
            'id': 'rockhead',
            'signature_sha256': sigs_abilities['rockhead']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': [],
            'obligations': [_inert_ob(sigs_abilities['rockhead']['sha256'], ['rhydon-1-variant-1'])],
        },
        {
            'kind': 'ability',
            'id': 'blaze',
            'signature_sha256': sigs_abilities['blaze']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': [],
            'obligations': [_inert_ob(sigs_abilities['blaze']['sha256'], ['tauros-1-variant-1'])],
        },
        {
            'kind': 'ability',
            'id': 'magmaarmor',
            'signature_sha256': sigs_abilities['magmaarmor']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': [],
            'obligations': [{'kind': 'closed', 'closure': 'PAID_BUT_FAILED/MAGMAARMOR'}],
        },
        {
            'kind': 'ability',
            'id': 'levitate',
            'signature_sha256': sigs_abilities['levitate']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': [],
            'obligations': [
                {'kind': 'fixed', 'template': 'PAID_BUT_FAILED/LEVITATE', 'context': 'levitate', 'semantic_witness': 'PAID_BUT_FAILED_LEVITATE'},
            ],
        },
        {
            'kind': 'item',
            'id': 'leftovers',
            'signature_sha256': sigs_items['leftovers']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': [],
            'obligations': [_inert_ob(
                sigs_items['leftovers']['sha256'],
                ['suicune-1-variant-1', 'tauros-1-variant-1', 'magcargo-1-variant-1', 'weezing-1-variant-1'],
            )],
        },
        {
            'kind': 'item',
            'id': 'lumberry',
            'signature_sha256': sigs_items['lumberry']['sha256'],
            'verdict': 'SUPPORTED',
            'dependencies_audited': True,
            'branches': [],
            'obligations': [_inert_ob(
                sigs_items['lumberry']['sha256'],
                ['rhydon-1-variant-1'],
                reason='audited: confusion condition references lockedmove volatile, no PP effect on Lum Berry',
            )],
        },
    ]
    if include_primary_freeze_move:
        entries.append({
            'kind': 'move',
            'id': 'freezemove',
            'signature_sha256': sigs_moves['freezemove']['sha256'],
            'verdict': 'SUPPORTED',
            'branches': ['MOVE_COST_TARGET'],
            'obligations': [
                {'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
        })

    allowlist = {'schema': 'pokezero.a2.source_guard_allowlist.v1', 'entries': entries}
    registration = {
        'schema': 'pokezero.a2.source_guard_registration.v1',
        'census_identity_sha256': census['identity']['sha256'],
        'absent': {
            'ACQUIRED_PRESSURE_LOSS_TRANSFORM': {'fillers': 0, 'contexts': ['-']},
            'PAID_BUT_FAILED/MAGMAARMOR': {'fillers': 0, 'ability_rows': 1, 'blocked_primary_moves': [], 'contexts': ['magmaarmor']},
        },
    }
    return census, spec, allowlist, registration


def _receipts_and_impossible_for_inventory(inv: dict) -> tuple[list[ComparisonReceipt], list[dict], set[str]]:
    receipts: list[ComparisonReceipt] = []
    impossible: list[dict] = []
    witnesses: set[str] = set()
    seen_units: set[tuple] = set()
    seen_imp: set[tuple] = set()
    for ob in inv['expected_units']:
        assignment = tuple(tuple(t) for t in ob['assignment'])
        if ob.get('expected_impossible') is not None:
            imp = ob['expected_impossible']
            k = (ob['branch'], ob['context'], assignment)
            if k not in seen_imp:
                seen_imp.add(k)
                impossible.append({'key': k, 'assignments': [k], 'rule': imp['rule'], 'row_ids': imp['row_ids']})
            continue
        ukey = ('population', ob['branch'], ob['context'], assignment)
        if ukey not in seen_units:
            seen_units.add(ukey)
            sw = ob.get('semantic_witness') or O.template_of(ob['branch'], ob['context'])
            preds = tuple(ob.get('predicates') or ()) or None
            receipts.append(_receipt('population', ob['branch'], ob['context'], assignment, semantic_witness=sw, predicates=preds))
        if ob['obligation_kind'] == 'fixed':
            witnesses.add(ob['semantic_witness'])
    return receipts, impossible, witnesses


class IndependenceTest(unittest.TestCase):
    def test_module_is_stdlib_only_and_independent(self) -> None:
        source = (REPO_ROOT / 'gpu_engine' / 'a2_source_guard_obligations.py').read_text()
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
        forbidden = {
            'gpu_engine', 'pokezero', 'jax', 'torch', 'numpy',
            'a2_source_guard', 'a2_source_guard_branches', 'a2_source_guard_scripts', 'a2_source_guard_run',
        }
        self.assertEqual(imported & forbidden, set())
        self.assertTrue(imported <= set(sys.stdlib_module_names))


class SchemaValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.census, self.spec, self.allowlist, self.registration = _build_fixture()

    def test_valid_fixture_passes_validation(self) -> None:
        res = O.validate_allowlist_obligations(self.allowlist, self.spec, census=self.census)
        self.assertTrue(res['valid'], res)
        self.assertEqual(res['refusals'], [])

    def test_missing_obligations_refuses(self) -> None:
        entry = dict(self.allowlist['entries'][0])
        entry.pop('obligations')
        refusals, _ = O.validate_entry_obligations(entry, self.spec, census=self.census)
        self.assertIn('REFUSE_ALLOWLIST_OBLIGATIONS_MISSING', refusals)

    def test_empty_obligations_without_audit_refuses(self) -> None:
        entry = dict(self.allowlist['entries'][8], obligations=[])  # rockhead
        refusals, _ = O.validate_entry_obligations(entry, self.spec, census=self.census)
        self.assertIn('REFUSE_ALLOWLIST_OBLIGATIONS_EMPTY', refusals)

    def test_unknown_kind_branch_context_closure_role_refuse(self) -> None:
        base = dict(self.allowlist['entries'][0])
        # Unknown kind
        refusals, _ = O.validate_entry_obligations(dict(base, obligations=[{'kind': 'wildcard'}]), self.spec)
        self.assertIn('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', refusals)
        # Unknown branch
        refusals, _ = O.validate_entry_obligations(
            dict(base, obligations=[{'kind': 'slot', 'branches': ['NO_SUCH_BRANCH'], 'contexts': ['plain'], 'role': 'OURS'}]),
            self.spec,
        )
        self.assertIn('REFUSE_UNKNOWN_BRANCH', refusals)
        # Unknown context
        refusals, _ = O.validate_entry_obligations(
            dict(base, obligations=[{'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['bogus'], 'role': 'OURS'}]),
            self.spec,
        )
        self.assertIn('REFUSE_UNKNOWN_CONTEXT', refusals)
        # Unknown closure
        refusals, _ = O.validate_entry_obligations(
            dict(base, obligations=[{'kind': 'closed', 'closure': 'NO_SUCH_CLOSURE'}]),
            self.spec,
        )
        self.assertIn('REFUSE_UNKNOWN_CLOSURE', refusals)
        # Benched role on holder
        pressure_entry = next(e for e in self.allowlist['entries'] if e['id'] == 'pressure')
        refusals, _ = O.validate_entry_obligations(
            dict(pressure_entry, obligations=[{
                'kind': 'holder',
                'branches': ['PRESSURE_FOE_HOLDER'],
                'contexts': ['-'],
                'role': 'BENCH',
                'mechanism': 'benched pressure',
                'representative': None,
            }]),
            self.spec,
        )
        self.assertIn('REFUSE_UNKNOWN_ROLE', refusals)
        # Active role that does NOT bind the token (N70 note a): FOE on TRACE_PRESSURE binds trace, not pressure
        refusals, _ = O.validate_entry_obligations(
            dict(pressure_entry, obligations=[{
                'kind': 'holder',
                'branches': ['TRACE_PRESSURE'],
                'contexts': ['-'],
                'role': 'FOE',
                'mechanism': 'wrong active role',
                'representative': None,
            }]),
            self.spec,
        )
        self.assertIn('REFUSE_UNKNOWN_ROLE', refusals)

    def test_unsupported_representative_exemptions_refuse(self) -> None:
        pressure_entry = next(e for e in self.allowlist['entries'] if e['id'] == 'pressure')
        # Pressure holder branch MUST stay exhaustive
        refusals, _ = O.validate_entry_obligations(
            dict(pressure_entry, obligations=[{
                'kind': 'holder',
                'branches': ['PRESSURE_FOE_HOLDER'],
                'contexts': ['-'],
                'role': 'FOE',
                'mechanism': 'active foe Pressure',
                'representative': {'class': 'all pressure', 'reason': 'same', 'selection': 'first_variant_id'},
            }]),
            self.spec,
        )
        self.assertIn('REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED', refusals)
        # Invalid selection rule
        rough_sig = _sig('ability', 'roughskin')
        rough_entry = {
            'kind': 'ability',
            'id': 'roughskin',
            'signature_sha256': rough_sig['sha256'],
            'verdict': 'SUPPORTED',
            'obligations': [{
                'kind': 'holder',
                'branches': ['INTERRUPT_CONTACT'],
                'contexts': ['-'],
                'role': 'FOE',
                'mechanism': 'contact recoil',
                'representative': {'class': 'roughskin', 'reason': 'same', 'selection': 'any_reached'},
            }],
        }
        refusals, _ = O.validate_entry_obligations(rough_entry, self.spec)
        self.assertIn('REFUSE_ALLOWLIST_REPRESENTATIVE_UNSUPPORTED', refusals)

    def test_unresolved_dependencies_without_audit_refuse(self) -> None:
        st_entry = dict(next(e for e in self.allowlist['entries'] if e['id'] == 'sleeptalk'))
        st_entry.pop('dependencies_audited')
        refusals, _ = O.validate_entry_obligations(st_entry, self.spec, census=self.census)
        self.assertIn('REFUSE_UNRESOLVED_DEPENDENCY', refusals)

    def test_inert_entry_without_audit_refuses(self) -> None:
        blaze = dict(next(e for e in self.allowlist['entries'] if e['id'] == 'blaze'))
        # Empty reason
        bad_reason = dict(blaze['obligations'][0], reason='   ')
        refusals, _ = O.validate_entry_obligations(dict(blaze, obligations=[bad_reason]), self.spec, census=self.census)
        self.assertIn('REFUSE_ALLOWLIST_INERT_UNAUDITED', refusals)
        # Wrong signature sha256
        bad_sig = dict(blaze['obligations'][0], signature_sha256='0' * 64)
        refusals, _ = O.validate_entry_obligations(dict(blaze, obligations=[bad_sig]), self.spec, census=self.census)
        self.assertIn('REFUSE_ALLOWLIST_INERT_UNAUDITED', refusals)
        # Wrong carrier census count / hash
        bad_cc = dict(blaze['obligations'][0], carrier_census={'carrier_count': 99, 'carrier_variant_ids_sha256': 'a' * 64})
        refusals, _ = O.validate_entry_obligations(dict(blaze, obligations=[bad_cc]), self.spec, census=self.census)
        self.assertIn('REFUSE_ALLOWLIST_INERT_UNAUDITED', refusals)
        # Inert on a move is forbidden
        tackle = dict(self.allowlist['entries'][0])
        refusals, _ = O.validate_entry_obligations(
            dict(tackle, obligations=[_inert_ob(tackle['signature_sha256'], ['suicune-1-variant-1'])]),
            self.spec,
            census=self.census,
        )
        self.assertIn('REFUSE_ALLOWLIST_INERT_UNAUDITED', refusals)
        # Inert on a token with own PP-sensitive calls (pressure) is forbidden
        pressure = dict(next(e for e in self.allowlist['entries'] if e['id'] == 'pressure'))
        refusals, _ = O.validate_entry_obligations(
            dict(pressure, obligations=[_inert_ob(pressure['signature_sha256'], ['suicune-1-variant-1'])]),
            self.spec,
            census=self.census,
        )
        self.assertIn('REFUSE_ALLOWLIST_INERT_UNAUDITED', refusals)
        # Inert on lumberry (dependency_calls has lock_move) refuses without dependencies_audited=true
        lum = dict(next(e for e in self.allowlist['entries'] if e['id'] == 'lumberry'))
        lum.pop('dependencies_audited')
        refusals, _ = O.validate_entry_obligations(lum, self.spec, census=self.census)
        self.assertIn('REFUSE_ALLOWLIST_INERT_UNAUDITED', refusals)
        # Mixing inert with fixed is forbidden
        refusals, _ = O.validate_entry_obligations(
            dict(blaze, obligations=[
                blaze['obligations'][0],
                {'kind': 'fixed', 'template': 'FORCE_SWITCH', 'context': '-', 'semantic_witness': 'FORCE_SWITCH'},
            ]),
            self.spec,
            census=self.census,
        )
        self.assertIn('REFUSE_ALLOWLIST_OBLIGATIONS_SCHEMA', refusals)

    def test_fixed_wrong_witness_in_schema_refuses(self) -> None:
        lev = dict(next(e for e in self.allowlist['entries'] if e['id'] == 'levitate'))
        bad_fixed = {
            'kind': 'fixed',
            'template': 'PAID_BUT_FAILED/LEVITATE',
            'context': 'levitate',
            'semantic_witness': 'PAID_BUT_FAILED_VOLTABSORB',
        }
        refusals, _ = O.validate_entry_obligations(dict(lev, obligations=[bad_fixed]), self.spec)
        self.assertIn('REFUSE_ALLOWLIST_FIXED_WITNESS', refusals)


class ObligationDischargeTest(unittest.TestCase):
    def test_full_happy_path_discharges_cleanly(self) -> None:
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        by_token = {(e['kind'], e['id']): e.get('branches', []) for e in allowlist['entries']}
        report = O.check_obligation_discharge(
            inv,
            receipts,
            impossible=impossible,
            verified_witnesses=witnesses,
            by_token=by_token,
        )
        self.assertEqual(report['refusals'], [], report)
        self.assertEqual(report['missing'], [])
        self.assertGreater(report['counts']['discharged'], 0)
        self.assertEqual(report['counts']['impossible'], 2)  # rhydon Rock Head on INTERRUPT_RECOIL pressure+plain
        self.assertEqual(report['counts']['closed'], 2)      # ACQUIRED_PRESSURE_LOSS_TRANSFORM + MAGMAARMOR
        self.assertEqual(report['counts']['inert'], 4)       # rockhead, blaze, leftovers, lumberry

    def test_counterexample_ordinary_move_assigned_only_to_move_cost_self_refuses(self) -> None:
        """Reviewer's smallest counterexample: ordinary target move assigned only to MOVE_COST_SELF."""
        census, spec, allowlist, registration = _build_fixture(
            tackle_obligations=[
                {'kind': 'slot', 'branches': ['MOVE_COST_SELF'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
        )
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        report = O.check_obligation_discharge(inv, receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_tackle', report['refusals'])
        self.assertTrue(any(m['token'] == 'tackle' for m in report['missing']))
        # Raw-fact exclusions must be recorded explicitly.
        tackle_exclusions = [x for x in report['excluded_raw_facts'] if x['token'] == 'tackle']
        self.assertEqual(len(tackle_exclusions), 4)  # all 4 tackle carriers recorded
        self.assertTrue(any("pressure_class='target' != 'none(self)'" in r for x in tackle_exclusions for r in x['reasons']))

    def test_f5_corrupt_production_classes_cannot_hide_missing_move(self) -> None:
        """Production signature['classes'] corruption must NOT drop obligations in the independent checker."""
        census, spec, allowlist, registration = _build_fixture(
            tackle_corrupt_classes=['pressure:target', 'request:locked'],
        )
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        # Drop all tackle receipts as a corrupted production enumerator would.
        receipts_without_tackle = [
            r for r in receipts
            if not (r.unit.branch == 'MOVE_COST_TARGET' and any(m == 'tackle' for _, _, m in r.unit.assignment))
        ]
        report = O.check_obligation_discharge(
            inv,
            receipts_without_tackle,
            impossible=impossible,
            verified_witnesses=witnesses,
        )
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_tackle', report['refusals'])

    def test_benched_holder_does_not_discharge(self) -> None:
        """A Pressure holder only on a bench (or in another branch/role) never discharges PRESSURE_FOE_HOLDER."""
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        # Remove the active FOE Pressure holder receipt; replace with a receipt where suicune is only on bench.
        filtered = [r for r in receipts if r.unit.branch != 'PRESSURE_FOE_HOLDER']
        benched_receipt = {
            'unit': ('population', 'PRESSURE_FOE_HOLDER', '-', (('FOE', 'tauros-1-variant-1', None),)),
            'bench': ['suicune-1-variant-1'],
            'job_sha256': 'a' * 64,
            'recording_sha256': 'b' * 64,
            'observed': [(('0', 'own_moves', 'p1', 'tackle'), ('tackle', 34, True))],
            'verified': True,
        }
        filtered.append(benched_receipt)
        report = O.check_obligation_discharge(inv, filtered, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_pressure', report['refusals'])
        self.assertTrue(any(m['token'] == 'pressure' for m in report['missing']))

    def test_fixed_template_with_wrong_witness_refuses(self) -> None:
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)

        # Case 1: receipt carries wrong semantic_witness
        wrong_witness_receipts = [
            _receipt(
                'population',
                r.unit.branch,
                r.unit.context,
                r.unit.assignment,
                semantic_witness='PAID_BUT_FAILED_PLAIN',
            ) if r.unit.branch == 'PAID_BUT_FAILED/LEVITATE' else r
            for r in receipts
        ]
        report1 = O.check_obligation_discharge(inv, wrong_witness_receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_levitate', report1['refusals'])

        # Case 2: witness drifted (removed from verified_witnesses)
        report2 = O.check_obligation_discharge(
            inv,
            receipts,
            impossible=impossible,
            verified_witnesses=witnesses - {'PAID_BUT_FAILED_LEVITATE'},
        )
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_levitate', report2['refusals'])

        # Case 3: only a role='witness' receipt exists (no role='population' receipt)
        witness_only_receipts = [
            _receipt(
                'witness',
                r.unit.branch,
                r.unit.context,
                r.unit.assignment,
                semantic_witness='PAID_BUT_FAILED_LEVITATE',
            ) if r.unit.branch == 'PAID_BUT_FAILED/LEVITATE' else r
            for r in receipts
        ]
        report3 = O.check_obligation_discharge(inv, witness_only_receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_levitate', report3['refusals'])

    def test_representative_selection_and_no_fallback(self) -> None:
        """Pre-execution census-order selection; no fallback to another carrier when selected rep is missing."""
        spec = json.loads(SPEC_PATH.read_text())
        rough_sig = _sig('ability', 'roughskin', handlers=['onDamagingHit'])
        tackle_sig = _sig('move', 'tackle', facts={'target': 'normal', 'flags': {}, 'pp': 35})
        # Deliberately put sharpedo-z BEFORE sharpedo-a in census row order (N70 note b).
        rows = [
            {'variant_id': 'sharpedo-z-variant-2', 'species': 'Sharpedo', 'index': 2, 'ability': 'roughskin', 'item': '', 'types': ['Water', 'Dark'], 'moves': ['tackle']},
            {'variant_id': 'sharpedo-a-variant-1', 'species': 'Sharpedo', 'index': 1, 'ability': 'roughskin', 'item': '', 'types': ['Water', 'Dark'], 'moves': ['tackle']},
        ]
        census = {
            'rows': rows,
            'tokens': {
                'moves': {'tackle': {'rows': 2, 'signature': tackle_sig}},
                'abilities': {'roughskin': {'rows': 2, 'signature': rough_sig}},
                'items': {},
            },
        }
        allowlist = {
            'schema': 'pokezero.a2.source_guard_allowlist.v1',
            'entries': [
                {
                    'kind': 'move',
                    'id': 'tackle',
                    'signature_sha256': tackle_sig['sha256'],
                    'verdict': 'SUPPORTED',
                    'obligations': [{'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'}],
                },
                {
                    'kind': 'ability',
                    'id': 'roughskin',
                    'signature_sha256': rough_sig['sha256'],
                    'verdict': 'SUPPORTED',
                    'obligations': [{
                        'kind': 'holder',
                        'branches': ['INTERRUPT_CONTACT'],
                        'contexts': ['-'],
                        'role': 'FOE',
                        'mechanism': 'contact recoil KO after attacker pays PP',
                        'representative': {
                            'class': 'roughskin_contact_holders',
                            'reason': 'Rough Skin contact recoil damage is species-independent for own PP tracking',
                            'selection': 'first_variant_id',
                        },
                    }],
                },
            ],
        }
        inv = O.derive_obligation_inventory(census, spec, allowlist)
        # Pre-execution deterministic selection in census row order chooses sharpedo-z-variant-2.
        self.assertEqual(len(inv['representatives']), 1)
        self.assertEqual(inv['representatives'][0]['selected_variant_id'], 'sharpedo-z-variant-2')
        self.assertEqual(inv['representatives'][0]['eligible_count'], 2)

        tackle_receipts = [
            _receipt('population', 'MOVE_COST_TARGET', ctx, (('OURS', vid, 'tackle'),))
            for ctx in ('pressure', 'plain')
            for vid in ('sharpedo-z-variant-2', 'sharpedo-a-variant-1')
        ]
        # Fallback attempt: ONLY the second carrier (sharpedo-a-variant-1) reached -> MUST REFUSE!
        fallback_receipt = _receipt('population', 'INTERRUPT_CONTACT', '-', (('FOE', 'sharpedo-a-variant-1', None),))
        report_fail = O.check_obligation_discharge(inv, tackle_receipts + [fallback_receipt])
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_roughskin', report_fail['refusals'])
        self.assertEqual(report_fail['representatives'][0]['selected_variant_id'], 'sharpedo-z-variant-2')

        # Selected representative (sharpedo-z-variant-2) reached -> PASSES!
        selected_receipt = _receipt('population', 'INTERRUPT_CONTACT', '-', (('FOE', 'sharpedo-z-variant-2', None),))
        report_ok = O.check_obligation_discharge(inv, tackle_receipts + [selected_receipt])
        self.assertEqual(report_ok['refusals'], [])

    def test_pinned_representative_selection_and_missing_pinned_refuses(self) -> None:
        spec = json.loads(SPEC_PATH.read_text())
        rough_sig = _sig('ability', 'roughskin', handlers=['onDamagingHit'])
        tackle_sig = _sig('move', 'tackle', facts={'target': 'normal', 'flags': {}, 'pp': 35})
        rows = [
            {'variant_id': 'sharpedo-1', 'species': 'Sharpedo', 'index': 1, 'ability': 'roughskin', 'item': '', 'types': ['Water', 'Dark'], 'moves': ['tackle']},
            {'variant_id': 'sharpedo-2', 'species': 'Sharpedo', 'index': 2, 'ability': 'roughskin', 'item': '', 'types': ['Water', 'Dark'], 'moves': ['tackle']},
        ]
        census = {
            'rows': rows,
            'tokens': {
                'moves': {'tackle': {'rows': 2, 'signature': tackle_sig}},
                'abilities': {'roughskin': {'rows': 2, 'signature': rough_sig}},
                'items': {},
            },
        }
        tackle_receipts = [
            _receipt('population', 'MOVE_COST_TARGET', ctx, (('OURS', vid, 'tackle'),))
            for ctx in ('pressure', 'plain')
            for vid in ('sharpedo-1', 'sharpedo-2')
        ]

        # Valid pinned representative (sharpedo-2): fallback to sharpedo-1 refuses, sharpedo-2 passes.
        al_ok = {
            'schema': 'pokezero.a2.source_guard_allowlist.v1',
            'entries': [
                {'kind': 'move', 'id': 'tackle', 'signature_sha256': tackle_sig['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [{'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'}]},
                {'kind': 'ability', 'id': 'roughskin', 'signature_sha256': rough_sig['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [{
                     'kind': 'holder', 'branches': ['INTERRUPT_CONTACT'], 'contexts': ['-'], 'role': 'FOE',
                     'mechanism': 'contact recoil',
                     'representative': {'class': 'roughskin', 'reason': 'identical recoil', 'selection': 'pinned:sharpedo-2'},
                 }]},
            ],
        }
        inv_ok = O.derive_obligation_inventory(census, spec, al_ok)
        self.assertEqual(inv_ok['representatives'][0]['selected_variant_id'], 'sharpedo-2')
        r_wrong = O.check_obligation_discharge(
            inv_ok,
            tackle_receipts + [_receipt('population', 'INTERRUPT_CONTACT', '-', (('FOE', 'sharpedo-1', None),))],
        )
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_roughskin', r_wrong['refusals'])
        r_good = O.check_obligation_discharge(
            inv_ok,
            tackle_receipts + [_receipt('population', 'INTERRUPT_CONTACT', '-', (('FOE', 'sharpedo-2', None),))],
        )
        self.assertEqual(r_good['refusals'], [])

        # Missing pinned representative (sharpedo-999 not in census) refuses.
        al_bad = json.loads(json.dumps(al_ok))
        al_bad['entries'][1]['obligations'][0]['representative']['selection'] = 'pinned:sharpedo-999'
        inv_bad = O.derive_obligation_inventory(census, spec, al_bad)
        r_bad = O.check_obligation_discharge(
            inv_bad,
            tackle_receipts + [_receipt('population', 'INTERRUPT_CONTACT', '-', (('FOE', 'sharpedo-1', None),))],
        )
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_roughskin', r_bad['refusals'])

    def test_fixed_required_predicates_enforced(self) -> None:
        census, spec, allowlist, registration = _build_fixture()
        for entry in allowlist['entries']:
            if entry['id'] == 'levitate':
                entry['obligations'][0]['predicates'] = ['paid_but_failed', 'ability_block:levitate']
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        # Missing one predicate refuses.
        bad_receipts = [
            _receipt(
                'population', r.unit.branch, r.unit.context, r.unit.assignment,
                semantic_witness='PAID_BUT_FAILED_LEVITATE',
                predicates=('paid_but_failed',),
            ) if r.unit.branch == 'PAID_BUT_FAILED/LEVITATE' else r
            for r in receipts
        ]
        rep_bad = O.check_obligation_discharge(inv, bad_receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_levitate', rep_bad['refusals'])
        # Superset of predicates passes.
        rep_ok = O.check_obligation_discharge(inv, receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertEqual(rep_ok['refusals'], [])

    def test_move_predicated_slot_mode_none_and_multi_role_holders(self) -> None:
        """Verify slot_mode=none move branches (batonpass, curse, roar) and multi-role TRACE_PRESSURE."""
        spec = json.loads(SPEC_PATH.read_text())
        sigs = {
            'batonpass': _sig('move', 'batonpass', facts={'target': 'self', 'selfSwitch': 'copyvolatile', 'flags': {}, 'pp': 40}),
            'curse': _sig('move', 'curse', facts={'target': 'normal', 'nonGhostTarget': 'self', 'flags': {}, 'pp': 10}),
            'roar': _sig('move', 'roar', facts={'target': 'normal', 'forceSwitch': True, 'flags': {}, 'pp': 20}),
            'tackle': _sig('move', 'tackle', facts={'target': 'normal', 'flags': {}, 'pp': 35}),
            'pressure': _sig('ability', 'pressure', calls=['deduct_pp_event']),
            'trace': _sig('ability', 'trace', calls=['set_ability']),
        }
        rows = [
            {'variant_id': 'suicune-1', 'species': 'Suicune', 'index': 1, 'ability': 'pressure', 'item': '', 'types': ['Water'], 'moves': ['tackle']},
            {'variant_id': 'gardevoir-1', 'species': 'Gardevoir', 'index': 1, 'ability': 'trace', 'item': '', 'types': ['Psychic'], 'moves': ['tackle']},
            {'variant_id': 'snorlax-1', 'species': 'Snorlax', 'index': 1, 'ability': 'blaze', 'item': '', 'types': ['Normal'], 'moves': ['curse', 'batonpass', 'roar']},
        ]
        blaze_sig = _sig('ability', 'blaze')
        census = {
            'rows': rows,
            'tokens': {
                'moves': {
                    'batonpass': {'rows': 1, 'signature': sigs['batonpass']},
                    'curse': {'rows': 1, 'signature': sigs['curse']},
                    'roar': {'rows': 1, 'signature': sigs['roar']},
                    'tackle': {'rows': 2, 'signature': sigs['tackle']},
                },
                'abilities': {
                    'pressure': {'rows': 1, 'signature': sigs['pressure']},
                    'trace': {'rows': 1, 'signature': sigs['trace']},
                    'blaze': {'rows': 1, 'signature': blaze_sig},
                },
                'items': {},
            },
        }
        allowlist = {
            'schema': 'pokezero.a2.source_guard_allowlist.v1',
            'entries': [
                {'kind': 'move', 'id': 'batonpass', 'signature_sha256': sigs['batonpass']['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [{'kind': 'slot', 'branches': ['SELF_EXIT_BATONPASS'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'}]},
                {'kind': 'move', 'id': 'curse', 'signature_sha256': sigs['curse']['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [
                     {'kind': 'slot', 'branches': ['CURSE_NONGHOST'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
                     {'kind': 'closed', 'closure': 'CURSE_GHOST'},
                 ]},
                {'kind': 'move', 'id': 'roar', 'signature_sha256': sigs['roar']['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [
                     {'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
                     {'kind': 'slot', 'branches': ['DRAG_ORDINARY'], 'contexts': ['-'], 'role': 'FOE'},
                     {'kind': 'closed', 'closure': 'ACQUIRED_PRESSURE_FORCED_EXIT'},
                 ]},
                {'kind': 'move', 'id': 'tackle', 'signature_sha256': sigs['tackle']['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [{'kind': 'slot', 'branches': ['MOVE_COST_TARGET'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'}]},
                {'kind': 'ability', 'id': 'pressure', 'signature_sha256': sigs['pressure']['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [
                     {'kind': 'holder', 'branches': ['PRESSURE_FOE_HOLDER'], 'contexts': ['-'], 'role': 'FOE', 'mechanism': 'foe pressure', 'representative': None},
                     {'kind': 'holder', 'branches': ['TRACE_PRESSURE'], 'contexts': ['-'], 'role': 'OURS', 'mechanism': 'traced pressure donor', 'representative': None},
                 ]},
                {'kind': 'ability', 'id': 'trace', 'signature_sha256': sigs['trace']['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [
                     {'kind': 'holder', 'branches': ['TRACE_PRESSURE'], 'contexts': ['-'], 'role': 'FOE', 'mechanism': 'foe traces pressure', 'representative': None},
                 ]},
                {'kind': 'ability', 'id': 'blaze', 'signature_sha256': blaze_sig['sha256'], 'verdict': 'SUPPORTED',
                 'obligations': [_inert_ob(blaze_sig['sha256'], ['snorlax-1'])]},
            ],
        }
        inv = O.derive_obligation_inventory(census, spec, allowlist)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        rep = O.check_obligation_discharge(inv, receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertEqual(rep['refusals'], [], rep)
        self.assertEqual(rep['counts']['closed'], 2)
        # Drop TRACE_PRESSURE receipt -> BOTH trace and pressure must refuse!
        no_trace = [r for r in receipts if r.unit.branch != 'TRACE_PRESSURE']
        rep2 = O.check_obligation_discharge(inv, no_trace, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_trace', rep2['refusals'])
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_pressure', rep2['refusals'])

    def test_reopened_closure_refuses(self) -> None:
        census, spec, allowlist, registration = _build_fixture(include_primary_freeze_move=True)
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        report = O.check_obligation_discharge(inv, receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_magmaarmor', report['refusals'])

    def test_conjunction_missing_one_obligation_refuses(self) -> None:
        """bodyslam requires BOTH MOVE_COST_TARGET and FAILED_BEFORE_PAYMENT; dropping one refuses."""
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        without_failed_bp = [r for r in receipts if r.unit.branch != 'FAILED_BEFORE_PAYMENT']
        report = O.check_obligation_discharge(inv, without_failed_bp, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_bodyslam', report['refusals'])

    def test_impossible_and_reached_disjointness_refuses(self) -> None:
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        # Improperly credit the impossible Rock Head recoil assignment with a population receipt too.
        receipts.append(_receipt('population', 'INTERRUPT_RECOIL', 'pressure', (('OURS', 'rhydon-1-variant-1', 'doubleedge'),)))
        report = O.check_obligation_discharge(inv, receipts, impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_IMPOSSIBLE_REACHED', report['refusals'])
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_doubleedge', report['refusals'])

    def test_conflicting_duplicate_receipts_refuse(self) -> None:
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        first = receipts[0]
        conflict = _receipt(
            first.unit.role,
            first.unit.branch,
            first.unit.context,
            first.unit.assignment,
            job_sha='f' * 64,
            rec_sha='e' * 64,
        )
        report = O.check_obligation_discharge(inv, receipts + [conflict], impossible=impossible, verified_witnesses=witnesses)
        self.assertIn('REFUSE_COMPARISON_BINDING', report['refusals'])

    def test_by_token_unaccounted_token_refuses(self) -> None:
        census, spec, allowlist, registration = _build_fixture()
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, witnesses = _receipts_and_impossible_for_inventory(inv)
        extra_by_token = {('move', 'phantommove'): ['MOVE_COST_TARGET']}
        report = O.check_obligation_discharge(
            inv,
            receipts,
            impossible=impossible,
            verified_witnesses=witnesses,
            by_token=extra_by_token,
        )
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_phantommove', report['refusals'])

    def test_receipts_from_outcomes_adapter(self) -> None:
        spec = json.loads(SPEC_PATH.read_text())
        units = [
            ('MOVE_COST_TARGET_PRESSURE', ()),
            ('MOVE_COST_TARGET_PRESSURE', (('OURS', 'suicune-1-variant-1', 'tackle'),)),
            ('PAID_BUT_FAILED_LEVITATE', ()),
        ]
        production = {
            'MOVE_COST_TARGET_PRESSURE': [(('OURS', 'suicune-1-variant-1', 'tackle'),)],
            'PAID_BUT_FAILED_LEVITATE': [()],
        }
        outcomes = {
            0: {'outcome': 'REACHED', 'job_sha256': '1' * 64, 'recording_sha256': '2' * 64,
                'compare': {'counts': {'expected': 4, 'observed': 4, 'missing': 0, 'extra': 0, 'duplicate': 0, 'mismatches': 0, 'roster': 0, 'errors': 0, 'effective': 0}}},
            1: {'outcome': 'REACHED', 'job_sha256': '3' * 64, 'recording_sha256': '4' * 64,
                'compare': {'counts': {'expected': 4, 'observed': 4, 'missing': 0, 'extra': 0, 'duplicate': 0, 'mismatches': 0, 'roster': 0, 'errors': 0, 'effective': 0}}},
            2: {'outcome': 'REACHED', 'job_sha256': '5' * 64, 'recording_sha256': '6' * 64,
                'compare': {'counts': {'expected': 4, 'observed': 4, 'missing': 0, 'extra': 0, 'duplicate': 0, 'mismatches': 0, 'roster': 0, 'errors': 0, 'effective': 0}}},
        }
        adapted = O.receipts_from_outcomes(units, outcomes, spec, production_templates=production)
        by_unit = {r['unit']: r for r in adapted}
        # Index 0 is witness-only on a varying branch -> tagged 'witness', NOT 'population'.
        self.assertIn(('witness', 'MOVE_COST_TARGET', 'pressure', ()), by_unit)
        # Index 1 is a population unit -> tagged 'population'.
        self.assertIn(('population', 'MOVE_COST_TARGET', 'pressure', (('OURS', 'suicune-1-variant-1', 'tackle'),)), by_unit)
        # Index 2 is a fixed roles=[] branch -> tagged 'population'.
        self.assertIn(('population', 'PAID_BUT_FAILED/LEVITATE', 'levitate', ()), by_unit)


class EvaluateWiringTest(unittest.TestCase):
    """Verify the single contiguous F6 hook in gpu_engine.a2_source_guard_run._evaluate."""

    def _run_hook(self, *, tackle_obligations=None, witnesses=None):
        import tempfile
        from unittest import mock
        from gpu_engine import a2_source_census as C
        from gpu_engine import a2_source_guard as G
        from gpu_engine import a2_source_guard_run as R
        from gpu_engine import a2_source_guard_sim as SIM

        census, spec, allowlist, registration = _build_fixture(tackle_obligations=tackle_obligations)
        inv = O.derive_obligation_inventory(census, spec, allowlist, registration=registration)
        receipts, impossible, w_names = _receipts_and_impossible_for_inventory(inv)
        allow_loaded = {
            'document': allowlist,
            'by_signature': {e['signature_sha256']: e for e in allowlist['entries']},
            'sha256': 'a' * 64,
        }
        empty_branches = mock.MagicMock()
        empty_branches.BRANCHES = [mock.MagicMock(name=b['name']) for b in spec['branches']]
        for mock_b, bspec in zip(empty_branches.BRANCHES, spec['branches']):
            mock_b.name = bspec['name']
            mock_b.contexts = bspec['contexts']
            mock_b.varying = bool(bspec.get('roles'))
        empty_branches.absence_findings.return_value = {}
        empty_branches.absent_inventory.return_value = registration['absent']
        empty_branches.required.return_value = False

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(C, 'bound_source', return_value=({}, {}, {})),
            mock.patch.object(SIM, 'node_identity', return_value={'version': 'v22'}),
            mock.patch.object(G, 'load_allowlist', return_value=allow_loaded),
            mock.patch.object(G, 'history_factory', return_value=lambda: None),
        ):
            out_dir = Path(tmp)
            code, doc = R._evaluate(
                'sets-synthetic',
                tmp,
                out_dir,
                identity_sha256=None,
                workers=1,
                record_witnesses=None,
                log=lambda *a: None,
                inject={
                    'census': census,
                    'allowlist': allowlist,
                    'branch_spec': spec,
                    'branches': empty_branches,
                    'registration': registration,
                    'expected': {'assignments': [], 'impossible': impossible, 'absent': [], 'absence_reopened': {}, 'refusals': []},
                    'scripts': {},
                    'simulate': lambda jobs: [],
                    'readers': {'own_moves': lambda *a: {}, 'wire': lambda *a: {}},
                    'maximum_pp': lambda k: 16,
                    'witnesses': witnesses,
                    'obligation_receipts': receipts,
                    'adapter': lambda *a: {'units': 0, 'expected_keys': 0, 'observed_keys': 0, 'difference_count': 0, 'rows_sha256': '0' * 64, 'refusals': []},
                    'prerequisites': {'status': 'passed'},
                },
            )
            ob_file_exists = (out_dir / 'allowlist_obligations.json').is_file()
            return code, doc, ob_file_exists, w_names

    def test_evaluate_hook_passes_when_all_obligations_discharged(self) -> None:
        _, doc, ob_file_exists, _ = self._run_hook(tackle_obligations=None, witnesses=None)
        self.assertTrue(ob_file_exists)
        ob = doc['allowlist_obligations']
        self.assertEqual(ob['refusals'], [], ob)
        self.assertEqual(ob['counts']['missing'], 0)
        self.assertGreater(ob['counts']['discharged'], 0)
        self.assertEqual(ob['counts']['closed'], 2)
        self.assertEqual(ob['counts']['inert'], 4)

    def test_evaluate_hook_refuses_counterexample_and_drifted_witness(self) -> None:
        from gpu_engine import a2_source_guard as G

        code, doc, ob_file_exists, _ = self._run_hook(
            tackle_obligations=[
                {'kind': 'slot', 'branches': ['MOVE_COST_SELF'], 'contexts': ['pressure', 'plain'], 'role': 'OURS'},
            ],
            witnesses=None,
        )
        self.assertEqual(code, G.REFUSE)
        self.assertTrue(ob_file_exists)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_tackle', doc['refusals'])
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_tackle', doc['allowlist_obligations']['refusals'])

        # Drifted fixed witness refuses levitate through _evaluate.
        _, _, _, w_names = self._run_hook(tackle_obligations=None, witnesses=None)
        drifted_w = {'witnesses': {w: {'setup': 0, 'seed': [1, 2, 3, 4], 'recording_sha256': '0' * 64} for w in w_names}}
        code2, doc2, _, _ = self._run_hook(tackle_obligations=None, witnesses=drifted_w)
        self.assertEqual(code2, G.REFUSE)
        self.assertIn('REFUSE_ALLOWLIST_UNDISCHARGED_levitate', doc2['refusals'])


if __name__ == '__main__':
    unittest.main()
