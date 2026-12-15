"""Tests for the independent pre-execution expected obligations module.

Verifies:
1. AST import independence (stdlib and json only; no shared executable logic with production guard/branches/readers).
2. Declarative branch specification transcription against the branch table plus new interaction witnesses.
3. Exact, duplicate-free, mutually disjoint three-outcome accounting (expected = REACHED union IMPOSSIBLE;
   NOT_REACHED and ERROR always refuse).
4. Common-mode mutation: dropping one move of one row inside the production filler causes the independent
   expected population to refuse REFUSE_KEYSET_MISSING naming that move.
5. Canonical real move identities: Hidden Power types stay distinct and Return/Frustration carry no power suffix.
6. Impossibility entries always name exact affected row_ids and effective-ability evidence; unnamed removals fail.
7. Absence closures report carrier/intersection counts (including zero-weight rows) and refuse every reopened route.
"""
from __future__ import annotations

import ast
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_branches as B
from gpu_engine import a2_source_guard_expected as E
from gpu_engine import a2_source_guard_run as R

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODULE_PATH = ROOT / 'gpu_engine' / 'a2_source_guard_expected.py'
SPEC_PATH = ROOT / 'gpu_engine' / 'a2_source_guard_branch_spec.json'
REGISTRATION_PATH = ROOT / 'gpu_engine' / 'a2_source_guard_registration.json'
SUBSET_CENSUS_PATH = ROOT / 'tests' / 'fixtures' / 'a2_guard_negative_readers' / 'census_subset.json'

FORBIDDEN_IMPORT_FRAGMENTS = (
    'a2_source_guard',
    'a2_source_census',
    'gpu_engine',
    'pokezero',
    'own_moves',
    'private_self_moves',
    'public_wire',
    'recorded_encoder_runner',
    'belief',
    'importlib',
    'numpy',
    'jax',
)
FORBIDDEN_CALLS = {'__import__', 'eval', 'exec', 'compile'}


def _move_sig(token: str, *, target: str = 'normal', pp: int = 15, flags: dict | None = None,
              classes: list[str] | None = None, calls: list[str] | None = None,
              handlers: list[str] | None = None, extra_facts: dict | None = None) -> dict:
    facts = {'pp': pp, 'target': target, 'flags': dict(flags or {})}
    if extra_facts:
        facts.update(extra_facts)
    return {
        'kind': 'move',
        'id': token,
        'sha256': f'sig-{token}',
        'facts': facts,
        'classes': list(classes or ()),
        'calls': list(calls or ()),
        'handlers': list(handlers or ()),
        'direct_dependencies': {},
        'dependency_calls': [],
        'dependencies': {},
        'unresolved': [],
        'dynamic_calls': 0,
    }


def _row(species: str, index: int, moves: tuple[str, ...], ability: str, *,
         types: tuple[str, ...] = ('Normal',), positive_contexts: int = 16,
         variant_id: str | None = None) -> dict:
    return {
        'species': species,
        'display': species.capitalize(),
        'index': index,
        'variant_id': variant_id or f'{species}-1-variant-{index + 1}',
        'level': 80,
        'moves': list(moves),
        'ability': ability,
        'item': 'leftovers',
        'types': list(types),
        'positive_contexts': positive_contexts,
    }


def _mini_census(rows: list[dict], *, extra_moves: dict | None = None,
                 inventory: dict | None = None, identity_sha: str = 'mini-id') -> dict:
    moves_meta = {
        'surf': ('Surf', _move_sig('surf', target='normal', pp=15)),
        'icebeam': ('Ice Beam', _move_sig('icebeam', target='normal', pp=10)),
        'rest': ('Rest', _move_sig('rest', target='self', pp=10)),
        'calmmind': ('Calm Mind', _move_sig('calmmind', target='self', pp=20)),
        'doubleedge': ('Double-Edge', _move_sig('doubleedge', target='normal', pp=15,
                                                extra_facts={'recoil': [1, 3]}, classes=['interrupt:recoil'])),
        'volttackle': ('Volt Tackle', _move_sig('volttackle', target='normal', pp=15,
                                                extra_facts={'recoil': [1, 3]}, classes=['interrupt:recoil'])),
        'hiddenpowerfire': ('Hidden Power Fire', _move_sig('hiddenpowerfire', target='normal', pp=15)),
        'hiddenpowerice': ('Hidden Power Ice', _move_sig('hiddenpowerice', target='normal', pp=15)),
        'return': ('Return', _move_sig('return', target='normal', pp=20)),
        'transform': ('Transform', _move_sig('transform', target='normal', pp=10,
                                             calls=['transform'], classes=['ability:transfer'])),
        'curse': ('Curse', _move_sig('curse', target='normal', pp=10,
                                     extra_facts={'nonGhostTarget': 'self'}, classes=['target:dynamic'])),
        'batonpass': ('Baton Pass', _move_sig('batonpass', target='self', pp=40,
                                              extra_facts={'selfSwitch': 'copyvolatile'}, classes=['exit:self'])),
        'roar': ('Roar', _move_sig('roar', target='normal', pp=20,
                                   extra_facts={'forceSwitch': True}, classes=['exit:force'])),
        'spikes': ('Spikes', _move_sig('spikes', target='foeSide', pp=20, flags={'mustpressure': 1})),
        'sleeptalk': ('Sleep Talk', _move_sig('sleeptalk', target='self', pp=10, flags={'nosleeptalk': 1},
                                              calls=['use_move', 'random_move', 'slot_copy'],
                                              classes=['caller:useMove', 'caller:random', 'slots:copy'])),
        'struggle': ('Struggle', _move_sig('struggle', target='randomNormal', pp=1)),
    }
    if extra_moves:
        moves_meta.update(extra_moves)
    tokens = {'moves': {}, 'abilities': {}, 'items': {}}
    for move_id, (name, sig) in moves_meta.items():
        carriers = [r for r in rows if move_id in r['moves']]
        tokens['moves'][move_id] = {
            'rows': len(carriers),
            'positive_rows': sum(1 for r in carriers if r.get('positive_contexts')),
            'species': sorted({r['species'] for r in carriers}),
            'name': name,
            'signature': sig,
        }
    for ability in sorted({r['ability'] for r in rows if r.get('ability')}):
        carriers = [r for r in rows if r['ability'] == ability]
        tokens['abilities'][ability] = {
            'rows': len(carriers),
            'positive_rows': sum(1 for r in carriers if r.get('positive_contexts')),
            'species': sorted({r['species'] for r in carriers}),
            'signature': {'kind': 'ability', 'id': ability, 'sha256': f'sig-ab-{ability}',
                          'unresolved': [], 'dynamic_calls': 0},
        }
    out = {
        'schema': 'pokezero.a2.source_census.v1',
        'source_hash': 'synthetic',
        'identity': {'sha256': identity_sha},
        'rows': rows,
        'tokens': tokens,
    }
    if inventory is not None:
        out['inventory'] = inventory
    return out


class ExpectedPopulationAstIndependenceTests(unittest.TestCase):
    def test_module_imports_only_stdlib_and_json_with_no_dynamic_imports(self):
        source = EXPECTED_MODULE_PATH.read_text()
        tree = ast.parse(source, filename=str(EXPECTED_MODULE_PATH))
        imported_modules = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, f'relative import forbidden: {ast.dump(node)}')
                if node.module:
                    imported_modules.append(node.module)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, FORBIDDEN_CALLS, f'dynamic call forbidden: {node.func.id}')
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr == 'compile':
                        self.assertIsInstance(node.func.value, ast.Name)
                        self.assertEqual(node.func.value.id, 're', f'only re.compile is permitted: {ast.dump(node)}')
                    else:
                        self.assertNotIn(node.func.attr, FORBIDDEN_CALLS, f'dynamic call forbidden: {node.func.attr}')
        self.assertIn('json', imported_modules)
        stdlib = sys.stdlib_module_names
        for mod in imported_modules:
            top = mod.split('.', 1)[0]
            self.assertIn(top, stdlib, f'non-stdlib import {mod!r} in {EXPECTED_MODULE_PATH.name}')
            for frag in FORBIDDEN_IMPORT_FRAGMENTS:
                self.assertNotIn(frag, mod, f'forbidden import {mod!r} matched {frag!r}')

    def test_branch_spec_is_pure_declarative_json(self):
        raw = SPEC_PATH.read_text()
        spec = json.loads(raw)
        self.assertEqual(spec['schema'], E.SPEC_SCHEMA)
        self.assertNotIn('lambda', raw)
        self.assertNotIn('def ', raw)

    def test_expected_module_never_reads_production_signature_classes(self):
        """AST check: qualifying derivation must never index or .get('classes') on census signatures."""
        source = EXPECTED_MODULE_PATH.read_text()
        tree = ast.parse(source, filename=str(EXPECTED_MODULE_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript):
                sl = node.slice
                if isinstance(sl, ast.Constant) and sl.value == 'classes':
                    self.fail(f"forbidden subscript ['classes'] in {EXPECTED_MODULE_PATH.name}: {ast.dump(node)}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get':
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 'classes':
                    self.fail(f"forbidden .get('classes') in {EXPECTED_MODULE_PATH.name}: {ast.dump(node)}")


class ExpectedPopulationTranscriptionAndAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = E.load_branch_spec(SPEC_PATH)
        cls.subset = json.loads(SUBSET_CENSUS_PATH.read_text())
        cls.registration = json.loads(REGISTRATION_PATH.read_text())

    def test_spec_covers_every_table_branch_and_agrees_on_slot_modes(self):
        spec_by_name = {b['name']: b for b in self.spec['branches']}
        table_names = {b.name for b in B.BRANCHES}
        self.assertEqual(set(spec_by_name), table_names)
        for branch in B.BRANCHES:
            spec_branch = spec_by_name[branch.name]
            self.assertEqual(tuple(spec_branch['contexts']), branch.contexts, branch.name)
            self.assertEqual(len(spec_branch['roles']), len(branch.varying), branch.name)
            for spec_role, table_role in zip(spec_branch['roles'], branch.varying):
                self.assertEqual(spec_role['role'], table_role.role, branch.name)
                if table_role.slot_wise:
                    self.assertEqual(spec_role['slot_mode'], 'all', branch.name)
                    self.assertEqual(spec_role['slot_rule'], B.SLOT_RULE[branch.name], branch.name)
                elif table_role.pick:
                    self.assertEqual(spec_role['slot_mode'], 'first', branch.name)
                    self.assertEqual(spec_role['slot_rule'], table_role.pick, branch.name)
                    self.assertTrue(
                        isinstance(spec_role.get('slot_equivalence'), str) and len(spec_role['slot_equivalence'].strip()) > 20,
                        f'{branch.name} role {spec_role["role"]} uses slot_mode="first" without reviewed slot_equivalence',
                    )
                else:
                    self.assertEqual(spec_role['slot_mode'], 'none', branch.name)
        same_turn_ours = spec_by_name['ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT']['roles'][1]
        self.assertEqual(same_turn_ours['slot_mode'], 'all')
        self.assertEqual(same_turn_ours['slot_rule'], 'plain_pressure_target')
        self.assertEqual(
            spec_by_name['OWN_TRANSFORM_RECOPY_RESTORE']['roles'],
            spec_by_name['OWN_TRANSFORM_RECOPY']['roles'],
        )

    def test_independent_derivation_on_subset_fixture_agrees_with_production_population(self):
        obligations = E.expected_obligations(self.subset, None, self.spec)
        self.assertEqual(obligations['refusals'], ['REFUSE_REGISTRATION_MISSING'])

        impossible = G.load_impossible()
        production, removed = R.production_population(self.subset, B, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
        expected, expected_impossible = {}, {}
        for branch, context, assignment in obligations['assignments']:
            expected.setdefault(R.template_of(branch, context), []).append(tuple(map(tuple, assignment)))
        for entry in obligations['impossible']:
            for branch, context, assignment in entry.get('assignments') or ():
                expected_impossible.setdefault(R.template_of(branch, context), []).append(tuple(map(tuple, assignment)))
        accounted = {t: list(production.get(t, [])) + [a for _, a in removed.get(t, [])] for t in set(production) | set(removed)}
        derived = {t: list(expected.get(t, [])) + list(expected_impossible.get(t, [])) for t in set(expected) | set(expected_impossible)}
        pop = R.population(derived, accounted)
        self.assertEqual(pop['refusals'], [], pop)
        self.assertTrue(obligations['accounting']['disjoint'])
        self.assertTrue(obligations['accounting']['duplicate_free'])

    def test_three_outcome_accounting_is_exact_disjoint_and_refuses_not_reached(self):
        rows = [
            _row('golem', 0, ('doubleedge', 'surf', 'rest', 'icebeam'), 'rockhead'),
            _row('snorlax', 0, ('doubleedge', 'surf', 'rest', 'icebeam'), 'thickfat'),
            _row('zapdos', 0, ('surf', 'icebeam', 'rest', 'calmmind'), 'pressure'),
        ]
        c = _mini_census(rows)
        subset_spec = copy.deepcopy(self.spec)
        subset_spec['branches'] = [b for b in self.spec['branches'] if b['name'] == 'INTERRUPT_RECOIL']
        subset_spec['absent_effects'] = {}
        reg = {'census_identity_sha256': 'mini-id', 'absent': {}}
        obligations = E.expected_obligations(c, reg, subset_spec)
        self.assertEqual(obligations['refusals'], [])
        # Snorlax reachable (2 contexts); Golem Rock Head impossible (2 contexts).
        self.assertEqual(len(obligations['assignments']), 2)
        self.assertEqual(len(obligations['impossible']), 2)
        self.assertEqual(set(obligations['assignments']) & {e['key'] for e in obligations['impossible']}, set())

        # Exact match passes.
        ok = E.compare_assignments(obligations, obligations['assignments'])
        self.assertTrue(ok['exact'])
        self.assertTrue(ok['disjoint'])
        self.assertEqual(ok['refusals'], [])

        # Any NOT_REACHED refuses qualification; there is no registered NOT_REACHED category.
        dropped = obligations['assignments'][0]
        nr = E.compare_assignments(obligations, obligations['assignments'][1:], not_reached=[dropped])
        self.assertFalse(nr['exact'])
        self.assertIn('REFUSE_ASSIGNMENT_NOT_REACHED', nr['refusals'])
        self.assertIn('REFUSE_KEYSET_MISSING', nr['refusals'])
        self.assertEqual(nr['not_reached'], [dropped])

        # Any ERROR refuses qualification.
        err = E.compare_assignments(obligations, obligations['assignments'][1:], errors=[dropped])
        self.assertFalse(err['exact'])
        self.assertIn('REFUSE_ASSIGNMENT_ERROR', err['refusals'])

        # Reaching an IMPOSSIBLE assignment violates disjointness and refuses.
        imp_key = obligations['impossible'][0]['key']
        bad_imp = E.compare_assignments(obligations, list(obligations['assignments']) + [imp_key])
        self.assertFalse(bad_imp['disjoint'])
        self.assertIn('REFUSE_IMPOSSIBLE_REACHED', bad_imp['refusals'])
        self.assertIn('REFUSE_KEYSET_EXTRA', bad_imp['refusals'])

        # Duplicate reached assignment refuses.
        dup = E.compare_assignments(obligations, list(obligations['assignments']) + [obligations['assignments'][0]])
        self.assertIn('REFUSE_KEYSET_DUPLICATE', dup['refusals'])

    def test_derivation_is_order_independent_and_rejects_duplicate_variant_ids(self):
        rows = [
            _row('golem', 0, ('doubleedge', 'surf'), 'rockhead'),
            _row('snorlax', 0, ('doubleedge', 'surf'), 'thickfat'),
            _row('zapdos', 0, ('surf', 'icebeam'), 'pressure'),
        ]
        spec = copy.deepcopy(self.spec)
        spec['branches'] = [b for b in self.spec['branches'] if b['name'] in ('INTERRUPT_RECOIL', 'MOVE_COST_TARGET')]
        spec['absent_effects'] = {}
        reg = {'census_identity_sha256': 'mini-id', 'absent': {}}
        ob_fwd = E.expected_obligations(_mini_census(rows), reg, spec)
        ob_rev = E.expected_obligations(_mini_census(list(reversed(rows))), reg, spec)
        self.assertEqual(ob_fwd['assignments'], ob_rev['assignments'])
        self.assertEqual(ob_fwd['impossible'], ob_rev['impossible'])
        with self.assertRaises(ValueError):
            E.expected_obligations(_mini_census([rows[0], copy.deepcopy(rows[0])]), reg, spec)


class CommonModeMutationTests(unittest.TestCase):
    def test_common_mode_dropped_move_in_production_filler_refuses_keyset_missing(self):
        """Monkeypatch production B.fillers to drop one move of one row; independent obligations refuse."""
        subset = json.loads(SUBSET_CENSUS_PATH.read_text())
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] == 'MOVE_COST_TARGET']
        spec['absent_effects'] = {}

        target_row = next(r for r in subset['rows'] if r['variant_id'] == 'suicune-2-variant-2')
        target_rid = B.row_id(target_row)
        dropped_move = 'icebeam'
        self.assertIn(dropped_move, target_row['moves'])
        self.assertIn('surf', target_row['moves'])

        obligations = E.expected_obligations(subset, {'absent': {}}, spec)
        vid_by_rid = {B.row_id(r): r['variant_id'] for r in subset['rows']}
        row_by_vid = {r['variant_id']: r for r in subset['rows']}

        def build_observed_and_boundaries(prod_fillers):
            boundaries = {}
            observed = []
            for ctx in ('pressure', 'plain'):
                for assignment in prod_fillers:
                    mapped = tuple((role, vid_by_rid[rid], E.canonical_real_move_id(m) if m else None)
                                   for role, rid, m in assignment)
                    member = row_by_vid[mapped[0][1]]['display']
                    moves = [E.canonical_real_move_id(m) for m in row_by_vid[mapped[0][1]]['moves']]
                    boundaries[('MOVE_COST_TARGET', ctx, mapped)] = [{member: moves}, {member: moves}]
                    for b_idx in range(2):
                        for reader in E.DEFAULT_READERS:
                            for m in moves:
                                observed.append((mapped, 'MOVE_COST_TARGET', ctx, b_idx, reader, member, m))
            return boundaries, observed

        # Baseline with unmodified production filler passes with zero differences.
        base_boundaries, base_observed = build_observed_and_boundaries(B.fillers(B.BY_NAME['MOVE_COST_TARGET'], subset))
        base_expected = E.obligation_keys(obligations, base_boundaries)
        self.assertEqual(E.compare_keysets(base_expected, base_observed)['refusals'], [])

        # Common-mode mutation: monkeypatch B.fillers directly to drop icebeam on suicune-2-variant-2.
        orig_fillers = B.fillers

        def mutated_fillers(branch, census):
            out = orig_fillers(branch, census)
            if branch.name != 'MOVE_COST_TARGET':
                return out
            return [a for a in out if not (a[0][1] == target_rid and a[0][2] == dropped_move)]

        with mock.patch.object(B, 'fillers', side_effect=mutated_fillers):
            mutated_assignments = B.fillers(B.BY_NAME['MOVE_COST_TARGET'], subset)
            # Confirm the production enumeration dropped exactly the one move on the one row.
            self.assertEqual(len(mutated_assignments) + 1, len(orig_fillers(B.BY_NAME['MOVE_COST_TARGET'], subset)))

            # Confirm the legacy shared B.expected_keys silently drops the same move (common-mode blind spot).
            dummy_tpl = {
                'MOVE_COST_TARGET_PRESSURE': {
                    'roles': {'OURS': {'side': 'p1', 'nickname': 'Ours', 'moves': ['surf']}},
                    'boundaries': [{}],
                },
            }
            legacy_keys = B.expected_keys(subset, dummy_tpl, (B.BY_NAME['MOVE_COST_TARGET'],))
            dropped_variant = B.variant_key((('OURS', target_rid, dropped_move),))
            self.assertFalse(any(k[0] == dropped_variant for k in legacy_keys))

            # Case 1: boundaries_by_branch comes only from what the mutated production run executed.
            mut_boundaries, mut_observed = build_observed_and_boundaries(mutated_assignments)
            exp_from_mut_boundaries = E.obligation_keys(obligations, mut_boundaries)
            cmp1 = E.compare_keysets(exp_from_mut_boundaries, mut_observed)
            self.assertIn('REFUSE_KEYSET_MISSING', cmp1['refusals'])
            self.assertTrue(
                any(k[0] == (('OURS', 'suicune-2-variant-2', dropped_move),) and k[6] == dropped_move
                    for k in cmp1['missing']),
                f'expected dropped move {dropped_move!r} named in missing keys: {cmp1["missing"][:5]}',
            )

            # Case 2: boundaries_by_branch has all expected boundaries, production observed omits the dropped move.
            exp_from_full_boundaries = E.obligation_keys(obligations, base_boundaries)
            cmp2 = E.compare_keysets(exp_from_full_boundaries, mut_observed)
            self.assertIn('REFUSE_KEYSET_MISSING', cmp2['refusals'])
            self.assertTrue(
                any(k[0] == (('OURS', 'suicune-2-variant-2', dropped_move),) and k[6] == dropped_move
                    for k in cmp2['missing']),
                f'expected dropped move {dropped_move!r} named in missing keys: {cmp2["missing"][:5]}',
            )

            # Assignment-level accounting also catches the drop and names the move.
            reached = []
            for ctx in ('pressure', 'plain'):
                for assignment in mutated_assignments:
                    mapped = tuple((role, vid_by_rid[rid], E.canonical_real_move_id(m) if m else None)
                                   for role, rid, m in assignment)
                    reached.append(('MOVE_COST_TARGET', ctx, mapped))
            acmp = E.compare_assignments(obligations, reached)
            self.assertIn('REFUSE_KEYSET_MISSING', acmp['refusals'])
            self.assertIn(('MOVE_COST_TARGET', 'pressure', (('OURS', 'suicune-2-variant-2', dropped_move),)), acmp['missing'])
            self.assertIn(('MOVE_COST_TARGET', 'plain', (('OURS', 'suicune-2-variant-2', dropped_move),)), acmp['missing'])

    def test_common_mode_spurious_request_locked_class_refuses_through_production_checker(self):
        """Inject a spurious 'request:locked' class on a direct target attack with raw facts preserved.

        Production reads signature['classes'] and drops the slot; the independent enumerator derives
        strictly from raw facts/handlers/dependencies and keeps it, so production R.population refuses
        with REFUSE_KEYSET_MISSING naming the dropped slot.
        """
        base_census = json.loads(SUBSET_CENSUS_PATH.read_text())
        spec = E.load_branch_spec(SPEC_PATH)
        impossible = G.load_impossible()

        def production_population_check(census_doc):
            prod, rem = R.production_population(census_doc, B, G.IMPOSSIBLE_PREDICATES, impossible['by_name'])
            ob = E.expected_obligations(census_doc, None, spec)
            exp, exp_imp = {}, {}
            for branch, context, assignment in ob['assignments']:
                exp.setdefault(R.template_of(branch, context), []).append(tuple(map(tuple, assignment)))
            for entry in ob['impossible']:
                for branch, context, assignment in entry.get('assignments') or ():
                    exp_imp.setdefault(R.template_of(branch, context), []).append(tuple(map(tuple, assignment)))
            accounted = {t: list(prod.get(t, [])) + [a for _, a in rem.get(t, [])] for t in set(prod) | set(rem)}
            derived = {t: list(exp.get(t, [])) + list(exp_imp.get(t, [])) for t in set(exp) | set(exp_imp)}
            return ob, prod, R.population(derived, accounted)

        # Clean baseline passes with zero refusals.
        _, _, base_pop = production_population_check(base_census)
        self.assertEqual(base_pop['refusals'], [], base_pop)

        # Corrupt signature['classes'] on 'icebeam' while preserving raw facts, handlers, deps, and sha256.
        corrupted = copy.deepcopy(base_census)
        icebeam_sig = corrupted['tokens']['moves']['icebeam']['signature']
        orig_sha = icebeam_sig['sha256']
        orig_facts = copy.deepcopy(icebeam_sig['facts'])
        icebeam_sig['classes'] = list(icebeam_sig.get('classes') or ()) + ['request:locked']
        self.assertEqual(icebeam_sig['sha256'], orig_sha)
        self.assertEqual(icebeam_sig['facts'], orig_facts)

        ob, prod, pop = production_population_check(corrupted)
        target_assignment = (('OURS', 'suicune-2-variant-2', 'icebeam'),)
        # Independent enumerator ignores signature['classes'] and still requires icebeam.
        self.assertIn(('MOVE_COST_TARGET', 'pressure', target_assignment), ob['assignments'])
        self.assertIn(('MOVE_COST_TARGET', 'plain', target_assignment), ob['assignments'])
        # Production dropped icebeam because it read the spurious 'request:locked' class.
        self.assertNotIn(target_assignment, prod.get('MOVE_COST_TARGET_PRESSURE', ()))
        self.assertNotIn(target_assignment, prod.get('MOVE_COST_TARGET_PLAIN', ()))
        # Actual production checker R.population refuses with REFUSE_KEYSET_MISSING naming that slot.
        self.assertIn('REFUSE_KEYSET_MISSING', pop['refusals'])
        self.assertIn(target_assignment, pop['differences']['MOVE_COST_TARGET_PRESSURE']['missing'])
        self.assertIn(target_assignment, pop['differences']['MOVE_COST_TARGET_PLAIN']['missing'])

        # Also verify corrupting pressure class in signature['classes'] alone cannot alter independent derivation.
        corrupted_pressure = copy.deepcopy(base_census)
        surf_sig = corrupted_pressure['tokens']['moves']['surf']['signature']
        surf_sig['classes'] = ['pressure:none(self)']
        ob_p, _, pop_p = production_population_check(corrupted_pressure)
        self.assertIn(('MOVE_COST_TARGET', 'pressure', (('OURS', 'suicune-2-variant-2', 'surf'),)), ob_p['assignments'])
        self.assertIn('REFUSE_KEYSET_MISSING', pop_p['refusals'])


class CanonicalMoveIdentityAndKeyShapeTests(unittest.TestCase):
    def test_hidden_power_types_stay_distinct_and_return_drops_power_suffix(self):
        self.assertEqual(E.canonical_real_move_id('hiddenpowerfire'), 'hiddenpowerfire')
        self.assertEqual(E.canonical_real_move_id('hiddenpowerice'), 'hiddenpowerice')
        self.assertEqual(E.canonical_real_move_id('Hidden Power Fire'), 'hiddenpowerfire')
        self.assertEqual(E.canonical_real_move_id('Hidden Power Ice'), 'hiddenpowerice')
        self.assertNotEqual(E.canonical_real_move_id('hiddenpowerfire'), E.canonical_real_move_id('hiddenpowerice'))
        self.assertNotEqual(E.canonical_real_move_id('hiddenpowerfire'), E.canonical_real_move_id('hiddenpower'))

        self.assertEqual(E.canonical_real_move_id('return'), 'return')
        self.assertEqual(E.canonical_real_move_id('return102'), 'return')
        self.assertEqual(E.canonical_real_move_id('Return 102'), 'return')
        self.assertEqual(E.canonical_real_move_id('frustration102'), 'frustration')
        self.assertEqual(E.canonical_real_move_id('Frustration 102'), 'frustration')

    def test_obligation_keys_distinguish_hidden_power_types_and_normalize_return(self):
        rows = [
            _row('venomoth', 0, ('hiddenpowerfire', 'return', 'surf', 'rest'), 'shielddust'),
            _row('zapdos', 0, ('hiddenpowerice', 'surf', 'rest', 'calmmind'), 'pressure'),
        ]
        c = _mini_census(rows)
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] in ('MOVE_COST_HIDDENPOWER', 'MOVE_COST_RETURN')]
        spec['absent_effects'] = {}
        obligations = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)

        hp_fire_key = ('MOVE_COST_HIDDENPOWER', 'pressure', (('OURS', 'venomoth-1-variant-1', 'hiddenpowerfire'),))
        hp_ice_key = ('MOVE_COST_HIDDENPOWER', 'pressure', (('OURS', 'zapdos-1-variant-1', 'hiddenpowerice'),))
        ret_key = ('MOVE_COST_RETURN', 'pressure', (('OURS', 'venomoth-1-variant-1', 'return'),))
        self.assertIn(hp_fire_key, obligations['assignments'])
        self.assertIn(hp_ice_key, obligations['assignments'])
        self.assertIn(ret_key, obligations['assignments'])

        # Varying boundary counts per assignment, Return request label with power suffix normalized.
        boundaries = {}
        for unit_key in obligations['assignments']:
            branch, ctx, assignment = unit_key
            if assignment[0][1] == 'venomoth-1-variant-1':
                boundaries[unit_key] = [
                    {'Venomoth': ['Hidden Power Fire', 'Return 102', 'surf', 'rest']},
                    {'Venomoth': ['hiddenpowerfire', 'return102', 'surf', 'rest']},
                ]
            else:
                boundaries[unit_key] = [{'Zapdos': ['Hidden Power Ice', 'surf', 'rest', 'calmmind']}]

        keys = E.obligation_keys(obligations, boundaries)
        self.assertIn((hp_fire_key[2], 'MOVE_COST_HIDDENPOWER', 'pressure', 0, 'own_moves', 'Venomoth', 'hiddenpowerfire'), keys)
        self.assertIn((hp_fire_key[2], 'MOVE_COST_HIDDENPOWER', 'pressure', 0, 'own_moves', 'Venomoth', 'return'), keys)
        self.assertIn((hp_ice_key[2], 'MOVE_COST_HIDDENPOWER', 'pressure', 0, 'wire', 'Zapdos', 'hiddenpowerice'), keys)

        # Swapping hiddenpowerfire -> hiddenpowerice on Venomoth refuses MISSING + EXTRA.
        wrong_observed = [
            (k[:6] + ('hiddenpowerice',)) if k == (hp_fire_key[2], 'MOVE_COST_HIDDENPOWER', 'pressure', 0, 'own_moves', 'Venomoth', 'hiddenpowerfire') else k
            for k in keys
        ]
        cmp = E.compare_keysets(keys, wrong_observed)
        self.assertEqual(cmp['refusals'], ['REFUSE_KEYSET_MISSING', 'REFUSE_KEYSET_EXTRA'])

        # Omitting one reader refuses REFUSE_KEYSET_MISSING; duplicating a key refuses REFUSE_KEYSET_DUPLICATE.
        only_own = [k for k in keys if k[4] == 'own_moves']
        cmp_reader = E.compare_keysets(keys, only_own)
        self.assertEqual(cmp_reader['refusals'], ['REFUSE_KEYSET_MISSING'])
        self.assertTrue(all(k[4] == 'wire' for k in cmp_reader['missing']))
        cmp_dup = E.compare_keysets(keys, list(keys) + [next(iter(keys))])
        self.assertEqual(cmp_dup['refusals'], ['REFUSE_KEYSET_DUPLICATE'])

    def test_boundaries_by_branch_rejects_two_tuple_fallback_and_mixed_none_sort_works(self):
        rows = [_row('ditto', 0, ('transform',), 'limber'), _row('zapdos', 0, ('surf',), 'pressure')]
        c = _mini_census(rows)
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] in ('OWN_TRANSFORM_ONCE', 'MOVE_COST_TARGET')]
        spec['absent_effects'] = {}
        obligations = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)

        # Two-tuple (branch, context) key must raise TypeError (single shape only).
        with self.assertRaises(TypeError):
            E.obligation_keys(obligations, {('OWN_TRANSFORM_ONCE', 'pressure'): [{'Ditto': ['transform']}]})

        # Comparing keysets mixing move=None (OWN_TRANSFORM_ONCE) and move='surf' (MOVE_COST_TARGET) sorts cleanly.
        keys = E.obligation_keys(obligations, {})
        cmp = E.compare_keysets(keys, [])
        self.assertEqual(cmp['refusals'], ['REFUSE_KEYSET_MISSING'])
        self.assertEqual(len(cmp['missing']), len(keys))

    def test_duplicate_real_move_in_boundary_raises(self):
        rows = [_row('zapdos', 0, ('surf', 'icebeam'), 'pressure')]
        c = _mini_census(rows)
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] == 'PRESSURE_FOE_HOLDER']
        spec['absent_effects'] = {}
        obligations = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)
        unit_key = obligations['assignments'][0]
        with self.assertRaises(ValueError):
            E.obligation_keys(obligations, {unit_key: [{'Ours': ['return', 'return102']}]})


class ImpossibilityProofAndAbsenceClosureTests(unittest.TestCase):
    def test_impossible_entry_names_exact_row_ids_and_effective_ability_proof(self):
        rows = [
            _row('golem', 0, ('doubleedge', 'volttackle', 'surf', 'rest'), 'rockhead', variant_id='golem-2-variant-2'),
            _row('snorlax', 0, ('doubleedge', 'surf', 'rest', 'calmmind'), 'thickfat', variant_id='snorlax-1-variant-1'),
        ]
        c = _mini_census(rows)
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] == 'INTERRUPT_RECOIL']
        spec['absent_effects'] = {}
        obligations = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)

        # Golem has 2 recoil moves x 2 contexts = 4 impossible entries; every one names golem-2-variant-2
        # and lists its exact removed (branch, context, assignment) identity in entry['assignments'].
        self.assertEqual(len(obligations['impossible']), 4)
        for entry in obligations['impossible']:
            self.assertEqual(entry['rule'], 'IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD')
            self.assertEqual(entry['assignments'], [entry['key']])
            self.assertEqual(len(entry['assignments'][0]), 3)
            self.assertEqual(entry['row_ids'], ['golem-2-variant-2'])
            self.assertEqual(entry['evidence']['effective_ability'], 'rockhead')
            self.assertTrue(entry['evidence']['ability_preserved'])
            self.assertTrue(entry['evidence']['cites'])
            self.assertIn('rockhead', entry['evidence']['condition'])

        # If the branch does not preserve OURS's ability, the native-ability Rock Head rule must not remove it.
        unpreserved_spec = copy.deepcopy(spec)
        unpreserved_spec['branches'][0]['preserves_role_ability'] = {'OURS': False}
        unpreserved = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, unpreserved_spec)
        self.assertEqual(unpreserved['impossible'], [])
        self.assertEqual(len(unpreserved['assignments']), 6)

    def test_same_turn_priority_move_impossibility_removes_positive_priority_only(self):
        """Per-slot enumeration on ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT keeps ordinary moves when a holder
        also carries a positive-priority move (whether priority is first or later in moves)."""
        extra_moves = {
            'extremespeed': (
                'Extreme Speed',
                _move_sig('extremespeed', target='normal', pp=5, extra_facts={'priority': 1}),
            ),
            'quickattack': (
                'Quick Attack',
                _move_sig('quickattack', target='normal', pp=30, extra_facts={'priority': 1}),
            ),
            'psychic': (
                'Psychic',
                _move_sig('psychic', target='normal', pp=10),
            ),
            'shadowball': (
                'Shadow Ball',
                _move_sig('shadowball', target='normal', pp=15),
            ),
        }
        rows = [
            # Priority move FIRST, followed by ordinary attacks: Psychic and Surf must remain reachable!
            _row('deoxys', 0, ('extremespeed', 'psychic', 'surf', 'rest'), 'pressure',
                 variant_id='deoxys-1-variant-1'),
            # Priority move NOT first (like absol-2-variant-2): quickattack impossible, doubleedge & shadowball reachable.
            _row('absol', 0, ('doubleedge', 'quickattack', 'shadowball', 'rest'), 'pressure',
                 variant_id='absol-2-variant-2'),
            # Ordinary-only holder: both Surf and Ice Beam reachable.
            _row('zapdos', 0, ('surf', 'icebeam', 'rest', 'calmmind'), 'pressure',
                 variant_id='zapdos-1-variant-1'),
            _row('ditto', 0, ('transform',), 'limber', variant_id='ditto-1-variant-1'),
            _row('mew', 0, ('transform', 'surf', 'rest', 'calmmind'), 'synchronize',
                 variant_id='mew-1-variant-5'),
        ]
        c = _mini_census(rows, extra_moves=extra_moves)
        # Ensure production _classes reads raw pressure:target for synthetic moves.
        for move_id in ('extremespeed', 'quickattack', 'psychic', 'shadowball', 'surf', 'icebeam', 'doubleedge'):
            c['tokens']['moves'][move_id]['signature']['classes'] = ['pressure:target']
        c['tokens']['moves']['rest']['signature']['classes'] = ['pressure:none(self)']
        c['tokens']['moves']['calmmind']['signature']['classes'] = ['pressure:none(self)']

        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [
            b for b in spec['branches'] if b['name'] == 'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT'
        ]
        spec['absent_effects'] = {}
        obligations = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)
        self.assertEqual(obligations['refusals'], [])

        # 2 FOE rows x (2 ordinary Deoxys slots + 2 ordinary Absol slots + 2 ordinary Zapdos slots) = 12 reachable.
        # 2 FOE rows x (Deoxys extremespeed + Absol quickattack) = 4 impossible.
        self.assertEqual(len(obligations['assignments']), 12)
        self.assertEqual(len(obligations['impossible']), 4)
        reachable_holder_moves = {(a[2][1][1], a[2][1][2]) for a in obligations['assignments']}
        self.assertEqual(reachable_holder_moves, {
            ('deoxys-1-variant-1', 'psychic'),
            ('deoxys-1-variant-1', 'surf'),
            ('absol-2-variant-2', 'doubleedge'),
            ('absol-2-variant-2', 'shadowball'),
            ('zapdos-1-variant-1', 'surf'),
            ('zapdos-1-variant-1', 'icebeam'),
        })
        impossible_holder_moves = {(e['key'][2][1][1], e['key'][2][1][2]) for e in obligations['impossible']}
        self.assertEqual(impossible_holder_moves, {
            ('deoxys-1-variant-1', 'extremespeed'),
            ('absol-2-variant-2', 'quickattack'),
        })
        for entry in obligations['impossible']:
            self.assertEqual(entry['rule'], 'IMPOSSIBLE_SAME_TURN_PRIORITY_MOVE')
            self.assertEqual(entry['assignments'], [entry['key']])
            self.assertEqual(entry['evidence']['move_priority'], 1)
            self.assertEqual(
                entry['evidence']['transform_user_items'],
                {'ditto-1-variant-1': 'leftovers', 'mew-1-variant-5': 'leftovers'},
            )
            self.assertIn('priority', entry['evidence']['condition'])
            self.assertTrue(entry['evidence']['cites'])

        # Production enumerator (B.fillers + G.IMPOSSIBLE_PREDICATES) must agree identically through R.population.
        impossible_doc = G.load_impossible()
        from types import SimpleNamespace
        b_slice = SimpleNamespace(
            BRANCHES=(B.BY_NAME['ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT'],),
            required=B.required,
            fillers=B.fillers,
            template_name=B.template_name,
        )
        prod, rem = R.production_population(c, b_slice, G.IMPOSSIBLE_PREDICATES, impossible_doc['by_name'])
        self.assertEqual(len(prod['ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT']), 12)
        self.assertEqual(len(rem['ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT']), 4)
        derived = {'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT': (
            [a for _, _, a in obligations['assignments']] + [e['key'][2] for e in obligations['impossible']]
        )}
        accounted = {'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT': (
            list(prod['ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT'])
            + [a for _, a in rem['ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT']]
        )}
        self.assertEqual(R.population(derived, accounted)['refusals'], [])

        acmp = E.compare_assignments(obligations, obligations['assignments'])
        self.assertTrue(acmp['exact'])
        self.assertTrue(acmp['disjoint'])
        self.assertEqual(acmp['refusals'], [])

    def test_holder_with_plain_pressure_move_agrees_with_picked_and_enumerated_slots(self):
        """A holder carrying a non-plain pressure:target move (Roar: exit:force) before Surf must select
        only Surf in both production B.fillers and independent expected_obligations, and a holder with
        only Roar must be excluded."""
        rows = [
            _row('entei', 0, ('roar', 'surf', 'rest', 'calmmind'), 'pressure', variant_id='entei-1-variant-1'),
            _row('suicune', 0, ('roar', 'rest', 'calmmind', 'batonpass'), 'pressure', variant_id='suicune-1-variant-1'),
            _row('ditto', 0, ('transform',), 'limber', variant_id='ditto-1-variant-1'),
            _row('gardevoir', 0, ('surf', 'rest', 'calmmind', 'icebeam'), 'trace', variant_id='gardevoir-1-variant-1'),
        ]
        c = _mini_census(rows)
        c['tokens']['moves']['roar']['signature']['classes'] = ['pressure:target', 'exit:force']
        c['tokens']['moves']['surf']['signature']['classes'] = ['pressure:target']
        c['tokens']['moves']['icebeam']['signature']['classes'] = ['pressure:target']
        c['tokens']['moves']['rest']['signature']['classes'] = ['pressure:none(self)']
        c['tokens']['moves']['calmmind']['signature']['classes'] = ['pressure:none(self)']
        c['tokens']['moves']['batonpass']['signature']['classes'] = ['pressure:none(self)', 'exit:self']

        target_branches = (
            'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT',
            'ACQUIRED_PRESSURE_GAIN_TRANSFORM',
            'TRACE_PRESSURE',
        )
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] in target_branches]
        spec['absent_effects'] = {}
        ob = E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)
        self.assertEqual(ob['refusals'], [])

        vid_by_rid = {B.row_id(r): r['variant_id'] for r in rows}
        for name in target_branches:
            exp_moves = [(a[1][1], a[1][2]) for b, _, a in ob['assignments'] if b == name]
            prod_moves = [(vid_by_rid[a[1][1]], a[1][2]) for a in B.fillers(B.BY_NAME[name], c)]
            self.assertEqual(exp_moves, [('entei-1-variant-1', 'surf')], name)
            self.assertEqual(prod_moves, [('entei-1-variant-1', 'surf')], name)

    def test_impossibility_rule_without_row_identity_fails(self):
        rows = [_row('golem', 0, ('doubleedge',), 'rockhead')]
        c = _mini_census(rows)
        spec = copy.deepcopy(E.load_branch_spec(SPEC_PATH))
        spec['branches'] = [b for b in spec['branches'] if b['name'] == 'INTERRUPT_RECOIL']
        spec['absent_effects'] = {}
        # Remove role so the rule would attempt to strip a key without naming an affected row.
        spec['impossible_rules'][0]['role'] = None
        with self.assertRaises(ValueError):
            E.expected_obligations(c, {'census_identity_sha256': 'mini-id', 'absent': {}}, spec)

    def test_repaired_absence_closures_refuse_every_reopened_route_and_retain_zero_weight_rows(self):
        base_spec = E.load_branch_spec(SPEC_PATH)
        inv = {
            'spikes': {'target': 'foeSide', 'flags': ['mustpressure'], 'primary': {}, 'secondaries': []},
            'surf': {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []},
            'curse': {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []},
            'transform': {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []},
            'batonpass': {'target': 'self', 'flags': [], 'primary': {}, 'secondaries': []},
            'roar': {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []},
        }

        def check_closure(branch_names, effect_names, rows, *, extra_moves=None, extra_inv=None):
            spec = copy.deepcopy(base_spec)
            spec['branches'] = [b for b in base_spec['branches'] if b['name'] in branch_names]
            spec['absent_effects'] = {k: v for k, v in base_spec['absent_effects'].items() if k in effect_names}
            merged_inv = dict(inv, **(extra_inv or {}))
            c = _mini_census(rows, extra_moves=extra_moves, inventory=merged_inv)
            reg = {'census_identity_sha256': 'mini-id', 'absent': {n: {} for n in set(branch_names) | set(effect_names)}}
            return E.expected_obligations(c, reg, spec)

        # 1. CURSE_GHOST reopened by a zero-weight Trace+Curse row alongside Color Change.
        ob = check_closure(
            {'CURSE_GHOST'}, set(),
            [
                _row('kecleon', 0, ('surf',), 'colorchange'),
                _row('porygon2', 0, ('curse', 'surf'), 'trace', positive_contexts=0),
            ],
        )
        self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_CURSE_GHOST', ob['refusals'])
        self.assertIn('CURSE_GHOST', ob['absence_reopened'])
        self.assertEqual(ob['absent'][0]['evidence']['trace_with_curse'], 1)
        self.assertEqual(ob['absent'][0]['evidence']['colorchange_rows'], 1)

        # 2. ACQUIRED_PRESSURE_LOSS_TRANSFORM reopened by Trace+Transform alongside Pressure.
        ob2 = check_closure(
            {'ACQUIRED_PRESSURE_LOSS_TRANSFORM'}, set(),
            [
                _row('zapdos', 0, ('surf',), 'pressure'),
                _row('gardevoir', 0, ('transform', 'surf'), 'trace', positive_contexts=0),
            ],
        )
        self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_ACQUIRED_PRESSURE_LOSS_TRANSFORM', ob2['refusals'])
        self.assertEqual(ob2['absent'][0]['evidence']['trace_with_transform'], 1)

        # 3. ATTRACT_SOURCE_BATON_PASS reopened by a new ability-transfer move (by signature class, not just name).
        custom_transfer = {
            'customswap': ('Custom Swap', _move_sig('customswap', target='normal', pp=10,
                                                    calls=['skill_swap'], classes=['ability:transfer'])),
        }
        ob3 = check_closure(
            set(), {'ATTRACT_SOURCE_BATON_PASS'},
            [
                _row('clefable', 0, ('surf',), 'cutecharm'),
                _row('ninjask', 0, ('batonpass', 'surf'), 'speedboost'),
                _row('alakazam', 0, ('customswap', 'surf'), 'synchronize'),
            ],
            extra_moves=custom_transfer,
            extra_inv={'customswap': {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []}},
        )
        self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_ATTRACT_SOURCE_BATON_PASS', ob3['refusals'])
        self.assertEqual(ob3['absent'][0]['evidence']['other_transfer_moves'], ['customswap'])

        # 4. ACQUIRED_PRESSURE_FORCED_EXIT reopened by Trace+Roar alongside Pressure.
        ob4 = check_closure(
            {'ACQUIRED_PRESSURE_FORCED_EXIT'}, set(),
            [
                _row('zapdos', 0, ('surf',), 'pressure'),
                _row('porygon2', 0, ('roar', 'surf'), 'trace'),
            ],
        )
        self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_ACQUIRED_PRESSURE_FORCED_EXIT', ob4['refusals'])
        self.assertEqual(ob4['absent'][0]['evidence']['trace_with_phazing'], 1)

        # 5. MOVE_COST_FOESIDE reopened by a foeSide move without mustpressure.
        foe_move = {'toxicspikes': ('Toxic Spikes', _move_sig('toxicspikes', target='foeSide', pp=20))}
        ob5 = check_closure(
            {'MOVE_COST_FOESIDE'}, set(),
            [_row('forretress', 0, ('toxicspikes', 'surf'), 'sturdy')],
            extra_moves=foe_move,
            extra_inv={'toxicspikes': {'target': 'foeSide', 'flags': [], 'primary': {}, 'secondaries': []}},
        )
        # toxicspikes gives MOVE_COST_FOESIDE direct fillers, so registration claiming absent must refuse REQUIRED!
        self.assertIn('REFUSE_ABSENT_BRANCH_REQUIRED_MOVE_COST_FOESIDE', ob5['refusals'])

        # 6. PAID_BUT_FAILED/STURDY becomes required when an OHKO move and Sturdy are both generated.
        ohko = {'fissure': ('Fissure', _move_sig('fissure', target='normal', pp=5))}
        ob6_sturdy = check_closure(
            {'PAID_BUT_FAILED/STURDY'}, set(),
            [_row('donphan', 0, ('fissure', 'surf'), 'sturdy')],
            extra_moves=ohko,
            extra_inv={'fissure': {'target': 'normal', 'flags': [], 'primary': {'ohko': True}, 'secondaries': []}},
        )
        self.assertIn('REFUSE_ABSENT_BRANCH_REQUIRED_PAID_BUT_FAILED_STURDY', ob6_sturdy['refusals'])
        self.assertEqual(len(ob6_sturdy['assignments']), 1)

        # 7. MIMIC_COPIED_SLOT reopened when Mimic is generated.
        mimic = {'mimic': ('Mimic', _move_sig('mimic', target='normal', pp=10))}
        ob7_mimic = check_closure(
            set(), {'MIMIC_COPIED_SLOT'},
            [_row('clefable', 0, ('mimic', 'surf'), 'cutecharm')],
            extra_moves=mimic,
            extra_inv={'mimic': {'target': 'normal', 'flags': [], 'primary': {}, 'secondaries': []}},
        )
        self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_MIMIC_COPIED_SLOT', ob7_mimic['refusals'])

        # 8. Census identity mismatch refuses REFUSE_CENSUS_IDENTITY.
        ob8 = E.expected_obligations(
            _mini_census([_row('zapdos', 0, ('surf',), 'pressure')], identity_sha='id-A'),
            {'census_identity_sha256': 'id-B', 'absent': {}},
            dict(base_spec, branches=[b for b in base_spec['branches'] if b['name'] == 'PRESSURE_FOE_HOLDER'], absent_effects={}),
        )
        self.assertIn('REFUSE_CENSUS_IDENTITY', ob8['refusals'])

    def test_grudge_source_closed_on_fixture_and_reopens_on_synthetic_row(self):
        spec = E.load_branch_spec(SPEC_PATH)
        self.assertEqual(spec['absent_effects'].get('GRUDGE_SOURCE'), {'kind': 'direct_move', 'move': 'grudge'})

        fixture_census = json.loads(SUBSET_CENSUS_PATH.read_text())
        # Closed on the fixture census with move_rows == 0.
        ob_closed = E.expected_obligations(fixture_census, None, spec)
        self.assertNotIn('GRUDGE_SOURCE', ob_closed['absence_reopened'])
        self.assertNotIn('REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE', ob_closed['refusals'])
        grudge_closed = next(e for e in ob_closed['absent'] if e['branch'] == 'GRUDGE_SOURCE')
        self.assertTrue(grudge_closed['closed'])
        self.assertEqual(grudge_closed['reopened_routes'], [])
        self.assertEqual(grudge_closed['evidence']['move_rows'], 0)

        # Adding a synthetic Grudge carrier reopens GRUDGE_SOURCE by name.
        with_grudge = copy.deepcopy(fixture_census)
        with_grudge['rows'].append(
            _row('banette', 0, ('grudge', 'shadowball', 'hiddenpowerfighting', 'willowisp'),
                 'insomnia', types=('Ghost',), variant_id='banette-1-variant-1')
        )
        with_grudge['tokens']['moves']['grudge'] = {
            'rows': 1,
            'positive_rows': 1,
            'species': ['banette'],
            'name': 'Grudge',
            'signature': _move_sig('grudge', target='self', pp=5, calls=['pp_slot'], classes=['pp:handler']),
        }
        ob_reopened = E.expected_obligations(with_grudge, None, spec)
        self.assertIn('GRUDGE_SOURCE', ob_reopened['absence_reopened'])
        self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE', ob_reopened['refusals'])
        grudge_open = next(e for e in ob_reopened['absent'] if e['branch'] == 'GRUDGE_SOURCE')
        self.assertFalse(grudge_open['closed'])
        self.assertEqual(grudge_open['evidence']['move_rows'], 1)
        self.assertTrue(grudge_open['reopened_routes'])


if __name__ == '__main__':
    unittest.main()
