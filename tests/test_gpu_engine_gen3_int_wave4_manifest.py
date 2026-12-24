"""Gen 3 wave-4 integration manifest: W09 (I1 items) + W14 (M09c) + W16 (M09d) on the wave-3 head (origin/main 08140498e9).

The wave-1, wave-2 and wave-3 manifests keep their frozen steps. Because origin/main already added MoveTable 41
`power_markers`, 42 `berries` (Rage / Leppa), 43 `future_attack` (W08) and 44 `gated_moves` (W12), plus BattleState
84-89, wave 4's structural append on top of wave 3 is W16:

- W16: MoveTable 45 `stockpile`, BattleState 90 `stockpile_layers`, storage generation `stockpile_layers`,
  domain/kernel enrolment 42 -> 43 (`stockpile`), frame witness enrolment 105 -> 106 (`stockpile.py`).

W09 and W14 widen `berries` and `power_markers` without changing any frozen structure width. Everything else
(ChanceInputs, finite-law coordinates, Baton suspension fields, the conditioned key, the planners' stream declarations,
the native wire) is unchanged.

PLACEHOLDERS (None): the structural commit and the step digests exist only after the commit. The tests that need them FAIL
while they are None; nothing here is computed or guessed. Git-history tests follow the wave-1 rule: without history they
skip, and POKEZERO_REQUIRE_GIT_HISTORY=1 makes that a failure.
"""
import ast
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
# Modules only (never TestCase classes), so the earlier waves' tests are not re-collected here.
import test_gpu_engine_gen3_int_wave1_manifest as manifest  # noqa: E402
import test_gpu_engine_gen3_int_wave2_manifest as wave2  # noqa: E402
import test_gpu_engine_gen3_int_wave3_manifest as wave3  # noqa: E402
from tests import _source_pins as pins  # noqa: E402  (stdlib only)

DIGEST_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave4_manifest --print-digests'

# =====================================================================================================================
# PLACEHOLDERS, installed at the reviewer-gated pin step.
WAVE4_STRUCTURAL_COMMIT = '3de31269dcbae925543a671f4c3bbbae9c00ced6'     # the ONE first-parent commit after WAVE4_BASE_COMMIT that carries wave 4
FROZEN_W4_STEP_DIGESTS = {
    'W12': '8644c972079e1ffc52cafb169947e9a0944565e4bbf4bdde412dbdd75e6aab2d',
    'W16': '4d59fa052932ea2833f0f864d404a9e35b79f382fa98f74d089b4edf87f0a92d',
}     # DIGEST_COMMAND output (re-pinned after PR #2155 squash merge onto main as 3de31269dc)
# =====================================================================================================================

WAVE4_BASE_COMMIT = '08140498e9'   # the wave-3 head on origin/main that wave 4 is merged onto
CANDIDATE_ENV = 'POKEZERO_WAVE4_CANDIDATE'

ORDER = ('W16',)      # W09 berries & W14 power_markers already sat on MoveTable 41-42; W16 appends MoveTable 45 & BattleState 90
DELTAS = {
    'W16': {'battle_state': ('stockpile_layers',), 'move_table': ('stockpile',),
            'storage_generations': ('stockpile_layers',)},
}
STEP_WIDTHS = {'W12': (90, 45), 'W16': (91, 46)}     # (BattleState, MoveTable)
MODULES = {'W16': 'stockpile'}
ALL_WAVE4_MODULES = ('berries', 'power_markers', 'stockpile')
MODULE_IMPORTS = {'berries': {'mechanics'}, 'power_markers': {'mechanics'}, 'stockpile': set()}
DOMAIN_COUNTS = {'W12': 42, 'W16': 43}
WITNESS_COUNTS = {'W12': 105, 'W16': 106}
POST_W4_MODULES = ('locked_moves', 'two_turn', 'restrictions', 'party_order', 'special_damage', 'item_transfer', 'copy_moves', 'reflect_steal', 'caller_wire', 'callers')      # enrolled after wave 4 (waves 5..13)
ENROLLED_DOMAIN_COUNT, ENROLLED_WITNESS_COUNT = 53, 116
STEPS = ('W12', *ORDER)
BASE = wave3.W3_LAYOUT
LAYOUTS = dict(zip(STEPS, manifest.forward(BASE, ORDER, DELTAS)))
W16_LAYOUT = LAYOUTS['W16']
ADDED_CODES = {'INVALID_STOCKPILE_LAYERS': ('future_state.py',), 'STOCKPILE_UNREPRESENTED': ('future_state.py',)}


def prefix_layout4(layout, target=None):
    """The part of a later layout that W16 declared: each appendable structure must BEGIN with target's and is cut
    to that length; an invariant must be equal whole. An edit inside the prefix raises LayoutError."""
    target = W16_LAYOUT if target is None else target
    out = {}
    for key in wave3.W3_STRUCTURES:
        present, want = tuple(layout[key]), tuple(target[key])
        if (present != want) if key in manifest.INVARIANT else (present[:len(want)] != want):
            raise manifest.LayoutError(f'{key}: the tree does not keep the W16 layout {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def w16_prefix_at(rev):
    layout = wave3.extract3(lambda path: wave2.show(rev, path))
    return {key: tuple(layout[key])[:len(W16_LAYOUT[key])] for key in wave3.W3_STRUCTURES}


def candidate_rev(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get(CANDIDATE_ENV) or 'HEAD'


def live_layout():
    return prefix_layout4(wave3.extract3(manifest.read_tree))


def tree_problems(read, step='W16'):
    """One tree against the declared layout of `step`: forward, latest first on the W16 prefix, and the planners' mirror."""
    steps = ORDER[:STEPS.index(step)]
    try:
        layout = prefix_layout4(wave3.extract3(read), LAYOUTS[step])
    except wave2._READ_ERRORS as error:
        return [f'unreadable structure: {error!r}']
    problems = manifest.chain_problems(BASE, layout, steps, DELTAS)
    if layout != LAYOUTS[step]:
        problems.append(f'layout differs from the declared one in {manifest.layout_diff(layout, LAYOUTS[step])}')
    return problems + wave2.mirror_problems(read(manifest.PLANNER), read(manifest.PLANNER_D))


def storage_problems(text):
    """STATE_SCHEMAS through W16 (later generations are Wave 5+'s): W16's 91 fields right after W12's 90; stockpile_layers on no older generation."""
    problems = []
    try:
        generations = manifest.storage_layout(text)[1]
        accepted = manifest.accepted_storage_sets(text)
    except wave2._READ_ERRORS as error:
        return [f'unreadable STATE_SCHEMAS: {error!r}']
    w16_gens = LAYOUTS['W16']['storage_generations']
    if generations[:len(w16_gens)] != w16_gens:
        problems.append(f'generations {generations[:len(w16_gens)]!r} are not the declared ones')
    through = len(w16_gens) + 1
    w16_accepted = accepted[:through]
    if len(w16_accepted) < 2 or w16_accepted[-1] != frozenset(LAYOUTS['W16']['battle_state']):
        problems.append("the W16 accepted field set is not W16's 91 fields")
    if len(w16_accepted) < 2 or w16_accepted[-2] != frozenset(BASE['battle_state']):
        problems.append("the one before it is not W12's 90 fields")
    for older in w16_accepted[:-1]:
        if 'stockpile_layers' in older:
            problems.append(f'stockpile_layers is on an older generation ({len(older)} fields)')
    for name in sorted(w16_accepted[-1]):
        partial = w16_accepted[-1] - {name}
        if (partial in accepted) != (name == 'stockpile_layers'):
            problems.append(f'the W16 set without {name} is wrongly (not) accepted')
    return problems


def step_records():
    records, previous = [], wave3.FROZEN_W3_STEP_DIGESTS['W12']
    for step in STEPS:
        layout = LAYOUTS[step]
        body = {'wave': 4, 'step': step, 'commit': WAVE4_BASE_COMMIT if step == 'W12' else WAVE4_STRUCTURAL_COMMIT,
                'predecessor': previous, 'layout': {k: list(v) for k, v in layout.items()},
                'partitions': manifest.partition_summary(layout),
                'conditioned_identity': manifest.conditioned_identity(layout)}
        previous = manifest.digest(body)
        records.append({**body, 'digest': previous})
    return records


def function_code(text, name):
    """A top-level function's AST without its docstring."""
    node = manifest.top_level(text, ast.FunctionDef, name)
    if ast.get_docstring(node, clean=False) is not None:
        node.body = node.body[1:]
    return ast.dump(node)


class LayoutTests(unittest.TestCase):
    def test_the_declared_deltas_match_post_w3_enrolment(self):
        self.assertEqual(tuple(MODULES[s] for s in ORDER) + POST_W4_MODULES, wave3.POST_W3_MODULES)
        self.assertEqual(wave3.prefix_layout3(live_layout()), wave3.W3_LAYOUT)

    def test_every_step_has_its_declared_widths_and_positions(self):
        for step, widths in STEP_WIDTHS.items():
            with self.subTest(step=step):
                layout = LAYOUTS[step]
                self.assertEqual((len(layout['battle_state']), len(layout['move_table'])), widths)
        live = live_layout()
        self.assertEqual(live['move_table'][39:], ('multihit', 'held_extra', 'power_markers', 'berries',
                                                   'future_attack', 'gated_moves', 'stockpile'))
        self.assertEqual(live['battle_state'][81:],
                         ('random_power_draws', 'residual_tie_draws', 'multihit_draws', 'future_counter', 'future_move',
                          'future_damage', 'future_source', 'delayed_accuracy_draws', 'active_move_actions',
                          'stockpile_layers'))

    def test_the_live_tree_composes_forward_and_reconstructs_every_step_latest_first(self):
        live = live_layout()
        self.assertEqual(manifest.chain_problems(BASE, live, ORDER, DELTAS), [])
        self.assertEqual(dict(zip(STEPS, manifest.latest_first(live, ORDER, DELTAS))), LAYOUTS)
        self.assertEqual(tree_problems(manifest.read_tree), [])

    def test_only_the_three_declared_structures_move(self):
        moved = {key for delta in DELTAS.values() for key in delta}
        self.assertEqual(moved, {'move_table', 'battle_state', 'storage_generations'})
        live = live_layout()
        for key in wave3.W3_STRUCTURES:
            if key not in moved:
                with self.subTest(unchanged=key):
                    self.assertEqual(live[key], BASE[key])
        self.assertEqual((len(live['chance_inputs']), live['chance_inputs'][-1]), (12, 'delayed_accuracy'))

    def test_every_intermediate_layout_is_complete_storage(self):
        oldest = manifest.storage_layout(manifest.read_tree(manifest.STORAGE))[0]
        for step in STEPS:
            with self.subTest(step=step):
                self.assertTrue(manifest.storage_complete(LAYOUTS[step], oldest))
                again = {k: tuple(v) for k, v in json.loads(manifest.canonical(LAYOUTS[step])).items()}
                self.assertEqual(again, LAYOUTS[step])


class NegativeTests(unittest.TestCase):
    def test_every_other_order_is_rejected(self):
        live = live_layout()
        self.assertEqual(manifest.chain_problems(BASE, live, ORDER, DELTAS), [])     # control
        for order in itertools.permutations(ORDER):
            if order != ORDER:
                with self.subTest(order=order):
                    self.assertNotEqual(manifest.chain_problems(BASE, live, order, DELTAS), [])

    def test_every_dropped_edit_and_step_is_rejected(self):
        live = live_layout()
        for step in ORDER:
            with self.subTest(dropped_step=step):
                order = tuple(s for s in ORDER if s != step)
                self.assertNotEqual(manifest.chain_problems(BASE, live, order, DELTAS), [])
            for key in DELTAS[step]:
                with self.subTest(step=step, dropped=key):
                    fewer = {**DELTAS, step: {k: v for k, v in DELTAS[step].items() if k != key}}
                    self.assertNotEqual(manifest.chain_problems(BASE, live, ORDER, fewer), [])

    def test_an_undeclared_append_or_swap_is_rejected(self):
        live = live_layout()
        for key in wave3.W3_STRUCTURES:
            with self.subTest(append=key):
                changed = {**live, key: (*live[key], 'an_undeclared_append')}
                self.assertNotEqual(manifest.chain_problems(BASE, changed, ORDER, DELTAS), [])
        for key in ('battle_state', 'move_table'):
            with self.subTest(swap=key):
                changed = {**live, key: (*live[key][:-2], live[key][-1], live[key][-2])}
                self.assertNotEqual(manifest.chain_problems(BASE, changed, ORDER, DELTAS), [])

    def test_planted_source_edits_are_rejected(self):
        for name, path, old, new in (
                ('leaf renamed', manifest.STATE, '    stockpile_layers: jax.Array', '    stockpile_layerz: jax.Array'),
                ('berries row dropped', manifest.TRANSITION, '    berries: berries.BerryTable | None = None\n', ''),
                ('markers row dropped', manifest.TRANSITION,
                 '    power_markers: power_markers.PowerMarkerTable | None = None\n', ''),
                ('stockpile row dropped', manifest.TRANSITION,
                 '    stockpile: stockpiling.StockpileTable | None = None\n', '')):
            with self.subTest(edit=name):
                self.assertNotEqual(tree_problems(wave2.mutated_reader(path, old, new)), [])


class StorageTests(unittest.TestCase):
    def test_the_generations(self):
        text = manifest.read_tree(manifest.STORAGE)
        self.assertEqual(storage_problems(text), [])
        constants = manifest.module_constants(text)
        self.assertEqual((constants['STOCKPILE_FIELDS'], constants['STOCKPILE_MAX_LAYERS']), (('stockpile_layers',), 3))
        self.assertEqual(manifest.module_constants(manifest.read_tree('gpu_engine/stockpile.py'))['MAX_LAYERS'], 3)

    def test_planted_edits_are_rejected(self):
        text = manifest.read_tree(manifest.STORAGE)
        for old, new in (('PRE_LOCK_FIELDS, PRE_STOCKPILE_FIELDS,', 'PRE_LOCK_FIELDS,'),
                         ("STOCKPILE_FIELDS = ('stockpile_layers',)", "STOCKPILE_FIELDS = ('stockpile_layers', 'extra')"),
                         ('PRE_STOCKPILE_FIELDS = PRE_ACTIVE_MOVE_ACTIONS_FIELDS | frozenset(ACTIVE_MOVE_ACTIONS_FIELDS)',
                          "PRE_STOCKPILE_FIELDS = PRE_ACTIVE_MOVE_ACTIONS_FIELDS | frozenset(('stockpile_layers',))")):
            with self.subTest(edit=new):
                self.assertEqual(text.count(old), 1)
                self.assertNotEqual(storage_problems(text.replace(old, new)), [])


class PlannerAndRefusalTests(unittest.TestCase):
    def test_the_planners_share_the_spit_up_rule_and_import_no_wave4_module(self):
        a, b = manifest.read_tree(manifest.PLANNER), manifest.read_tree(manifest.PLANNER_D)
        self.assertEqual(function_code(a, '_stockpile_damage'), function_code(b, '_stockpile_damage'))
        for text in (a, b):
            self.assertEqual(wave2.engine_imports(text) & set(ALL_WAVE4_MODULES), frozenset())
            self.assertEqual(text.count('_stockpile_damage(t, move)'), 1)

    def test_the_added_refusals_live_where_declared(self):
        by_file = wave2.tree_codes_by_file()
        found = {code for codes in by_file.values() for code in codes if 'STOCKPILE' in code}
        self.assertEqual(found, set(ADDED_CODES))
        for code, homes in ADDED_CODES.items():
            self.assertEqual(tuple(n for n, codes in by_file.items() if code in codes), homes)


class EnrolmentTests(unittest.TestCase):
    def test_module_lists_and_tables(self):
        before = wave3.W3_DOMAIN_MODULES
        steps = [before]
        for step in ORDER:
            steps.append(tuple(sorted((*steps[-1], MODULES[step]))))
        self.assertEqual({s: len(m) for s, m in zip(STEPS, steps)}, DOMAIN_COUNTS)
        enrolled = tuple(sorted((*steps[-1], *POST_W4_MODULES)))
        for site in wave2.MODULE_LISTS:
            with self.subTest(site=site):
                self.assertEqual(tuple(pins.modules(*site)), enrolled)
        for site in pins.DOMAIN_TABLES:
            with self.subTest(site=site):
                self.assertEqual(tuple(pins.table(*site)), tuple(n + '.py' for n in enrolled))
                self.assertEqual(pins.PIN_COUNTS[site], ENROLLED_DOMAIN_COUNT)
        witness = pins.table(*wave2.WITNESS_TABLE)
        self.assertEqual((len(witness), pins.PIN_COUNTS[wave2.WITNESS_TABLE]), (ENROLLED_WITNESS_COUNT,) * 2)
        self.assertLessEqual({m + '.py' for m in ALL_WAVE4_MODULES}, set(witness))
        for site in wave2.PLANNER_SOURCE_TABLES.values():
            with self.subTest(planner_table=site):
                self.assertEqual({m + '.py' for m in ALL_WAVE4_MODULES} & set(pins.table(*site)), set())

    def test_import_closure(self):
        for module, expected in MODULE_IMPORTS.items():
            with self.subTest(module=module):
                self.assertEqual(wave2.engine_imports(manifest.read_tree(f'gpu_engine/{module}.py')), frozenset(expected))
        self.assertLessEqual(set(ALL_WAVE4_MODULES), wave2.engine_imports(manifest.read_tree(manifest.TRANSITION)))


class DigestTests(unittest.TestCase):
    def test_records_link_to_the_accepted_wave3_digest(self):
        records = step_records()
        self.assertEqual(records[0]['predecessor'], wave3.FROZEN_W3_STEP_DIGESTS['W12'])
        for previous, record in zip(records, records[1:]):
            self.assertEqual(record['predecessor'], previous['digest'])
        self.assertEqual(len({r['digest'] for r in records}), len(STEPS))

    def test_frozen_step_digests(self):
        """PLACEHOLDER: FAILS until the pin step installs WAVE4_STRUCTURAL_COMMIT and DIGEST_COMMAND's output."""
        self.assertIsNotNone(WAVE4_STRUCTURAL_COMMIT, 'PLACEHOLDER NOT INSTALLED: WAVE4_STRUCTURAL_COMMIT')
        self.assertNotIn(None, FROZEN_W4_STEP_DIGESTS.values(), f'PLACEHOLDER NOT INSTALLED: {DIGEST_COMMAND}')
        self.assertEqual({r['step']: r['digest'] for r in step_records()}, FROZEN_W4_STEP_DIGESTS)


def _has_history(candidate):
    try:
        for rev in (WAVE4_BASE_COMMIT, candidate):
            manifest._git('rev-parse', '--verify', '--quiet', rev + '^{commit}')
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


class GitHistoryTests(unittest.TestCase):
    def setUp(self):
        self.candidate = candidate_rev()
        gate = manifest.git_history_gate(_has_history(self.candidate), os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing: {WAVE4_BASE_COMMIT} or {self.candidate} does not resolve here')
        if gate == 'skip':
            self.skipTest('GIT HISTORY REQUIRED (a skip is not evidence)')

    def test_the_base_commit_is_the_complete_w12_layout(self):
        base = manifest._git('rev-parse', WAVE4_BASE_COMMIT + '^{commit}').strip()
        self.assertEqual(tree_problems(lambda path: wave2.show(base, path), step='W12'), [])

    def test_the_one_structural_commit_and_immobility_after_it(self):
        self.assertIsNotNone(WAVE4_STRUCTURAL_COMMIT, 'PLACEHOLDER NOT INSTALLED: WAVE4_STRUCTURAL_COMMIT')
        structural = manifest._git('rev-parse', WAVE4_STRUCTURAL_COMMIT + '^{commit}').strip()
        base = manifest._git('rev-parse', WAVE4_BASE_COMMIT + '^{commit}').strip()
        listed = wave2.first_parent_after(base, self.candidate)
        changed = [rev for previous, rev in zip((base, *listed), listed)
                   if w16_prefix_at(previous) != w16_prefix_at(rev)]
        self.assertEqual(changed, [structural])
        self.assertEqual(tree_problems(lambda path: wave2.show(structural, path)), [])


if __name__ == '__main__':
    if '--print-digests' in sys.argv:
        if WAVE4_STRUCTURAL_COMMIT is None:
            raise SystemExit('WAVE4_STRUCTURAL_COMMIT is None: install the structural commit id first')
        print(json.dumps({r['step']: r['digest'] for r in step_records()}, indent=1))
    else:
        unittest.main()
