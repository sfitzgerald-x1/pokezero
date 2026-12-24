"""Gen 3 wave-5 integration manifest: W06 (M03 locked moves) on the wave-4 head (origin/main 3de31269dc).

The wave-1, wave-2, wave-3 and wave-4 manifests keep their frozen steps. On top of wave 4 (BattleState 91 fields ending
with `stockpile_layers`, MoveTable 46 fields ending with `stockpile`, ChanceInputs 12 fields ending with
`delayed_accuracy`, finite_law 97 coordinates ending with `delayed_accuracy.1:100`), wave 5's structural append is W06:

- W06: MoveTable 46 `locked_moves`, BattleState 91-100 (`locked_move`, `locked_counter`, `locked_aux`, `bide_damage`,
  `bide_source`, `locked_stamp`, `lock_clock`, `charge_stamp`, `recharge_stamp`, `lock_fatigue_draws`), ChanceInputs 12
  `lock_fatigue` ([B,2], bound 4, salt 4358898), finite-law coordinates `lock_fatigue.{0,1}:4` (97 -> 99), Baton
  suspension field `lock_fatigue_draws`, conditioned keyword `saved_lock_fatigue`, saved key field `lock_fatigue_draws`,
  JAX-only chance `lock_fatigue`, storage generation `bide_damage+bide_source+...+recharge_stamp`, domain/kernel
  enrolment 43 -> 44 (`locked_moves`), frame witness enrolment 106 -> 107 (`locked_moves.py`).

PLACEHOLDERS (None): the structural commit and the step digests exist only after the commit. The tests that need them FAIL
while they are None; nothing here is computed or guessed. Git-history tests follow the wave-1 rule: without history they
skip, and POKEZERO_REQUIRE_GIT_HISTORY=1 makes that a failure.
"""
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
import test_gpu_engine_gen3_int_wave4_manifest as wave4  # noqa: E402
from tests import _source_pins as pins  # noqa: E402  (stdlib only)

DIGEST_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave5_manifest --print-digests'

# =====================================================================================================================
# PLACEHOLDERS, installed at the reviewer-gated pin step right after the single structural commit on origin/main.
WAVE5_STRUCTURAL_COMMIT = '7a7a0a8821f08157db8e6128383dc88de937b770'     # PR #2158 on main: the ONE first-parent commit after WAVE5_BASE_COMMIT that carries wave 5
FROZEN_W5_STEP_DIGESTS = {
    'W16': 'af24d017d5c7eafd0ed4ad8a34ab31d2d35d2ef85941c5e5b6c3211c5dde4e53',
    'W06': 'c4cdaf65d85dedf24c6ff66f5842405cb81aa9c33d672e00f9e0d143f84f5bf2',
}     # DIGEST_COMMAND output
# =====================================================================================================================

WAVE5_BASE_COMMIT = '7ce791cf70'   # the wave-4 head on origin/main (PR #2155 merged) that wave 5 is stacked on
CANDIDATE_ENV = 'POKEZERO_WAVE5_CANDIDATE'

W06_LEAVES = ('locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
              'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws')
W06_GENERATION = '+'.join(sorted(W06_LEAVES))

ORDER = ('W06',)
DELTAS = {
    'W06': {
        'battle_state': W06_LEAVES,
        'chance_inputs': ('lock_fatigue',),
        'move_table': ('locked_moves',),
        'coordinates': ('lock_fatigue.0:4', 'lock_fatigue.1:4'),
        'suspension_fields': ('lock_fatigue_draws',),
        'storage_generations': (W06_GENERATION,),
        'complete_key_kwonly': ('saved_lock_fatigue',),
        'key_banks': ('lock_fatigue_draws',),
        'jax_only_chance': ('lock_fatigue',),
    },
}
STEP_WIDTHS = {'W16': (91, 46, 12, 97), 'W06': (101, 47, 13, 99)}   # (BattleState, MoveTable, ChanceInputs, coordinates)
MODULES = {'W06': 'locked_moves'}
ALL_WAVE5_MODULES = ('locked_moves',)
DOMAIN_COUNTS = {'W16': 43, 'W06': 44}
WITNESS_COUNTS = {'W16': 106, 'W06': 107}
POST_W5_MODULES = ('two_turn', 'restrictions', 'party_order', 'special_damage', 'item_transfer', 'copy_moves', 'reflect_steal', 'caller_wire', 'callers')      # enrolled after wave 5 (waves 6..13)
ENROLLED_DOMAIN_COUNT, ENROLLED_WITNESS_COUNT = 53, 116
STEPS = ('W16', *ORDER)
BASE = wave4.W16_LAYOUT
LAYOUTS = dict(zip(STEPS, manifest.forward(BASE, ORDER, DELTAS)))
W06_LAYOUT = LAYOUTS['W06']


def prefix_layout5(layout, target=None):
    """The part of a later layout that W06 declared: each appendable structure must BEGIN with target's and is cut
    to that length; an invariant must be equal whole. An edit inside the prefix raises LayoutError."""
    target = W06_LAYOUT if target is None else target
    out = {}
    for key in wave3.W3_STRUCTURES:
        present, want = tuple(layout[key]), tuple(target[key])
        if (present != want) if key in manifest.INVARIANT else (present[:len(want)] != want):
            raise manifest.LayoutError(f'{key}: the tree does not keep the W06 layout {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def w06_prefix_at(rev):
    layout = wave3.extract3(lambda path: wave2.show(rev, path))
    return {key: tuple(layout[key])[:len(W06_LAYOUT[key])] for key in wave3.W3_STRUCTURES}


def candidate_rev(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get(CANDIDATE_ENV) or 'HEAD'


def live_layout():
    return prefix_layout5(wave3.extract3(manifest.read_tree))


def tree_problems(read, step='W06'):
    """One tree against the declared layout of `step`: forward, latest first on the W06 prefix, and the planners' mirror."""
    steps = ORDER[:STEPS.index(step)]
    try:
        layout = prefix_layout5(wave3.extract3(read), LAYOUTS[step])
    except wave2._READ_ERRORS as error:
        return [f'unreadable structure: {error!r}']
    problems = manifest.chain_problems(BASE, layout, steps, DELTAS)
    if layout != LAYOUTS[step]:
        problems.append(f'layout differs from the declared one in {manifest.layout_diff(layout, LAYOUTS[step])}')
    return problems + wave2.mirror_problems(read(manifest.PLANNER), read(manifest.PLANNER_D))


def storage_problems(text):
    """STATE_SCHEMAS through W06 (later generations are Wave 6+'s): W06's 101 fields right after W16's 91; no lock leaf on older."""
    problems = []
    try:
        generations = manifest.storage_layout(text)[1]
        accepted = manifest.accepted_storage_sets(text)
    except wave2._READ_ERRORS as error:
        return [f'unreadable STATE_SCHEMAS: {error!r}']
    w06_gens = W06_LAYOUT['storage_generations']
    if generations[:len(w06_gens)] != w06_gens:
        problems.append(f'generations {generations[:len(w06_gens)]!r} are not the declared ones')
    through = len(w06_gens) + 1
    w06_accepted = accepted[:through]
    if len(w06_accepted) < 2 or w06_accepted[-1] != frozenset(W06_LAYOUT['battle_state']):
        problems.append("the W06 accepted field set is not W06's 101 fields")
    if len(w06_accepted) < 2 or w06_accepted[-2] != frozenset(BASE['battle_state']):
        problems.append("the one before it is not W16's 91 fields")
    for older in w06_accepted[:-1]:
        if set(W06_LEAVES) & older:
            problems.append(f'W06 lock leaf on an older generation ({len(older)} fields)')
    for name in W06_LEAVES:
        if (w06_accepted[-1] - {name}) in accepted:
            problems.append(f'partial W06 set without {name} is wrongly accepted')
    return problems


def step_records():
    records, previous = [], wave4.FROZEN_W4_STEP_DIGESTS['W16']
    for step in STEPS:
        layout = LAYOUTS[step]
        body = {'wave': 5, 'step': step, 'commit': WAVE5_BASE_COMMIT if step == 'W16' else WAVE5_STRUCTURAL_COMMIT,
                'predecessor': previous, 'layout': {k: list(v) for k, v in layout.items()},
                'partitions': manifest.partition_summary(layout),
                'conditioned_identity': manifest.conditioned_identity(layout)}
        previous = manifest.digest(body)
        records.append({**body, 'digest': previous})
    return records


class LayoutTests(unittest.TestCase):
    def test_the_declared_deltas_match_post_w4_enrolment(self):
        self.assertEqual(tuple(MODULES[s] for s in ORDER) + POST_W5_MODULES, wave4.POST_W4_MODULES)
        self.assertEqual(wave4.prefix_layout4(live_layout()), BASE)

    def test_every_step_has_its_declared_widths_and_positions(self):
        for step, widths in STEP_WIDTHS.items():
            with self.subTest(step=step):
                layout = LAYOUTS[step]
                self.assertEqual((len(layout['battle_state']), len(layout['move_table']),
                                  len(layout['chance_inputs']), len(layout['coordinates'])), widths)
        live = live_layout()
        self.assertEqual(live['move_table'][45:], ('stockpile', 'locked_moves'))
        self.assertEqual(live['battle_state'][90:], ('stockpile_layers', *W06_LEAVES))
        self.assertEqual(live['chance_inputs'][10:], ('multihit', 'delayed_accuracy', 'lock_fatigue'))

    def test_the_live_tree_composes_forward_and_reconstructs_every_step_latest_first(self):
        live = live_layout()
        self.assertEqual(manifest.chain_problems(BASE, live, ORDER, DELTAS), [])
        self.assertEqual(dict(zip(STEPS, manifest.latest_first(live, ORDER, DELTAS))), LAYOUTS)
        self.assertEqual(tree_problems(manifest.read_tree), [])
        self.assertEqual(storage_problems(manifest.read_tree(manifest.STORAGE)), [])

    def test_every_intermediate_layout_is_complete_storage(self):
        oldest = manifest.storage_layout(manifest.read_tree(manifest.STORAGE))[0]
        for step in STEPS:
            with self.subTest(step=step):
                self.assertTrue(manifest.storage_complete(LAYOUTS[step], oldest))
                again = {k: tuple(v) for k, v in json.loads(manifest.canonical(LAYOUTS[step])).items()}
                self.assertEqual(again, LAYOUTS[step])


class EnrolmentTests(unittest.TestCase):
    def test_module_lists_and_tables(self):
        w4_modules = tuple(sorted((*wave3.W3_DOMAIN_MODULES, *wave4.MODULES.values())))
        w5_modules = tuple(sorted((*w4_modules, *ALL_WAVE5_MODULES)))
        enrolled = tuple(sorted((*w5_modules, *POST_W5_MODULES)))
        self.assertEqual((len(w4_modules), len(w5_modules)), (DOMAIN_COUNTS['W16'], DOMAIN_COUNTS['W06']))
        for site in wave2.MODULE_LISTS:
            with self.subTest(site=site):
                self.assertEqual(tuple(pins.modules(*site)), enrolled)
        for site in pins.DOMAIN_TABLES:
            with self.subTest(site=site):
                self.assertEqual(tuple(pins.table(*site)), tuple(n + '.py' for n in enrolled))
                self.assertEqual(pins.PIN_COUNTS[site], ENROLLED_DOMAIN_COUNT)
        witness = pins.table(*wave2.WITNESS_TABLE)
        self.assertEqual((len(witness), pins.PIN_COUNTS[wave2.WITNESS_TABLE]), (ENROLLED_WITNESS_COUNT,) * 2)
        self.assertIn('locked_moves.py', set(witness))


class DigestTests(unittest.TestCase):
    def test_records_link_to_the_accepted_wave4_digest(self):
        records = step_records()
        self.assertEqual(records[0]['predecessor'], wave4.FROZEN_W4_STEP_DIGESTS['W16'])
        for previous, record in zip(records, records[1:]):
            self.assertEqual(record['predecessor'], previous['digest'])
        self.assertEqual(len({r['digest'] for r in records}), len(STEPS))

    def test_frozen_step_digests(self):
        """PLACEHOLDER: FAILS until the pin step installs WAVE5_STRUCTURAL_COMMIT and DIGEST_COMMAND's output."""
        self.assertIsNotNone(WAVE5_STRUCTURAL_COMMIT, 'PLACEHOLDER NOT INSTALLED: WAVE5_STRUCTURAL_COMMIT')
        self.assertNotIn(None, FROZEN_W5_STEP_DIGESTS.values(), f'PLACEHOLDER NOT INSTALLED: {DIGEST_COMMAND}')
        self.assertEqual({r['step']: r['digest'] for r in step_records()}, FROZEN_W5_STEP_DIGESTS)


def _has_history(candidate):
    try:
        for rev in (WAVE5_BASE_COMMIT, candidate):
            manifest._git('rev-parse', '--verify', '--quiet', rev + '^{commit}')
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


class GitHistoryTests(unittest.TestCase):
    def setUp(self):
        self.candidate = candidate_rev()
        gate = manifest.git_history_gate(_has_history(self.candidate), os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing: {WAVE5_BASE_COMMIT} or {self.candidate} does not resolve here')
        if gate == 'skip':
            self.skipTest('GIT HISTORY REQUIRED (a skip is not evidence)')

    def test_the_base_commit_is_the_complete_w16_layout(self):
        base = manifest._git('rev-parse', WAVE5_BASE_COMMIT + '^{commit}').strip()
        self.assertEqual(tree_problems(lambda path: wave2.show(base, path), step='W16'), [])

    def test_the_one_structural_commit_and_immobility_after_it(self):
        self.assertIsNotNone(WAVE5_STRUCTURAL_COMMIT, 'PLACEHOLDER NOT INSTALLED: WAVE5_STRUCTURAL_COMMIT')
        structural = manifest._git('rev-parse', WAVE5_STRUCTURAL_COMMIT + '^{commit}').strip()
        base = manifest._git('rev-parse', WAVE5_BASE_COMMIT + '^{commit}').strip()
        listed = wave2.first_parent_after(base, self.candidate)
        changed = [rev for previous, rev in zip((base, *listed), listed)
                   if w06_prefix_at(previous) != w06_prefix_at(rev)]
        self.assertEqual(changed, [structural])
        self.assertEqual(tree_problems(lambda path: wave2.show(structural, path)), [])


if __name__ == '__main__':
    if '--print-digests' in sys.argv:
        if WAVE5_STRUCTURAL_COMMIT is None:
            raise SystemExit('WAVE5_STRUCTURAL_COMMIT is None: install the structural commit id first')
        print(json.dumps({r['step']: r['digest'] for r in step_records()}, indent=1))
    else:
        unittest.main()
