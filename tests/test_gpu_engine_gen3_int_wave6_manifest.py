"""Gen 3 wave-6 integration manifest: the W06 -> wave-6 step (W07 two-turn moves, W19 flavour / healing berries, W23 Rain
Dish) stacked on the wave-5 head (W06 M03 locked moves).

The wave-1 through wave-5 manifests verify the unchanged prefixes through K, W05, W12, W16 and W06. This module declares
the ONE delta after W06 and checks that the live tree is exactly W06 + that delta, forward and latest-first:

- W07: MoveTable 47 `two_turn`, 48 `move_targets`; domain/kernel enrolment 44 -> 45 (`two_turn`), frame witness enrolment
  107 -> 108 (`two_turn.py`); no stream, no state leaf;
- W19: ChanceInputs 13 `item_pick` ([B,2], bound 60, salt 4123105); BattleState 101 `nature`, 102 `item_pick_draws`, one
  storage generation (`item_pick_draws+nature`); finite-law coordinates `item_pick.0:60`, `item_pick.1:60` (99 -> 101),
  last; the saved bank in SUSPENSION_FIELDS, in _complete_key (`saved_item_pick`, keyword-only, no default), in
  saved_key_fields and in JAX_ONLY_CHANCE; NATIVE_STEP_CHANCE, the capsule wire and _complete_key's positional parameters
  are unchanged (invariants of every wave);
- W23: no structure of these (EntryTable.rain_dish is checked in tests/test_gpu_engine_gen3_w23.py).

PLACEHOLDERS (None): the structural commit and the step digests exist only after the single linear structural commit on
origin/main. Nothing here is invented or guessed.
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
import test_gpu_engine_gen3_int_wave1_manifest_supplement as supplement  # noqa: E402
import test_gpu_engine_gen3_int_wave2_manifest as wave2  # noqa: E402
import test_gpu_engine_gen3_int_wave3_manifest as wave3  # noqa: E402
import test_gpu_engine_gen3_int_wave4_manifest as wave4  # noqa: E402
import test_gpu_engine_gen3_int_wave5_manifest as wave5  # noqa: E402
from gpu_engine import finite_law  # noqa: E402  (pure Python: no JAX)
from tests import _source_pins as pins  # noqa: E402  (stdlib only)

DIGEST_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave6_manifest --print-digests'

# =====================================================================================================================
# PLACEHOLDERS, installed at the reviewer-gated pin step right after the single structural commit on origin/main.
WAVE6_STRUCTURAL_COMMIT = 'db2c11c0ec631b48976542542e30a94d6dcb77c5'     # PR #2159 on main: the ONE first-parent commit after WAVE6_BASE_COMMIT that carries wave 6
FROZEN_W6_STEP_DIGESTS = {
    'W06': '220963b2b45451e673da14ed3857a0460d616b18bc20ac601c2a622931364b7b',     # does not depend on WAVE6_STRUCTURAL_COMMIT
    'wave6': 'a4c164ff609611335f22b2d3ccafbb18bf8f0c8db4b03b683152daa7546d8873',
}     # DIGEST_COMMAND output
# =====================================================================================================================

WAVE6_BASE_COMMIT = wave5.WAVE5_STRUCTURAL_COMMIT   # the wave-5 head on main (PR #2158) that wave 6 is stacked on
CANDIDATE_ENV = 'POKEZERO_WAVE6_CANDIDATE'

ITEM_PICK_BOUND = 60           # WIRE-RULINGS "W19: I2"
CONFUSION_MODULUS = 4          # the flavour-berry confusion duration 2 + v % 4
ITEM_PICK_COORDINATES = ('item_pick.0:60', 'item_pick.1:60')
W19_LEAVES = ('nature', 'item_pick_draws')
W19_GENERATION = '+'.join(sorted(W19_LEAVES))

WAVE6_DELTA = {
    'battle_state': W19_LEAVES,
    'chance_inputs': ('item_pick',),
    'move_table': ('two_turn', 'move_targets'),
    'coordinates': ITEM_PICK_COORDINATES,
    'suspension_fields': ('item_pick_draws',),
    'storage_generations': (W19_GENERATION,),       # one generation: the two leaves arrive together
    'complete_key_kwonly': ('saved_item_pick',),
    'key_banks': ('item_pick_draws',),
    'jax_only_chance': ('item_pick',),
}
ORDER, DELTAS = ('wave6',), {'wave6': WAVE6_DELTA}
STEPS = ('W06', *ORDER)
BASE = wave5.W06_LAYOUT
LAYOUTS = dict(zip(STEPS, manifest.forward(BASE, ORDER, DELTAS)))
WAVE6_LAYOUT = LAYOUTS['wave6']
ALL_WAVE6_MODULES = ('two_turn',)
POST_W6_MODULES = ('restrictions', 'party_order', 'special_damage', 'item_transfer', 'copy_moves', 'reflect_steal', 'caller_wire', 'callers')
DOMAIN_COUNTS = {'W06': 44, 'wave6': 45}
WITNESS_COUNTS = {'W06': 107, 'wave6': 108}
ENROLLED_DOMAIN_COUNT, ENROLLED_WITNESS_COUNT = 53, 116

# Every named refusal wave 6 adds, and the words that make a code one of the wave's.
WAVE6_REFUSALS = frozenset({
    'I2_NATURE_PROVENANCE_MISSING', 'I2_NATURE_UNKNOWN', 'ITEM_PICK_CONTEXT', 'ITEM_PICK_STREAM_ABSENT',
    'SAVED_ITEM_PICK_NATIVE_UNSUPPORTED', 'MISSING_SAVED_ITEM_PICK_BLOCK', 'INVALID_SAVED_ITEM_PICK_BLOCK',
    'HISTORICAL_I2_NATURE_UNAVAILABLE', 'ORDINARY_NATIVE_ITEM_PICK_CONSUMER',
    'TABLE_GATE_HISTORICAL_SNAPSHOT_I2_NATURE_UNAVAILABLE'})
WAVE6_WORDS = ('ITEM_PICK', 'I2_NATURE')


def prefix_layout6(layout, target=None):
    """The part of a later layout that wave 6 declared: each appendable structure must BEGIN with target's and is cut
    to that length; an invariant must be equal whole. An edit inside the prefix raises LayoutError."""
    target = WAVE6_LAYOUT if target is None else target
    out = {}
    for key in wave3.W3_STRUCTURES:
        present, want = tuple(layout[key]), tuple(target[key])
        if (present != want) if key in manifest.INVARIANT else (present[:len(want)] != want):
            raise manifest.LayoutError(f'{key}: the tree does not keep the wave-6 layout {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def live_layout():
    return prefix_layout6(wave3.extract3(manifest.read_tree))


def tree_problems(read):
    """The tree of `read` keeps W06 + the wave-6 delta as its prefix, and _complete_key gives no keyword a default."""
    try:
        layout = prefix_layout6(wave3.extract3(read))
        problems = manifest.chain_problems(BASE, layout, ORDER, DELTAS)
        return problems + wave2.complete_key_default_problems(read(manifest.CONDITIONED))
    except wave2._READ_ERRORS as error:
        return [f'unreadable structure: {error!r}']


def step_records():
    records, previous = [], wave5.FROZEN_W5_STEP_DIGESTS['W06']
    for step in STEPS:
        layout = LAYOUTS[step]
        body = {'wave': 6, 'step': step, 'commit': wave5.WAVE5_STRUCTURAL_COMMIT if step == 'W06' else WAVE6_STRUCTURAL_COMMIT,
                'predecessor': previous, 'layout': {k: list(v) for k, v in layout.items()},
                'partitions': manifest.partition_summary(layout),
                'conditioned_identity': manifest.conditioned_identity(layout)}
        previous = manifest.digest(body)
        records.append({**body, 'digest': previous})
    return records


# (name, file, old text, new text): each must make tree_problems non-empty.
MUTATIONS = (
    ('BattleState nature renamed', manifest.STATE, '    nature: jax.Array ', '    naturx: jax.Array '),
    ('BattleState item_pick_draws renamed', manifest.STATE, '    item_pick_draws: jax.Array ',
     '    item_pick_drawz: jax.Array '),
    ('ChanceInputs item_pick renamed', manifest.TRANSITION, '    item_pick: jax.Array | None = None',
     '    item_pix: jax.Array | None = None'),
    ('MoveTable move_targets dropped', manifest.TRANSITION, '    move_targets: "MoveTargets | None" = None\n', ''),
    ('MoveTable two_turn renamed', manifest.TRANSITION, '    two_turn: two_turn_rules.TwoTurnTable | None = None',
     '    two_turm: two_turn_rules.TwoTurnTable | None = None'),
    ('a finite-law coordinate dropped', manifest.FINITE_LAW,
     '(f"item_pick.{side}", ITEM_PICK_BOUND) for side in range(2)', '(f"item_pick.{side}", ITEM_PICK_BOUND) for side in range(1)'),
    ('the finite-law bound changed', manifest.FINITE_LAW, 'ITEM_PICK_BOUND = 60\n', 'ITEM_PICK_BOUND = 61\n'),
    ('Baton suspension leaf dropped', manifest.BATON, "'lock_fatigue_draws','item_pick_draws','quick_claw_draw','held_extra_draws','crit_third_draws','conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')\n", "'lock_fatigue_draws','quick_claw_draw','held_extra_draws','crit_third_draws','conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')\n"),
    ('storage generation merged into W06', manifest.STORAGE,
     'PRE_ITEM_PICK_FIELDS, PRE_LOCK_FIELDS,', 'PRE_LOCK_FIELDS,'),
    ('_complete_key keyword defaulted', manifest.CONDITIONED, 'saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy):',
     'saved_lock_fatigue, saved_item_pick=None, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy):'),
    ('saved mapping keys a bank twice', manifest.CONDITIONED, 'SAVED_ITEM_PICK: saved_item_pick,\n',
     'SAVED_MULTIHIT: saved_item_pick,\n'),
    ('JAX-only item_pick dropped', manifest.ORDINARY, "'delayed_accuracy','lock_fatigue',\n    'item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')",
     "'delayed_accuracy','lock_fatigue',\n    'quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')"),
    ('native step chance widened', manifest.ORDINARY,
     "NATIVE_STEP_CHANCE = ('draws','phazing','secondary','sleep_talk','entry_ties','initial_tie')",
     "NATIVE_STEP_CHANCE = ('draws','phazing','secondary','sleep_talk','entry_ties','initial_tie','item_pick')"),
)


class LayoutTests(unittest.TestCase):

    def test_live_tree_is_w06_plus_the_wave6_delta_forward_and_reverse(self):
        layout = live_layout()
        self.assertEqual(manifest.layout_diff(layout, WAVE6_LAYOUT), [])
        self.assertEqual(manifest.chain_problems(BASE, layout, ORDER, DELTAS), [])
        self.assertEqual(manifest.latest_first(layout, ORDER, DELTAS)[0], BASE)
        self.assertEqual(wave5.prefix_layout5(layout), BASE)
        self.assertEqual(tree_problems(manifest.read_tree), [])

    def test_positions_and_sizes(self):
        layout = live_layout()
        self.assertEqual({key: len(layout[key]) for key in ('battle_state', 'chance_inputs', 'move_table', 'coordinates')},
                         {'battle_state': 103, 'chance_inputs': 14, 'move_table': 49, 'coordinates': 101})
        self.assertEqual([layout['battle_state'].index(n) for n in ('nature', 'item_pick_draws')], [101, 102])
        self.assertEqual(layout['chance_inputs'].index('item_pick'), 13)
        self.assertEqual([layout['move_table'].index(n) for n in ('two_turn', 'move_targets')], [47, 48])
        self.assertEqual(layout['coordinates'][99:], ITEM_PICK_COORDINATES)

    def test_the_storage_generations_reach_the_whole_battle_state(self):
        text = manifest.read_tree(manifest.STORAGE)
        layout = live_layout()
        self.assertTrue(manifest.storage_complete(layout, manifest.storage_layout(text)[0]))
        self.assertIn(frozenset(WAVE6_LAYOUT['battle_state']), manifest.accepted_storage_sets(text))

    def test_the_wave5_prefix_is_a_no_op_on_the_w06_layout_and_cuts_the_live_one(self):
        self.assertEqual(wave5.prefix_layout5(BASE), BASE)
        self.assertEqual(wave5.prefix_layout5(live_layout()), BASE)


class EnrolmentTests(unittest.TestCase):
    def test_module_lists_and_tables(self):
        self.assertEqual(ALL_WAVE6_MODULES + POST_W6_MODULES, wave5.POST_W5_MODULES)
        w5_modules = tuple(sorted((*wave3.W3_DOMAIN_MODULES, *wave4.MODULES.values(), *wave5.ALL_WAVE5_MODULES)))
        w6_modules = tuple(sorted((*w5_modules, *ALL_WAVE6_MODULES)))
        enrolled = tuple(sorted((*w6_modules, *POST_W6_MODULES)))
        self.assertEqual((len(w5_modules), len(w6_modules), len(enrolled)),
                         (DOMAIN_COUNTS['W06'], DOMAIN_COUNTS['wave6'], ENROLLED_DOMAIN_COUNT))
        for site in wave2.MODULE_LISTS:
            with self.subTest(site=site):
                self.assertEqual(tuple(pins.modules(*site)), enrolled)
        for site in pins.DOMAIN_TABLES:
            with self.subTest(site=site):
                self.assertEqual(tuple(pins.table(*site)), tuple(n + '.py' for n in enrolled))
                self.assertEqual(pins.PIN_COUNTS[site], ENROLLED_DOMAIN_COUNT)
        witness = pins.table(*wave2.WITNESS_TABLE)
        self.assertEqual((len(witness), pins.PIN_COUNTS[wave2.WITNESS_TABLE]), (ENROLLED_WITNESS_COUNT,) * 2)
        self.assertIn('two_turn.py', set(witness))


class NegativeTests(unittest.TestCase):

    def test_every_dropped_name_is_rejected(self):
        layout = live_layout()
        for key, names in WAVE6_DELTA.items():
            for drop in range(len(names)):
                kept = names[:drop] + names[drop + 1:]
                delta = {k: v for k, v in WAVE6_DELTA.items() if k != key}
                if kept:
                    delta[key] = kept
                with self.subTest(key=key, dropped=names[drop]):
                    self.assertNotEqual(manifest.chain_problems(BASE, layout, ORDER, {'wave6': delta}), [])

    def test_an_undeclared_append_or_a_swap_is_rejected(self):
        layout = live_layout()
        for key in wave3.W3_STRUCTURES:
            with self.subTest(appended=key):
                mutated = {**layout, key: (*layout[key], 'an_undeclared_append')}
                self.assertNotEqual(manifest.chain_problems(BASE, mutated, ORDER, DELTAS), [])
        for key in WAVE6_DELTA:
            with self.subTest(swapped=key):
                mutated = {**layout, key: (*layout[key][:-2], layout[key][-1], layout[key][-2])}
                self.assertNotEqual(manifest.chain_problems(BASE, mutated, ORDER, DELTAS), [])

    def test_invariants_never_enter_the_delta(self):
        self.assertEqual(set(WAVE6_DELTA) & set(manifest.INVARIANT), set())
        for key in manifest.INVARIANT:
            with self.subTest(key=key), self.assertRaises(manifest.DeltaRefused):
                manifest.apply_delta(BASE, 'wave6', {**WAVE6_DELTA, key: ('item_pick',)})

    def test_planted_source_mutations_are_rejected(self):
        self.assertEqual(tree_problems(manifest.read_tree), [])          # the unmutated control
        for name, path, old, new in MUTATIONS:
            with self.subTest(mutation=name):
                self.assertNotEqual(tree_problems(wave2.mutated_reader(path, old, new)), [])


class PlannerTests(unittest.TestCase):
    """Both planners declare the two coordinates and the one observation, as finite_law registers them."""

    EXTRA = {**supplement.PLANNER_EXTRA, 'ITEM_PICK_BOUND': finite_law.ITEM_PICK_BOUND,
             'ITEM_PICK_CONFUSION_MODULUS': finite_law.ITEM_PICK_CONFUSION_MODULUS}

    def test_tail_and_observation_in_both_planners(self):
        self.assertEqual((finite_law.ITEM_PICK_BOUND, finite_law.ITEM_PICK_CONFUSION_MODULUS),
                         (ITEM_PICK_BOUND, CONFUSION_MODULUS))
        want = (('item_pick.0', 60), ('item_pick.1', 60))
        self.assertEqual(tuple(finite_law.COORDINATES[99:101]), want)
        for path in (manifest.PLANNER, manifest.PLANNER_D):
            with self.subTest(planner=path):
                constants = manifest.module_constants(manifest.read_tree(path), self.EXTRA)
                self.assertEqual(constants['ITEM_PICK_TAIL'], want)
                self.assertEqual(constants['ITEM_PICK_CONFUSION_OBSERVATION'],
                                 finite_law.Observation('modulo', CONFUSION_MODULUS))

    def test_the_observation_is_four_equal_cells_one_per_duration(self):
        cells = finite_law.partition(ITEM_PICK_BOUND, (finite_law.Observation('modulo', CONFUSION_MODULUS),))
        self.assertEqual(len(cells), 4)
        self.assertEqual({cell.mass * 4 for cell in cells}, {1})
        durations = [{2 + v % 4 for v in cell.members} for cell in cells]
        self.assertEqual([len(d) for d in durations], [1] * 4)
        self.assertEqual(sorted(d.pop() for d in durations), [2, 3, 4, 5])


class RefusalTests(unittest.TestCase):

    def test_the_waves_codes_are_exactly_the_declared_ones(self):
        codes = manifest.tree_codes()
        self.assertEqual({c for c in codes if any(word in c for word in WAVE6_WORDS)}, WAVE6_REFUSALS)


class DigestTests(unittest.TestCase):
    def test_records_link_to_the_wave5_digest(self):
        records = step_records()
        self.assertEqual([r['step'] for r in records], list(STEPS))
        self.assertEqual(records[0]['predecessor'], wave5.FROZEN_W5_STEP_DIGESTS['W06'])
        self.assertEqual(records[0]['commit'], WAVE6_BASE_COMMIT)
        self.assertEqual(records[1]['predecessor'], records[0]['digest'])
        self.assertEqual(len({r['digest'] for r in records}), len(STEPS))

    def test_frozen_step_digests(self):
        """PLACEHOLDER: FAILS until the pin step installs WAVE6_STRUCTURAL_COMMIT and DIGEST_COMMAND's output."""
        self.assertIsNotNone(WAVE6_STRUCTURAL_COMMIT, 'PLACEHOLDER NOT INSTALLED: WAVE6_STRUCTURAL_COMMIT')
        self.assertNotIn(None, FROZEN_W6_STEP_DIGESTS.values(), f'PLACEHOLDER NOT INSTALLED: {DIGEST_COMMAND}')
        self.assertEqual({r['step']: r['digest'] for r in step_records()}, FROZEN_W6_STEP_DIGESTS)


def _has_history(candidate):
    try:
        for rev in (WAVE6_BASE_COMMIT, candidate):
            manifest._git('rev-parse', '--verify', '--quiet', rev + '^{commit}')
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


class GitHistoryTests(unittest.TestCase):
    """The wave-5 rule: without history these skip, and POKEZERO_REQUIRE_GIT_HISTORY=1 makes that a failure."""

    def setUp(self):
        self.candidate = os.environ.get(CANDIDATE_ENV) or 'HEAD'
        gate = manifest.git_history_gate(_has_history(self.candidate), os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing: {WAVE6_BASE_COMMIT} or {self.candidate} does not resolve here')
        if gate == 'skip':
            self.skipTest('GIT HISTORY REQUIRED (a skip is not evidence)')

    def test_the_base_commit_is_the_complete_w06_layout(self):
        base = manifest._git('rev-parse', WAVE6_BASE_COMMIT + '^{commit}').strip()
        self.assertEqual(manifest.layout_diff(wave3.extract3(lambda path: wave2.show(base, path)), BASE), [])

    def test_the_one_structural_commit_and_immobility_after_it(self):
        self.assertIsNotNone(WAVE6_STRUCTURAL_COMMIT, 'PLACEHOLDER NOT INSTALLED: WAVE6_STRUCTURAL_COMMIT')
        structural = manifest._git('rev-parse', WAVE6_STRUCTURAL_COMMIT + '^{commit}').strip()
        base = manifest._git('rev-parse', WAVE6_BASE_COMMIT + '^{commit}').strip()
        listed = wave2.first_parent_after(base, self.candidate)

        def layout_at(rev):
            layout = wave3.extract3(lambda path: wave2.show(rev, path))
            return {key: tuple(layout[key])[:len(WAVE6_LAYOUT[key])] for key in wave3.W3_STRUCTURES}
        changed = [rev for previous, rev in zip((base, *listed), listed) if layout_at(previous) != layout_at(rev)]
        self.assertEqual(changed, [structural])
        self.assertEqual(tree_problems(lambda path: wave2.show(structural, path)), [])


if __name__ == '__main__':
    if '--print-digests' in sys.argv:
        if WAVE6_STRUCTURAL_COMMIT is None:
            raise SystemExit('WAVE6_STRUCTURAL_COMMIT is None: install the structural commit id first')
        print(json.dumps({r['step']: r['digest'] for r in step_records()}, indent=1))
    else:
        unittest.main()
