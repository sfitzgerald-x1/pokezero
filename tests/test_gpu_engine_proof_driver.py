"""Tests of the shared driver contract (gpu_engine/proof_driver.py; review round 2, sections B and F.G6).

Pure Python: no JAX, no simulator. The only engine sources read are the TEXT of gpu_engine/move_proof.py (its seed,
format and simulator start seed must stay the shared constants) and, for one differential test, the verifier's own
chance-plan parsers (test-only access; production code uses proof_driver.chance_plan_findings).

Standard unittest (the component runner discovers this module with the unittest loader); each former pytest parameter
set is a subTest loop over the same cases in the same order.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import unittest

from gpu_engine import mechanic_proof as mp
from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import proof_driver as pd

ROOT = Path(__file__).resolve().parents[1]
POLICY = {'prefer': [None, None], 'p_move': [0.0, 0.0], 'p_switch': [0.0, 0.0]}


def _scenario(n_lanes=2, steps=2):
    cases = []
    for i in range(n_lanes):
        cases.append({'label': f'tackle.L{i}', 'entries': [], 'teams': [[{'species': 'Jolteon'}], [{'species': 'X'}]],
                      'force': {'draws.0.6': i}, 'script': {0: ['move:tackle', 'move:splash'],
                                                            1: ['move:splash', 'move:splash']}})
        cases[-1]['script'][0][1] = 'move:splash' if i == 0 else 'move:protect'
    return {'name': 'tackle.scripted', 'move': 'tackle', 'lanes': n_lanes, 'steps': steps,
            'policy': copy.deepcopy(POLICY), 'lane_cases': cases}


def _code(test, fn, *args):
    with test.assertRaises(pd.DriverContractError) as exc:
        fn(*args)
    return exc.exception.code


# ---- Module hygiene and shared constants ---------------------------------------------------------------------------------

CANONICAL_VALUES = [{'b': [1, 2], 'a': None}, [1, 'x', {'z': True}], {'k': 'é'}]


class ModuleHygieneTests(unittest.TestCase):
    def test_module_is_standard_library_only(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'proof_driver.py').read_text(encoding='utf-8'))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name.split('.')[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module.split('.')[0] if node.module and node.level == 0 else '.relative')
        self.assertLessEqual(names, {'__future__', 'hashlib', 'json', 're'}, names)

    def test_constants_are_move_proofs(self):
        """Until move_proof imports the shared constants (RESULT.md lists the lines), its literals must equal them."""
        text = (ROOT / 'gpu_engine' / 'move_proof.py').read_text(encoding='utf-8')
        shared = 'proof_driver' in text
        self.assertTrue(f"\nSEED = '{pd.MOVE_PROOF_SEED}'\n" in text or shared)
        self.assertTrue(f"\nFORMAT = '{pd.MOVE_PROOF_FORMAT}'\n" in text or shared)
        self.assertTrue('seed=[1, 2, 3, 4]' in text or 'SIMULATOR_SEED' in text)
        self.assertEqual(pd.SIMULATOR_SEED, (1, 2, 3, 4))

    def test_plan_keys_outcomes_and_coordinate_rule_are_the_verifiers(self):
        self.assertEqual(set(pd.PLAN_KEYS), set(mp.CHANCE_PLAN_KEYS))
        self.assertEqual(pd.PLAN_KEYS, mpv._PLAN_KEYS)
        self.assertEqual(pd.CHANCE_OUTCOMES, mpv.CHANCE_OUTCOMES)
        self.assertEqual(pd.COORDINATE.pattern, mpv._COORDINATE.pattern)

    def test_canonical_bytes_are_mechanic_proofs(self):
        for value in CANONICAL_VALUES:
            with self.subTest(value=value):
                self.assertEqual(pd.canonical_sha256(value), mp.canonical_sha256(value))


# ---- What the digest covers ---------------------------------------------------------------------------------------------

CHOICE_INPUT_CHANGES = [
    lambda s: s.update(name='tackle.other'),
    lambda s: s.update(move='bodyslam'),
    lambda s: s.update(steps=3),
    lambda s: s['policy']['p_move'].__setitem__(0, 0.5),
    lambda s: s.update(opening=[['', 'move:substitute']]),
    lambda s: s['lane_cases'][0]['script'][1].__setitem__(0, 'move:tackle'),
    lambda s: s['lane_cases'][0].update(label='tackle.renamed'),
]


class DigestCoverageTests(unittest.TestCase):
    def test_payload_names_every_choice_input(self):
        payload = pd.driver_payload(_scenario(), 0)
        self.assertEqual(set(payload), {'schema', 'driver_version', 'seed', 'format', 'simulator_seed', 'choice_rules',
                                        'scenario', 'move', 'lane', 'label', 'steps', 'policy', 'opening', 'script'})
        self.assertEqual(payload['format'], pd.MOVE_PROOF_FORMAT)
        self.assertEqual(payload['seed'], pd.MOVE_PROOF_SEED)
        self.assertEqual(payload['simulator_seed'], [1, 2, 3, 4])
        self.assertLessEqual({'fallback', 'replacement_selection', 'switch_resolution'}, set(payload['choice_rules']))
        self.assertEqual(payload['script'], [[0, ['move:tackle', 'move:splash']], [1, ['move:splash', 'move:splash']]])

    def test_every_choice_input_moves_the_digest(self):
        for case, change in enumerate(CHOICE_INPUT_CHANGES):
            with self.subTest(change=case):
                base = _scenario()
                changed = _scenario()
                change(changed)
                self.assertNotEqual(pd.driver_sha256(changed, 0), pd.driver_sha256(base, 0))

    def test_teams_and_force_stay_independent_of_the_driver(self):
        base = _scenario()
        changed = _scenario()
        changed['lane_cases'][0]['teams'][0][0]['species'] = 'Snorlax'
        changed['lane_cases'][0]['force']['draws.0.6'] = 99
        self.assertEqual(pd.driver_sha256(changed, 0), pd.driver_sha256(base, 0))


# ---- Logical lane, batching ---------------------------------------------------------------------------------------------

OUT_OF_RANGE_LANES = [2, 3, -1, True, '0', None]


class LogicalLaneTests(unittest.TestCase):
    def test_physical_padding_and_batch_position_do_not_reseed(self):
        base = _scenario()
        padded = _scenario()
        padded['lanes'] = 64                                   # a batching run pads the physical lane count
        self.assertEqual([pd.driver_sha256(padded, i) for i in range(2)], [pd.driver_sha256(base, i) for i in range(2)])
        # A batch that places the lanes of two scenarios in any physical order keeps each lane's logical ordinal.
        other = _scenario()
        other['name'] = 'tackle.other'
        batch = [(other, 1), (base, 1), (base, 0), (other, 0)]
        digests = {(s['name'], lane): pd.driver_sha256(s, lane) for s, lane in batch}
        self.assertEqual(digests[('tackle.scripted', 0)], pd.driver_sha256(_scenario(), 0))
        self.assertEqual(digests[('tackle.scripted', 1)], pd.driver_sha256(_scenario(), 1))

    def test_renumbering_a_lane_changes_its_digest_and_fails_the_check(self):
        base = _scenario()
        claimed = [pd.driver_sha256(base, i) for i in range(2)]
        renumbered = _scenario()
        renumbered['lane_cases'].reverse()                      # the same cases under swapped logical ordinals
        self.assertNotEqual(pd.driver_sha256(renumbered, 0), claimed[1])    # lane 1's case at ordinal 0 is reseeded
        self.assertEqual(pd.check_driver(base, 1, claimed[1]), claimed[1])
        self.assertEqual(_code(self, pd.check_driver, renumbered, 0, claimed[0]), 'DRIVER_MISMATCH')

    def test_a_lane_outside_its_cases_is_refused_not_aliased(self):
        for lane in OUT_OF_RANGE_LANES:
            with self.subTest(lane=lane):
                self.assertEqual(_code(self, pd.driver_sha256, _scenario(), lane), 'DRIVER_LANE_OUT_OF_RANGE')


# ---- Script keys --------------------------------------------------------------------------------------------------------

SCRIPT_KEY_CASES = [
    ({1: ['move:a', 'move:b'], '1': ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_ALIAS'),
    ({'01': ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_NONCANONICAL'),
    ({'+1': ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_NONCANONICAL'),
    ({' 1': ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_NONCANONICAL'),
    ({'١': ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_NONCANONICAL'),
    ({True: ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_MALFORMED'),
    ({-1: ['move:a', 'move:b']}, 'DRIVER_SCRIPT_KEY_MALFORMED'),
    ({0: ['switch:Linoone', 'move:b']}, 'DRIVER_COMMAND_UNSUPPORTED'),
    ({0: ['move 1', 'move:b']}, 'DRIVER_COMMAND_UNSUPPORTED'),
    ({0: ['move:a']}, 'DRIVER_SCRIPT_MALFORMED'),
    ([['move:a', 'move:b']], 'DRIVER_SCRIPT_MALFORMED'),
]


class ScriptKeyTests(unittest.TestCase):
    def test_int_keys_and_their_json_round_trip_give_one_digest(self):
        base = _scenario()
        round_trip = json.loads(json.dumps(base))
        self.assertTrue(all(type(k) is str for c in round_trip['lane_cases'] for k in c['script']))
        self.assertEqual(pd.driver_sha256(round_trip, 0), pd.driver_sha256(base, 0))
        self.assertEqual(pd.int_script(round_trip['lane_cases'][0]['script']), base['lane_cases'][0]['script'])

    def test_more_than_ten_steps_sort_numerically(self):
        script = {str(k): ['move:splash', 'move:splash'] for k in range(12)}
        self.assertEqual([k for k, _ in pd.canonical_script(script)], list(range(12)))

    def test_script_keys_and_commands_are_canonical_once(self):
        for script, code in SCRIPT_KEY_CASES:
            with self.subTest(script=script, code=code):
                self.assertEqual(_code(self, pd.canonical_script, script), code)

    def test_a_script_step_beyond_the_scenario_is_refused(self):
        s = _scenario(steps=1)
        self.assertEqual(_code(self, pd.driver_sha256, s, 0), 'DRIVER_SCRIPT_BEYOND_STEPS')

    def test_a_malformed_scenario_is_refused_by_name(self):
        for change in (lambda s: s.pop('lane_cases'), lambda s: s.update(policy={'prefer': [None, None]}),
                       lambda s: s.update(steps=0), lambda s: s.update(opening=[['switch:X', '']])):
            s = _scenario()
            change(s)
            self.assertIn(_code(self, pd.driver_sha256, s, 0), ('DRIVER_SCENARIO_MALFORMED', 'DRIVER_COMMAND_UNSUPPORTED'))


# ---- Chance plans: the public API, the G6 initial tie ---------------------------------------------------------------------

def _row(*values):
    return dict(zip(pd.PLAN_KEYS, values))


INITIAL_TIE_ROW = _row(0, 'initial_tie', 'initial_tie', 'initial_tie', 1, 2, None, None)
HIT_ROW = _row(1, 'accuracy', 'accuracy', 'draws.0.6', 0, 100, 95, 'success')


def _codes(force, plan):
    return [c for c, _ in pd.chance_plan_findings(force, plan)]


MALFORMED_INITIAL_TIE_ROWS = [
    _row(1, 'initial_tie', 'initial_tie', 'initial_tie', 1, 2, None, None),          # not at step 0
    _row(0, 'initial_tie', 'initial_tie', 'initial_tie', 1, 3, None, None),          # bound
    _row(0, 'initial_tie', 'move_tie', 'initial_tie', 1, 2, None, None),             # role
    _row(0, 'initial_tie', 'initial_tie', 'initial_tie', 1, 2, 1, 'failure'),        # a threshold
]

DIFFERENTIAL = [
    ({'draws.0.6': 0}, [HIT_ROW]),
    ({'draws.0.6': 1}, [HIT_ROW]),
    ({'draws.0.6': 0, 'draws.0.7': 0}, [HIT_ROW]),
    ({'draws.0.6': 0}, [HIT_ROW, HIT_ROW]),
    ({'draws.0.6': 0}, [_row(1, 'accuracy', 'accuracy', 'draws.0.6', 0, 100, 101, 'success')]),
    ({'draws.0.6': 99}, [_row(1, 'accuracy', 'accuracy', 'draws.0.6', 99, 100, 100, 'failure')]),
    ({'draws.0.6': 100}, [_row(1, 'accuracy', 'accuracy', 'draws.0.6', 100, 100, 95, 'failure')]),
    ({}, [_row(1, 'x', 'x', 'draws.0.8', None, 2, 1, 'success')]),
    ({}, [_row(1, 'x', 'x', 'draws.0.8', None, 2, None, None)]),
    ({'Bad.Coord': 0}, [_row(1, 'accuracy', 'accuracy', 'Bad.Coord', 0, 100, 95, 'success')]),
    ({'draws.0.6': 0}, [_row(1, ' ', 'accuracy', 'draws.0.6', 0, 100, 95, 'success')]),
    ({'draws.0.6': -1}, [_row(1, 'accuracy', 'accuracy', 'draws.0.6', -1, 100, 95, 'success')]),
]


class ChancePlanTests(unittest.TestCase):
    def test_initial_tie_is_the_one_roll_at_step_0(self):
        self.assertEqual(_codes({'initial_tie': 1, 'draws.0.6': 0}, [INITIAL_TIE_ROW, HIT_ROW]), [])
        self.assertTrue(pd.is_initial_tie_row(INITIAL_TIE_ROW))
        self.assertFalse(pd.is_initial_tie_row(HIT_ROW))

    def test_a_malformed_initial_tie_row_is_refused(self):
        for case, row in enumerate(MALFORMED_INITIAL_TIE_ROWS):
            with self.subTest(row=case):
                self.assertIn('INITIAL_TIE_MALFORMED', _codes({'initial_tie': 1}, [row]))

    def test_any_other_roll_at_step_0_is_refused(self):
        row = _row(0, 'move_tie', 'move_tie', 'draws.0.0', 1, 2, None, None)
        self.assertIn('PLAN_STEP_BELOW_1', _codes({'draws.0.0': 1}, [row]))

    def test_coordinates_follow_the_verifier_pattern(self):
        row = _row(1, 'accuracy', 'accuracy', 'Bad.Coord', 0, 100, 95, 'success')
        codes = _codes({'Bad.Coord': 0}, [row])
        self.assertIn('PLAN_COORDINATE_MALFORMED', codes)
        self.assertIn('FORCE_COORDINATE_MALFORMED', codes)

    def test_static_rules_agree_with_the_verifier_away_from_step_0(self):
        """Test-only use of the verifier's private parsers: the public rules accept exactly what it accepts (step >= 1)."""
        for case, (force, plan) in enumerate(DIFFERENTIAL):
            with self.subTest(case=case):
                try:
                    mpv._forced(force, 'force')
                    mpv._parse_chance_plan(plan, force, 'chance_plan')
                    accepted = True
                except Exception:                                           # the verifier's refusal classes
                    accepted = False
                self.assertEqual(pd.chance_plan_findings(force, plan) == [], accepted)


if __name__ == '__main__':
    unittest.main()
