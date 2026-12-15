"""Carry-forward of a qualifying run from its candidate commit to the frozen commit (Git tree entries; tests-only,
allowlisted new tests and additive enrolment rows; everything else refuses by name)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import a2_source_guard_tree_diff as T  # noqa: E402

from gpu_engine import a2_source_guard_run as R  # noqa: E402

TABLE = 'tests/replay_rule_enrolment.py'
POLICY = {'schema': T.POLICY_SCHEMA, 'enrolment_table': TABLE, 'allowed_new_tests': ['tests/test_new.py']}


@unittest.skipUnless(shutil.which('git'), 'needs git')
class CarryForwardTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.git('init', '-q')
        self.git('config', 'user.email', 't@t')
        self.git('config', 'user.name', 't')
        self.write('gpu_engine/executed.py', 'x = 1\n')
        self.write(TABLE, 'ROWS = [\n    "a",\n    "b",\n]\n')
        self.write('tests/test_old.py', 'pass\n')
        self.write('tests/helpers.py', 'h = 1\n')
        self.write('tests/fixtures/data.json', '{}\n')
        self.candidate = self.commit('candidate')

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def git(self, *args):
        return subprocess.run(['git', '-C', self.dir, *args], check=True, capture_output=True, text=True).stdout.strip()

    def write(self, path, text):
        p = Path(self.dir) / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, message):
        self.git('add', '-A')
        self.git('commit', '-q', '--allow-empty', '-m', message)
        return self.git('rev-parse', 'HEAD')

    def decide(self, frozen, policy=POLICY):
        return T.decide(self.dir, self.candidate, frozen, policy)

    def test_an_identical_tree_carries(self):
        self.assertTrue(self.decide(self.commit('same'))['carries'])

    def test_an_allowlisted_new_test_and_added_enrolment_rows_carry_with_recorded_deltas(self):
        self.write('tests/test_new.py', 'pass\n')
        self.write(TABLE, 'ROWS = [\n    "a",\n    "b",\n    "c",\n]\n')
        verdict = self.decide(self.commit('frozen'))
        self.assertTrue(verdict['carries'], verdict)
        kinds = {d['path']: d['kind'] for d in verdict['deltas']}
        self.assertEqual(kinds, {'tests/test_new.py': 'new_test', TABLE: 'enrolment_rows_added'})
        self.assertTrue(all(d['new'][2] for d in verdict['deltas']))

    def refused(self, frozen):
        return self.decide(frozen)['refusals']

    def test_any_change_outside_tests_refuses(self):
        self.write('gpu_engine/executed.py', 'x = 2\n')
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_OUTSIDE_TESTS'])

    def test_an_unlisted_new_test_refuses(self):
        self.write('tests/test_other.py', 'pass\n')
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_UNLISTED_ADDITION'])

    def test_a_modified_test_helper_or_fixture_refuses(self):
        for path in ('tests/test_old.py', 'tests/helpers.py', 'tests/fixtures/data.json'):
            with self.subTest(path=path):
                self.git('checkout', '-q', self.candidate)
                self.write(path, 'changed\n')
                self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_MODIFIED'])

    def test_a_rewritten_or_removed_enrolment_row_refuses(self):
        self.write(TABLE, 'ROWS = [\n    "a",\n    "B",\n]\n')
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'])

    def test_a_deletion_or_rename_refuses(self):
        self.git('mv', 'tests/test_old.py', 'tests/test_new.py')
        self.assertIn('REFUSE_CARRY_DELETION', self.refused(self.commit('f')))

    def test_a_mode_change_refuses(self):
        os.chmod(Path(self.dir) / 'tests/test_old.py', 0o755)
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_TYPE'])

    def test_a_symlink_refuses(self):
        os.symlink('test_old.py', Path(self.dir) / 'tests/test_new.py')
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_TYPE'])

    def test_a_candidate_that_is_not_an_ancestor_refuses(self):
        self.git('checkout', '-q', '--orphan', 'other')
        self.write('x.txt', 'x\n')
        self.assertIn('REFUSE_CARRY_NOT_ANCESTOR', self.refused(self.commit('unrelated')))

    def test_inexact_commits_refuse(self):
        self.assertEqual(T.decide(self.dir, 'HEAD', self.candidate, POLICY)['refusals'], ['REFUSE_CARRY_COMMIT'])

    def test_the_policy_rejects_a_fixture_or_helper_as_an_allowed_new_test(self):
        bad = dict(POLICY, allowed_new_tests=['tests/fixtures/test_x.py'])
        path = Path(self.dir) / 'policy.json'
        path.write_text(__import__('json').dumps(bad))
        with self.assertRaises(ValueError):
            T.load_policy(path)

    def test_the_registered_policy_loads_and_both_files_are_bound_inputs(self):
        T.load_policy()
        self.assertIn('scripts/a2_source_guard_tree_diff.py', R.MANDATORY_INPUTS)
        self.assertIn('gpu_engine/a2_source_guard_carry_forward.json', R.MANDATORY_INPUTS)


if __name__ == '__main__':
    unittest.main()
