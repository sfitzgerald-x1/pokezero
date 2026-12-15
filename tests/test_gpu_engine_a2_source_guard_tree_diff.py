"""The qualifying-run tree comparison: bound paths must be identical; only added tests and additive enrolment rows may differ."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import a2_source_guard_tree_diff as T  # noqa: E402

from gpu_engine import a2_source_guard_run as R  # noqa: E402


@unittest.skipUnless(shutil.which('git'), 'needs git')
class TreeDiffTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.git('init', '-q')
        self.git('config', 'user.email', 't@t')
        self.git('config', 'user.name', 't')
        self.write('gpu_engine/executed.py', 'x = 1\n')
        self.write('gpu_engine/other.py', 'y = 1\n')
        self.write('tests/enrolment.txt', 'row a\nrow b\n')
        for path in list(R.MANDATORY_READERS.values()) + list(R.MANDATORY_CHECKER.values()) + list(R.MANDATORY_INPUTS):
            self.write(path, path + '\n')
        self.run_commit = self.commit('run')
        self.guard = {'import_closure': {'paths': {'gpu_engine/executed.py': 'h'}}}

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

    def decide(self, frozen):
        return T.decide(self.dir, self.run_commit, frozen, self.guard, ['tests/enrolment.txt'])

    def test_an_identical_tree_counts(self):
        self.assertTrue(self.decide(self.run_commit)['counts'])

    def test_added_tests_and_additive_enrolment_rows_count(self):
        self.write('tests/test_new.py', 'pass\n')
        self.write('tests/enrolment.txt', 'row a\nrow b\nrow c\n')
        verdict = self.decide(self.commit('frozen'))
        self.assertTrue(verdict['counts'], verdict)
        self.assertEqual(verdict['findings']['added_tests'], ['tests/test_new.py'])

    def test_a_changed_executed_path_refuses(self):
        self.write('gpu_engine/executed.py', 'x = 2\n')
        self.assertEqual(self.decide(self.commit('frozen'))['refusals'], ['REFUSE_TREE_BOUND_PATH_CHANGED'])

    def test_a_changed_mandatory_input_refuses(self):
        self.write(R.MANDATORY_INPUTS[0], 'changed\n')
        self.assertEqual(self.decide(self.commit('frozen'))['refusals'], ['REFUSE_TREE_BOUND_PATH_CHANGED'])

    def test_a_changed_unexecuted_source_file_refuses(self):
        self.write('gpu_engine/other.py', 'y = 2\n')
        self.assertEqual(self.decide(self.commit('frozen'))['refusals'], ['REFUSE_TREE_PATH_CHANGED'])

    def test_a_removed_or_rewritten_enrolment_row_refuses(self):
        self.write('tests/enrolment.txt', 'row a\nrow B\n')
        self.assertEqual(self.decide(self.commit('frozen'))['refusals'], ['REFUSE_TREE_ENROLMENT_NOT_ADDITIVE'])

    def test_an_added_file_outside_tests_refuses(self):
        self.write('gpu_engine/new.py', 'z = 1\n')
        self.assertEqual(self.decide(self.commit('frozen'))['refusals'], ['REFUSE_TREE_ADDED_OUTSIDE_TESTS'])

    def test_a_removed_file_refuses(self):
        (Path(self.dir) / 'gpu_engine/other.py').unlink()
        self.assertEqual(self.decide(self.commit('frozen'))['refusals'], ['REFUSE_TREE_PATH_REMOVED'])

    def test_a_run_without_a_recorded_closure_refuses_to_decide(self):
        with self.assertRaises(ValueError):
            T.decide(self.dir, self.run_commit, self.run_commit, {}, [])

    def test_the_closure_records_paths(self):
        closure = R.repo_import_closure()
        self.assertIn('gpu_engine/a2_source_guard_run.py', closure['paths'])


if __name__ == '__main__':
    unittest.main()
