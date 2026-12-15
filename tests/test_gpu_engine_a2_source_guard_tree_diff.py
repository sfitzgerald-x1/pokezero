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
POLICY = {'schema': T.POLICY_SCHEMA, 'enrolment_table': TABLE, 'allowed_new_tests': ['tests/test_new.py'],
          'conversions': [['knocked_off_item', 'gpu_engine/v4_encoder.py']]}
# A policy naming a pull request's files needs that pull request's forge-verified merge commit on every decision, so
# only the pull-request tests use it; every other test decides under the policy without one.
POLICY_PR = dict(POLICY, pr_files={'pull_request': 4242, 'paths': ['tests/replay_rule_witness.py']})
ROWS = """HAND = {
    ('knocked_off_item', 'gpu_engine/v4_encoder.py'): ('wire fold, no rule of its own', 'reason', 'detail'),
    ('knocked_off_item', 'gpu_engine/other.py'): ('wire fold, no rule of its own', 'reason', 'detail'),
}
"""
EXECUTED = {'gpu_engine/executed.py'}


@unittest.skipUnless(shutil.which('git'), 'needs git')
class CarryForwardTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.git('init', '-q')
        self.git('config', 'user.email', 't@t')
        self.git('config', 'user.name', 't')
        self.write('gpu_engine/executed.py', 'x = 1\n')
        self.write(TABLE, ROWS)
        self.write('tests/replay_rule_witness.py', 'w = 1\n')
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

    def decide(self, frozen, policy=POLICY, merge=None, executed=EXECUTED):
        return T.decide(self.dir, self.candidate, frozen, policy, executed, merge)

    def test_an_identical_tree_carries(self):
        self.assertTrue(self.decide(self.commit('same'))['carries'])

    def converted(self, witness="tests.test_new.WitnessTests.test_it", extra_row=True):
        rows = ROWS.replace("'gpu_engine/v4_encoder.py'): ('wire fold, no rule of its own', 'reason', 'detail')",
                            f"'gpu_engine/v4_encoder.py'): ('wire fold, no rule of its own', 'reason', 'detail', {witness!r})")
        if extra_row:
            rows = rows.replace('}\n', "    ('new_rule', 'gpu_engine/new.py'): ('off-model audit', 'r'),\n}\n")
        return rows

    def test_an_allowlisted_new_test_added_rows_and_a_named_conversion_carry_with_recorded_deltas(self):
        self.write('tests/test_new.py', 'pass\n')
        self.write(TABLE, self.converted())
        verdict = self.decide(self.commit('frozen'))
        self.assertTrue(verdict['carries'], verdict)
        kinds = {d['path']: d['kind'] for d in verdict['deltas']}
        self.assertEqual(kinds, {'tests/test_new.py': 'new_test', TABLE: 'enrolment_rows_added_or_converted'})
        self.assertTrue(all(d['new'][2] for d in verdict['deltas']))

    def test_a_conversion_whose_witness_is_missing_at_frozen_refuses(self):
        self.write(TABLE, self.converted(witness='tests.test_absent.X'))
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'])

    def test_an_unnamed_conversion_refuses(self):
        self.write('tests/test_new.py', 'pass\n')
        self.write(TABLE, ROWS.replace("'gpu_engine/other.py'): ('wire fold, no rule of its own', 'reason', 'detail')",
                                       "'gpu_engine/other.py'): ('wire fold, no rule of its own', 'reason', 'detail', 'tests/test_new.py')"))
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'])

    def test_a_conversion_that_changes_an_original_field_refuses(self):
        self.write('tests/test_new.py', 'pass\n')
        self.write(TABLE, self.converted().replace("'reason', 'detail', 'tests", "'REASON', 'detail', 'tests"))
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'])

    def test_a_change_outside_the_rows_refuses(self):
        self.write('tests/test_new.py', 'pass\n')
        self.write(TABLE, '# a new comment\n' + self.converted())
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'])

    def test_a_duplicate_key_refuses(self):
        self.write(TABLE, ROWS.replace('}\n', "    ('knocked_off_item', 'gpu_engine/other.py'): ('x', 'y', 'z'),\n}\n"))
        self.assertEqual(self.refused(self.commit('f')), ['REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'])

    def test_a_pull_request_file_carries_only_at_its_verified_merge_blob(self):
        self.write('tests/replay_rule_witness.py', 'w = 2\n')
        merge = self.commit('Merge pull request #4242 from fork/branch')
        self.assertTrue(self.decide(merge, policy=POLICY_PR, merge=merge)['carries'])
        self.assertEqual(self.decide(merge, policy=POLICY_PR)['refusals'], ['REFUSE_CARRY_PR_BLOB', 'REFUSE_CARRY_PR_IDENTITY'])
        self.write('tests/replay_rule_witness.py', 'w = 3\n')
        later = self.commit('later edit')
        self.assertEqual(self.decide(later, policy=POLICY_PR, merge=merge)['refusals'], ['REFUSE_CARRY_PR_BLOB'])
        self.git('checkout', '-q', merge)
        other = self.commit('Merge pull request #9 from fork/branch')
        self.assertEqual(self.decide(merge, policy=POLICY_PR, merge=other)['refusals'], ['REFUSE_CARRY_PR_IDENTITY'])

    def test_a_permitted_path_the_run_executed_refuses(self):
        self.assertEqual(self.decide(self.commit('same'), executed=EXECUTED | {TABLE})['refusals'],
                         ['REFUSE_CARRY_EXECUTED_PATH'])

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
        self.write(TABLE, ROWS.replace("    ('knocked_off_item', 'gpu_engine/other.py'): ('wire fold, no rule of its own', 'reason', 'detail'),\n", ''))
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
        self.assertEqual(T.decide(self.dir, 'HEAD', self.candidate, POLICY, EXECUTED)['refusals'], ['REFUSE_CARRY_COMMIT'])

    def test_the_policy_rejects_a_fixture_or_helper_as_an_allowed_new_test(self):
        bad = dict(POLICY, allowed_new_tests=['tests/fixtures/test_x.py'])
        path = Path(self.dir) / 'policy.json'
        path.write_text(__import__('json').dumps(bad))
        with self.assertRaises(ValueError):
            T.load_policy(path)

    def test_the_policy_never_carries_a_merge_commit(self):
        bad = dict(POLICY, pr_files={'pull_request': 1, 'merge_commit': 'a' * 40, 'paths': ['tests/x.py']})
        path = Path(self.dir) / 'policy.json'
        path.write_text(__import__('json').dumps(bad))
        with self.assertRaises(ValueError):
            T.load_policy(path)

    def test_the_run_must_have_recorded_what_it_executed(self):
        with self.assertRaises(ValueError):
            T.executed_paths({})
        self.assertIn('gpu_engine/x.py', T.executed_paths({'import_closure': {'paths': {'gpu_engine/x.py': 'h'}}}))

    def test_the_registered_policy_loads_and_both_files_are_bound_inputs(self):
        T.load_policy()
        self.assertIn('scripts/a2_source_guard_tree_diff.py', R.MANDATORY_INPUTS)
        self.assertIn('gpu_engine/a2_source_guard_carry_forward.json', R.MANDATORY_INPUTS)



class ForgeMergeTests(unittest.TestCase):
    """The trusted wrapper's forge step: only a merged pull request with a 40-hex merge commit yields a commit."""

    def fake(self, stdout, returncode=0):
        return lambda *a, **k: subprocess.CompletedProcess(a, returncode, stdout=stdout, stderr='')

    def test_a_merged_pull_request_yields_its_merge_commit_and_the_response_digest(self):
        import a2_source_guard_carry_forward_freeze as F
        body = '{"number": 7, "state": "MERGED", "mergedAt": "2026-12-15T09:00:00Z", "mergeCommit": {"oid": "%s"}}' % ('a' * 40)
        merge, evidence = F.forge_merge(7, run=self.fake(body))
        self.assertEqual(merge, 'a' * 40)
        self.assertEqual(len(evidence['response_sha256']), 64)

    def test_an_open_wrong_or_failed_pull_request_yields_none(self):
        import a2_source_guard_carry_forward_freeze as F
        for body, rc in (('{"number": 7, "state": "OPEN", "mergedAt": null, "mergeCommit": null}', 0),
                         ('{"number": 8, "state": "MERGED", "mergedAt": "t", "mergeCommit": {"oid": "%s"}}' % ('a' * 40), 0),
                         ('', 1), ('not json', 0)):
            with self.subTest(body=body):
                self.assertIsNone(F.forge_merge(7, run=self.fake(body, rc))[0])


if __name__ == '__main__':
    unittest.main()
