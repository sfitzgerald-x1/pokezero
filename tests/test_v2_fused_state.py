from contextlib import redirect_stderr
from copy import deepcopy
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gpu_engine import v2_distributed, v2_fused
from pokezero import v2_fused_state as state
from pokezero.v5_deferred_evaluation import evaluation_declaration_path, read_evaluation_declaration
from pokezero.v5_run import _json, _sha


def report(iteration, digest):
    return dict(iteration=iteration, snapshot=dict(iteration=iteration, checkpoint_sha256=digest),
                ranks=[dict(rows=100)])


class CampaignPrefixTests(unittest.TestCase):
    def test_cooldown_requires_disjoint_committed_addresses(self):
        def batch(start):
            return dict(games=dict(game_count=5, stream_start=start, identity_seed_start=start, team_start=start),
                        constructor_seed=start, sampling_seed=start, gender_root_start=start)

        committed = [[batch(10)]]
        state.verify_disjoint_campaign_addresses(committed, [[batch(20)]])
        for name in ('stream_start', 'identity_seed_start', 'team_start',
                     'constructor_seed', 'sampling_seed', 'gender_root_start'):
            child = batch(20)
            target = child['games'] if name in child['games'] else child
            target[name] = 10
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'reuses a committed or reserved parent'):
                state.verify_disjoint_campaign_addresses(committed, [[child]])

    def test_pre_adoption_and_successor_dispatches_keep_their_bound_declarations(self):
        original = {'run_id': 'lineage', 'iterations': [[1]]}
        successor = {'run_id': 'lineage', 'iterations': [[1], [2]]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'declaration.json').write_text(_json(original))
            successor_digest = _sha(successor)
            path = evaluation_declaration_path(root, successor_digest)
            path.parent.mkdir(parents=True)
            path.write_text(_json(successor))
            self.assertEqual(read_evaluation_declaration(root, _sha(original)), original)
            self.assertEqual(read_evaluation_declaration(root, successor_digest), successor)
            path.write_text(_json(original))
            with self.assertRaisesRegex(ValueError, 'declaration differs'):
                read_evaluation_declaration(root, successor_digest)

    def test_adoption_binds_committed_addresses_and_learner_identity(self):
        original = dict(run_id='lineage', pool_sha256='a' * 64, train={'epochs': 2},
                        iterations=[[{'games': dict(team_start=i * 40_000, identity_seed_start=i * 20_000)}]
                                    for i in range(250)])
        successor = dict(deepcopy(original), pool_sha256='b' * 64,
                         iterations=deepcopy(original['iterations'][:100]) + [[] for _ in range(4900)])
        saved = dict(round_ledger=dict(completed_rounds=100, schema=state.SCHEMA),
                     declaration_sha256=hashlib.sha256(_json(original).encode()).hexdigest())
        state.verify_campaign_prefix(original, successor, saved)
        changed = deepcopy(successor)
        changed['iterations'][99][0]['games']['team_start'] += 1
        with self.assertRaisesRegex(ValueError, 'changes a committed game'):
            state.verify_campaign_prefix(original, changed, saved)
        with self.assertRaisesRegex(ValueError, 'learner policy'):
            state.verify_campaign_prefix(original, dict(successor, train={'epochs': 3}), saved)
        with self.assertRaisesRegex(ValueError, 'original campaign declaration'):
            state.verify_campaign_prefix(dict(original, run_id='other'), successor, saved)


class FusedStateTests(unittest.TestCase):
    def test_resume_ignores_and_replaces_uncommitted_tail(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            first = report(0, 'first')
            end = state.append_round(out, 0, first, 'proof1')
            pointer = dict(schema=state.SCHEMA, committed_bytes=end, completed_rounds=1,
                           initializer={'iteration': -1}, latest_snapshot=first['snapshot'])
            manifest = out / 'state.json'
            manifest.write_text(json.dumps({'round_ledger': pointer}))
            state.append_round(out, end, report(1, 'orphan'), 'orphan-proof')
            resumed = state.read_state(out, include_full_reports=False)
            self.assertEqual(len(resumed['reports']), 1)
            self.assertNotIn('ranks', resumed['reports'][0])
            self.assertEqual(resumed['checkpoint_encoding_receipts'], {'first': 'proof1'})

            second = report(1, 'second')
            new_end = state.append_round(out, end, second, 'proof2')
            pointer.update(committed_bytes=new_end, completed_rounds=2, latest_snapshot=second['snapshot'])
            manifest.write_text(json.dumps({'round_ledger': pointer}))
            resumed = state.read_state(out)
            self.assertEqual(resumed['reports'], [first, second])
            self.assertEqual(resumed['checkpoint_encoding_receipts'], {'first': 'proof1', 'second': 'proof2'})
            self.assertEqual((out / state.REPORTS).stat().st_size, new_end)

            with (out / state.REPORTS).open('r+b') as stream:
                stream.truncate(new_end - 1)
            with self.assertRaisesRegex(ValueError, 'truncated committed'):
                state.read_state(out)

    def test_stale_writer_cannot_truncate_a_committed_round(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            first = report(0, 'first')
            with state.commit_guard(out, 0, 0):
                end = state.append_round(out, 0, first, 'proof')
                (out / 'state.json').write_text(json.dumps(dict(round_ledger={
                    'committed_bytes': end, 'completed_rounds': 1,
                })))
            before = (out / state.REPORTS).read_bytes()
            with self.assertRaisesRegex(ValueError, 'another writer'):
                with state.commit_guard(out, 0, 0):
                    state.append_round(out, 0, report(0, 'stale'), 'stale-proof')
            self.assertEqual((out / state.REPORTS).read_bytes(), before)

    def test_launcher_and_worker_refuse_a_nested_mount_alias_before_writes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent, alias = root / 'parent', root / 'alias'
            parent.mkdir()
            alias.mkdir()
            original = parent / 'state.json'
            original.write_text('untouched')
            out = alias / 'nested'
            options = ['--config', 'unused', '--reference-run', 'unused', '--out', str(out),
                       '--lr-start', 'sqrt', '--lr-warmup-updates', '2', '--campaign-anneal',
                       '--cooldown-child', str(parent), '--cooldown-parent-sha256', 'b' * 64]
            identity = state._directory_identity
            launchers = ((v2_fused.main, []), (v2_distributed.main, ['--ranks', '4', '--timeout-seconds', '60']))
            with patch.object(state, '_directory_identity', side_effect=lambda path: identity(parent if path == alias else path)):
                for launch, launcher_options in launchers:
                    with self.assertRaisesRegex(ValueError, 'distinct, non-nested'):
                        launch([*launcher_options, *options])
            mounts = {Path('/'): ('8:1', Path('/')), alias: ('8:1', parent / 'artifacts')}
            with patch.object(state, '_mount_paths', return_value=mounts):
                for launch, launcher_options in launchers:
                    with self.assertRaisesRegex(ValueError, 'distinct, non-nested'):
                        launch([*launcher_options, *options])
            options[options.index('--cooldown-child')] = '--cooldown-ch'
            options[options.index('--out') + 1] = str(parent)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                v2_distributed.main([*launchers[1][1], *options])
            self.assertFalse(out.exists())
            self.assertEqual(list(parent.iterdir()), [original])
            self.assertEqual(original.read_text(), 'untouched')

    def test_receipt_requires_parent_arguments_even_before_first_commit(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            receipt = out / state.PARENT_RECEIPT
            receipt.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'original parent arguments'):
                v2_fused.main(['--config', 'unused', '--reference-run', 'unused', '--out', str(out)])
            self.assertEqual(list(out.iterdir()), [receipt])



def compact_run(root, rounds, contract, *, campaign=None, parent=None):
    """A committed compact run with `rounds` rounds (the source of a branch)."""
    root.mkdir(parents=True, exist_ok=True)
    end = 0
    reports = []
    for index in range(rounds):
        row = dict(iteration=index, snapshot=dict(iteration=index, checkpoint=f'artifacts/train-{index}.pt',
                                                   checkpoint_sha256=f'{index + 1:064x}'),
                   training=dict(steps=10 * (index + 1)), ranks=[dict(rows=100)])
        if campaign is not None:
            row['training']['campaign_schedule'] = campaign
        reports.append(row)
        end = state.append_round(root, end, row, dict(path=f'/out/artifacts/train-{index}.pt.encoding.json',
                                                      sha256=f'{index:064x}'))
    pointer = dict(row_order='file', declaration_sha256='d' * 64, lr_start=dict(scaling='sqrt', warmup_updates=2),
                   distribution=contract, segment_job='source-job:1',
                   round_ledger=dict(schema=state.SCHEMA, committed_bytes=end, completed_rounds=rounds,
                                     initializer=dict(iteration=-1), latest_snapshot=reports[-1]['snapshot']))
    if campaign is not None:
        pointer['campaign_schedule'] = campaign
    if parent is not None:
        pointer['cooldown_parent'] = parent
    (root / 'state.json').write_text(json.dumps(pointer))
    return reports


class BranchTests(unittest.TestCase):
    """2026-12-01 R2 forks: a new output branched from a committed mid-run round of a live source run."""

    contract = dict(schema='v2-fused-distributed.v1', world_size=4, declared=dict(recipe='R2x1', learner_dropout=0.))

    def arm(self, **extra):
        return dict(self.contract, declared=dict(self.contract['declared'], branch=dict(rounds=3), **extra))

    def test_branch_copies_the_committed_prefix_and_never_writes_the_source(self):
        with TemporaryDirectory() as directory:
            source, out = Path(directory, 'source'), Path(directory, 'out')
            parent = dict(snapshot=dict(iteration=99), origin=[1, 2, 3])
            reports = compact_run(source, 5, self.contract, campaign=dict(hold=1), parent=parent)
            # An uncommitted tail in the source is ignored.
            state.append_round(source, (source / state.REPORTS).stat().st_size, dict(iteration=5), 'orphan')
            before = {path.name: path.read_bytes() for path in source.iterdir()}
            out.mkdir()
            contract = self.arm(loss_override=dict(entropy_coefficient=0.00735, uniform_kl_coefficient=0.))
            published = []
            receipt = state.write_branch(out, source, 3, f'{3:064x}', contract=contract, parent_binding=parent,
                                         segment_job='arm-job:1', publish_parent=lambda: published.append(True))
            self.assertEqual(published, [True])
            self.assertEqual({path.name: path.read_bytes() for path in source.iterdir()}, before)
            self.assertEqual(receipt['rounds'], 3)
            self.assertEqual(receipt['overrides'], dict(branch=dict(rounds=3), loss_override=dict(
                entropy_coefficient=0.00735, uniform_kl_coefficient=0.)))
            self.assertEqual(receipt['source_contract'], self.contract)
            branched = state.read_state(out)
            self.assertEqual(branched['reports'], [dict(r) for r in reports[:3]])
            self.assertEqual(branched['snapshots'][-1], reports[2]['snapshot'])
            self.assertEqual(branched['distribution'], contract)
            self.assertEqual((branched['segment_job'], branched['cooldown_parent'], branched['campaign_schedule']),
                             ('arm-job:1', parent, dict(hold=1)))
            self.assertEqual(branched['checkpoint_encoding_receipts'][f'{3:064x}']['sha256'], f'{2:064x}')
            prefix = (source / state.REPORTS).read_bytes()[:branched['round_ledger']['committed_bytes']]
            self.assertEqual((out / state.REPORTS).read_bytes(), prefix)
            # The output appends after the prefix like any committed run.
            end = state.append_round(out, len(prefix), dict(iteration=3, snapshot=dict(iteration=3)), 'own')
            self.assertGreater(end, len(prefix))
            self.assertEqual(state.read_branch(out, source=source, rounds=3, checkpoint_sha256=f'{3:064x}',
                                               contract=contract)['prefix_sha256'],
                             hashlib.sha256(prefix).hexdigest())
            self.assertEqual(state.branch_owner(receipt, out, 2), source.resolve())
            self.assertEqual(state.branch_owner(receipt, out, 3), out)
            self.assertEqual(state.branch_owner(None, out, 0), out)
            with self.assertRaisesRegex(ValueError, 'branch arguments differ'):
                state.read_branch(out, source=source, rounds=4, checkpoint_sha256=f'{4:064x}', contract=contract)
            with self.assertRaisesRegex(ValueError, 'original --branch-from'):
                state.read_branch(out)
            with self.assertRaisesRegex(ValueError, 'already holds a committed pointer'):
                state.write_branch(out, source, 3, f'{3:064x}', contract=contract, parent_binding=parent)

    def test_branch_refuses_contract_checkpoint_or_round_changes(self):
        with TemporaryDirectory() as directory:
            source = Path(directory, 'source')
            compact_run(source, 4, self.contract)

            def attempt(name, rounds=2, sha=f'{2:064x}', contract=None, parent=None):
                out = Path(directory, name); out.mkdir()
                return state.write_branch(out, source, rounds, sha, contract=contract or self.arm(), parent_binding=parent)

            with self.assertRaisesRegex(ValueError, 'beyond its declared overrides'):
                attempt('a', contract=self.arm(learner_dropout=0.1))
            with self.assertRaisesRegex(ValueError, 'beyond its declared overrides'):
                attempt('b', contract=dict(self.arm(), global_batch_size=1024))
            with self.assertRaisesRegex(ValueError, 'not the committed snapshot'):
                attempt('c', sha=f'{3:064x}')
            with self.assertRaisesRegex(ValueError, 'must be committed'):
                attempt('d', rounds=5, sha=f'{5:064x}')
            with self.assertRaisesRegex(ValueError, 'cooldown parent binding'):
                attempt('e', parent=dict(snapshot=1))
            for name in 'abcde':
                self.assertEqual(list(Path(directory, name).iterdir()), [])
            receipt = attempt('f', contract=self.arm(row_permutation=dict(seed=1)))
            self.assertEqual(receipt['overrides']['row_permutation'], dict(seed=1))
            self.assertNotIn('geometry', receipt['overrides'])
            self.assertNotIn('campaign_schedule', json.loads(Path(directory, 'f', 'state.json').read_text()))
            # 2026-12-02: a branch may run on another rank geometry (recorded) and with the item-2 options.
            item2 = dict(cap_as_tie='CAPPED_IS_TIE_OUTCOME_0_ELIGIBLE', loop_telemetry='v1')
            two = dict(self.arm(**item2), world_size=2, local_batch_size=1024)
            receipt = attempt('g', contract=two)
            self.assertEqual(receipt['overrides']['geometry'], dict(world_size=2, local_batch_size=1024))
            self.assertEqual(receipt['overrides']['loop_telemetry'], item2['loop_telemetry'])
            self.assertEqual(state.read_branch(Path(directory, 'g'), source=source, rounds=2,
                                               checkpoint_sha256=f'{2:064x}', contract=two)['rounds'], 2)
            with self.assertRaisesRegex(ValueError, 'branch arguments differ'):
                state.read_branch(Path(directory, 'g'), source=source, rounds=2, checkpoint_sha256=f'{2:064x}',
                                  contract=dict(two, world_size=1))
            # 2026-12-03: a branch may warm-start the v5 calculator layer (recorded as an override).
            v5 = self.arm(**item2, v5_calc=dict(version='pokezero.v5_calc_model.1', width=512))
            receipt = attempt('h', contract=v5)
            self.assertEqual(receipt['overrides']['v5_calc'], v5['declared']['v5_calc'])
            self.assertEqual(state.read_branch(Path(directory, 'h'), source=source, rounds=2,
                                               checkpoint_sha256=f'{2:064x}', contract=v5)['rounds'], 2)

    def test_unbranched_committed_output_cannot_become_a_branch(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'state.json').write_text('{}')
            self.assertIsNone(state.read_branch(out))
            with self.assertRaisesRegex(ValueError, 'cannot become a branch'):
                state.read_branch(out, source=out, rounds=1, checkpoint_sha256='a' * 64, contract=self.arm())

if __name__ == '__main__':
    unittest.main()
