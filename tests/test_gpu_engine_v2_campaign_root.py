import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pokezero.v2_fused_state import REPORTS, SCHEMA, read_state, verify_adopted_dispatches
from scripts.prepare_v2_campaign_root import prepare


def write(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_doc(root, relative, value):
    return write(root, relative, json.dumps(value).encode())


def fixture(root):
    declaration = write_doc(root, 'declaration.json', {'train_both_seats': True})
    write_doc(root, 'route-stop-authority.json', {'enabled': True})
    write_doc(root, 'evaluation-stop.json', {'payload': {}, 'signature': 'bound-by-runtime'})
    reports = []
    milestones = {}
    for index in range(100):
        archive = f'artifacts/a{index}.npz'
        checkpoint = f'artifacts/c{index}.pt'
        actor = write(root, archive, str(index).encode())
        checkpoint_sha = hashlib.sha256(checkpoint.encode()).hexdigest()
        snapshot = dict(iteration=index, archive=archive, archive_sha256=actor,
                        checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha)
        report = dict(report=dict(iteration=index, snapshot=snapshot), encoding_receipt=None)
        reports.append(json.dumps(report).encode() + b'\n')
        if index in (49, 99):
            games = (index + 1) * 20_000
            write(root, checkpoint, checkpoint.encode())
            write_doc(root, checkpoint + '.encoding.json', {'checkpoint_sha256': checkpoint_sha})
            dispatch = dict(request=dict(declared_games=games, declaration_sha256=declaration,
                                         snapshot=snapshot),
                            full_checkpoint=dict(path=checkpoint, sha256=checkpoint_sha))
            milestones[str(games)] = write_doc(root, f'artifacts/cpu-panels/{games}/request.json', dispatch)
    prefix = b''.join(reports)
    write(root, REPORTS, prefix + b'UNCOMMITTED')
    state = write_doc(root, 'state.json', dict(declaration_sha256=declaration, round_ledger=dict(
        schema=SCHEMA, initializer={}, latest_snapshot=snapshot, completed_rounds=100,
        committed_bytes=len(prefix))))
    binding = dict(state_sha256=state, declaration_sha256=declaration, checkpoint_sha256=checkpoint_sha,
                   milestone_sha256s=milestones)
    return binding, prefix


class CampaignRootTests(unittest.TestCase):
    def test_token_backward_resume_and_historical_cut_use_the_selected_round(self):
        from pokezero import v2_fused_state as state

        mode = state.FIXED_ROLE_FP32
        original = dict(world_size=4, declared=dict(recipe='R2x1'))
        active = dict(original, declared=dict(original['declared'], learner_token_backward=mode))
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'source'
            source.mkdir()
            end = 0
            for i, contract in enumerate((original, original, active)):
                snapshot = dict(iteration=i, checkpoint_sha256=f'{i+1:064x}')
                training = dict(mode={} if contract == original else dict(learner_token_backward=mode))
                report = dict(iteration=i, training=training, snapshot=snapshot)
                end = state.append_round(source, end, report, None)
                pointer = dict(distribution=contract, round_ledger=dict(schema=SCHEMA, committed_bytes=end,
                    completed_rounds=i+1, initializer=dict(iteration=-1), latest_snapshot=snapshot))
                write_doc(source, 'state.json', pointer)
                saved = read_state(source)
                parent = f'{2:064x}'
                if i >= 1:
                    self.assertEqual(state.token_backward_resume_contract(saved, mode, parent), active)
                    self.assertEqual(saved['distribution'], contract)
                else:
                    with self.assertRaisesRegex(ValueError, 'activation checkpoint'):
                        state.token_backward_resume_contract(saved, mode, parent)

            # Selecting the latest checkpoint as a new activation point on restart is a rebind.
            with self.assertRaisesRegex(ValueError, 'activation checkpoint'):
                state.token_backward_resume_contract(saved, mode, snapshot['checkpoint_sha256'])
            for rounds, contract, wrong in ((1, original, active), (2, original, active), (3, active, original)):
                digest = f'{rounds:064x}'
                out = Path(directory) / str(rounds)
                out.mkdir()
                with self.assertRaisesRegex(ValueError, 'changes the source training contract'):
                    state.write_branch(out, source, rounds, digest, contract=wrong)
                state.write_branch(out, source, rounds, digest, contract=contract)
                cut = read_state(out)
                self.assertEqual(cut['distribution'], contract)
                self.assertEqual(cut['snapshots'][-1]['checkpoint_sha256'], digest)
                if rounds == 1:
                    with self.assertRaisesRegex(ValueError, 'activation checkpoint'):
                        state.token_backward_resume_contract(cut, mode, parent)

            write_doc(source, 'state.json', dict(pointer, distribution=original))
            with self.assertRaisesRegex(ValueError, 'pointer and report disagree'):
                read_state(source)

    def _source(self, directory, modes, *, declared, latest=None):
        """A compact source whose round i reports token backward modes[i]; the pointer declares ``declared``."""
        from pokezero import v2_fused_state as state

        source = Path(directory) / 'source'
        source.mkdir()
        end = 0
        for i, mode in enumerate(modes):
            snapshot = dict(iteration=i, checkpoint_sha256=f'{i+1:064x}')
            training = dict(mode={} if mode is None else dict(learner_token_backward=mode))
            end = state.append_round(source, end, dict(iteration=i, training=training, snapshot=snapshot), None)
        contract = dict(world_size=4, declared=dict(recipe='R2x1', **({} if declared is None else
                                                                     dict(learner_token_backward=declared))))
        write_doc(source, 'state.json', dict(distribution=contract, round_ledger=dict(
            schema=SCHEMA, committed_bytes=end, completed_rounds=len(modes), initializer=dict(iteration=-1),
            latest_snapshot=snapshot if latest is None else latest)))
        return source

    def test_token_backward_declarations_in_reports_and_pointers_are_checked(self):
        from pokezero import v2_fused_state as state

        mode = state.FIXED_ROLE_FP32
        self.assertIsNone(state.token_backward({}))
        self.assertEqual(state.token_backward(dict(learner_token_backward=mode)), mode)
        with self.assertRaisesRegex(ValueError, 'unknown learner token backward declaration'):
            state.token_backward(dict(learner_token_backward='fixed-role-fp32-v2'))
        with TemporaryDirectory() as directory:
            source = self._source(directory, (mode, None), declared=mode)
            with self.assertRaisesRegex(ValueError, 'cannot drop the learner token backward'):
                state.committed_prefix(source, 2, f'{2:064x}')
        with TemporaryDirectory() as directory:
            other = dict(iteration=1, checkpoint_sha256=f'{9:064x}')
            source = self._source(directory, (None, None), declared=None, latest=other)
            with self.assertRaisesRegex(ValueError, 'selected snapshot differs from the committed pointer'):
                state.committed_prefix(source, 2, f'{2:064x}')
            self.assertEqual(state.committed_prefix(source, 1, f'{1:064x}')['latest_snapshot']['iteration'], 0)
        for modes, declared in (((None, mode), None), ((None, None), mode)):
            with self.subTest(modes=modes, declared=declared), TemporaryDirectory() as directory:
                source = self._source(directory, modes, declared=declared)
                with self.assertRaisesRegex(ValueError, 'selected report and source contract disagree'):
                    state.committed_prefix(source, 2, f'{2:064x}')
        with TemporaryDirectory() as directory:
            # A historical cut before activation is admitted; it does not carry the mode.
            source = self._source(directory, (None, mode), declared=mode)
            self.assertNotIn('learner_token_backward', state.committed_prefix(source, 1, f'{1:064x}'))
            self.assertEqual(state.committed_prefix(source, 2, f'{2:064x}')['learner_token_backward'], mode)

    def test_token_backward_resume_contract_refusals(self):
        from pokezero import v2_fused_state as state

        mode = state.FIXED_ROLE_FP32
        anchor = 'a' * 64
        contract = dict(declared=dict(learner_token_backward=mode, fixed_token_startup_sha256=anchor))
        report = dict(training=dict(mode=dict(learner_token_backward=mode)), snapshot=dict(checkpoint_sha256='b' * 64))
        good = dict(distribution=contract, reports=[report],
                    round_ledger=dict(completed_rounds=1, initializer=dict(iteration=-1, checkpoint_sha256=anchor)))
        self.assertEqual(state.token_backward_resume_contract(good, mode, anchor, startup=True), contract)
        with self.assertRaisesRegex(ValueError, 'unknown learner token backward declaration'):
            state.token_backward_resume_contract(good, 'fixed-role-fp32-v2', anchor, startup=True)
        with self.assertRaisesRegex(ValueError, 'requires a committed compact round'):
            state.token_backward_resume_contract(dict(good, reports=[]), mode, anchor, startup=True)
        with self.assertRaisesRegex(ValueError, 'requires a committed compact round'):
            state.token_backward_resume_contract(dict(good, round_ledger=dict(good['round_ledger'], completed_rounds=2)),
                                                 mode, anchor, startup=True)
        late = dict(good, reports=[dict(report, training=dict(mode={})), report],
                    round_ledger=dict(good['round_ledger'], completed_rounds=2))
        changed = (dict(good, round_ledger=dict(good['round_ledger'], initializer=dict(iteration=0, checkpoint_sha256=anchor))),
                   dict(good, round_ledger=dict(good['round_ledger'], initializer=dict(iteration=-1, checkpoint_sha256='c' * 64))),
                   dict(good, distribution=dict(declared=dict(contract['declared'], fixed_token_startup_sha256='c' * 64))),
                   dict(good, distribution=dict(declared=dict(fixed_token_startup_sha256=anchor))),
                   late)
        for bad in changed:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'fixed startup requires the original initializer'):
                state.token_backward_resume_contract(bad, mode, anchor, startup=True)

    def test_copies_committed_prefix_and_milestone_artifacts_to_a_fresh_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'parent'
            dest = root.with_name('successor')
            binding, prefix = fixture(root)
            result = prepare(root, dest, binding)
            self.assertEqual(result['committed_rounds'], 100)
            self.assertEqual(result['output'], str(dest.resolve()))
            self.assertEqual(read_state(dest), read_state(root))
            self.assertEqual((dest / REPORTS).read_bytes(), prefix)
            self.assertTrue((root / REPORTS).read_bytes().endswith(b'UNCOMMITTED'))
            for relative in ('artifacts/c49.pt.encoding.json', 'artifacts/c99.pt',
                             'artifacts/a0.npz', 'artifacts/cpu-panels/1000000/request.json',
                             'evaluation-stop.json'):
                self.assertEqual((dest / relative).read_bytes(), (root / relative).read_bytes())
            with self.assertRaises(FileExistsError):
                prepare(root, dest, binding)

    def test_adopted_dispatches_keep_the_original_signed_stop_binding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'parent'
            dest = root.with_name('successor')
            binding, _ = fixture(root)
            prepare(root, dest, binding)
            digests = [binding['milestone_sha256s'][str(games)] for games in (1_000_000, 2_000_000)]
            verify_adopted_dispatches(dest, digests)
            request = dest / 'artifacts/cpu-panels/2000000/request.json'
            request.unlink()
            with self.assertRaisesRegex(ValueError, 'original 2000000 dispatch is missing'):
                verify_adopted_dispatches(dest, digests)
            self.assertFalse(request.exists())
            request.write_bytes((root / request.relative_to(dest)).read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'original 2000000 dispatch differs'):
                verify_adopted_dispatches(dest, digests)

    def test_wrong_actor_digest_cannot_publish_a_partial_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'parent'
            dest = root.with_name('successor')
            binding, _ = fixture(root)
            write(root, 'artifacts/a17.npz', b'changed')
            with self.assertRaisesRegex(ValueError, 'parent artifact differs for a17'):
                prepare(root, dest, binding)
            self.assertFalse(dest.exists())
