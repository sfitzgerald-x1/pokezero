"""The December launch qualification's refusals, through ``v2_fused.main`` on four gloo CPU ranks.

Each case refuses BEFORE THE LEARNER TOUCHES A GPU: ``v2_trainer.create`` (which places a new learner on its device),
``v2_trainer.load_checkpoint`` (which restores one onto its device) and ``torch.cuda._lazy_init`` (through which every
CUDA tensor and call initialises the device) are all patched to raise, and a case passes only if the named refusal is
raised instead. ``prepare`` is patched to return a fixture plan, so these tests do NOT show that material preparation
leaves the GPU untouched: the claim is "refuses before the learner touches a GPU", not "before any process does".

Every case has a control: the same inputs without the change pass every check named here and reach the restore,
so the refusal is caused by the change and by nothing else in the fixture.
"""
from dataclasses import asdict, replace
from datetime import timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from gpu_engine import v2_fused
from gpu_engine.v2_distributed import Distribution
from pokezero import checkpoint_self_moves, v2_fused_state, v2_trainer, v5_run

MODE = 'fixed-role-fp32-v1'


class TouchedLearnerDevice(Exception):
    """Raised by the patched device entry points: reaching one means the case did not refuse in time."""


class ReachedRestore(Exception):
    """Raised by the patched restore in the controls: every check before the restore passed."""


def refuses(checks, action, pattern):
    try:
        action()
    except Exception as error:   # noqa: BLE001 - any other outcome is a failed assertion, never a test error
        checks.assertIsInstance(error, ValueError, f'expected a refusal, got {type(error).__name__}: {error}')
        checks.assertRegex(str(error), pattern)
    else:
        checks.fail(f'expected a refusal matching {pattern!r}')


def reaches_restore(checks, action):
    try:
        action()
    except ReachedRestore:
        return
    except Exception as error:   # noqa: BLE001
        checks.fail(f'the control did not reach the restore: {type(error).__name__}: {error}')
    checks.fail('the control returned without reaching the restore')


class Fixture:
    """One rank's view of a fixture run: plan, initializer snapshot, a real checkpoint, and a writer for state.json."""
    def __init__(self, root, rank, distribution, *, layers=3, expert_width=512, compact=False):
        from test_v2_trainer import configurations
        model, loss, train = configurations(batch_size=2048 if compact else 4)
        self.model = replace(model, width=512, layers=layers, attention_heads=8, expert_width=expert_width,
                             value_hidden=(512, 512))
        self.declaration = {'fixture': 'launch-refusals', 'layers': layers, 'expert_width': expert_width}
        self.plan = SimpleNamespace(model=self.model, loss=loss, train=train, self_moves=True, evaluation=None,
                                    iterations=(), games=(), compact=compact, manifest=lambda: self.declaration)
        self.root, self.rank, self.distribution = root, rank, distribution

    def context(self):
        return dict(plan=self.plan, declared={}, preparation_seconds=0)

    def main(self, out, argv, events, contract_probe=None):
        base = ['--reference-run', str(self.root), '--torch-memory-fraction', '0', '--out', str(out)]
        patches = [patch.object(v2_fused, 'prepare', side_effect=lambda _args: self.context()),
                   patch.object(checkpoint_self_moves, 'verified_run', return_value=(None, None, events)),
                   patch.object(v2_trainer, 'create', side_effect=TouchedLearnerDevice('v2_trainer.create')),
                   patch.object(torch.cuda, '_lazy_init', side_effect=TouchedLearnerDevice('torch.cuda init')),
                   patch.object(v2_trainer, 'load_checkpoint', side_effect=ReachedRestore('v2_trainer.load_checkpoint'))]
        if contract_probe is not None:
            patches.append(patch.object(Distribution, 'check_resume', autospec=True, side_effect=contract_probe))
        for p in patches:
            p.start()
        try:
            return v2_fused.main([*argv, *base], distribution=self.distribution)
        finally:
            for p in reversed(patches):
                p.stop()


class Probe(Exception):
    pass


def captured_contract(fixture, out, argv, events):
    """The contract main() binds for these arguments, read at check_resume and then abandoned."""
    seen = {}

    def probe(self, _binding):
        seen['contract'] = self.contract
        raise Probe('contract probe')
    try:
        fixture.main(out, argv, events, contract_probe=probe)
    except Probe:
        pass
    except ValueError as error:   # the probe runs inside a rank-wide check, which reports it as a ValueError
        if 'contract probe' not in str(error):
            raise
    return seen['contract']


def snapshot(iteration, name, digest, model):
    return v5_run.Snapshot(iteration, name, digest, f'actor-{iteration}.npz', f'{iteration + 2:x}' * 64,
                           v5_run._sha(model.metadata()))


def write_legacy_state(out, fixture, snap, contract, rank, distribution):
    if rank == 0:
        out.mkdir(exist_ok=True)
        v2_fused.write_json(out / 'state.json', dict(snapshots=[asdict(snap)], reports=[], row_order='file',
                            declaration_sha256=v5_run._sha(fixture.declaration), checkpoint_encoding_receipts={},
                            distribution=contract))
    distribution.barrier()


def write_compact_state(out, fixture, initial, latest, contract, rank, distribution, *, fixed):
    if rank == 0:
        out.mkdir(exist_ok=True)
        for name in ('state.json', v2_fused_state.REPORTS):
            (out / name).unlink(missing_ok=True)
        mode = dict(learner_token_backward=MODE) if fixed else {}
        report = dict(iteration=0, snapshot=asdict(latest), training=dict(mode=mode, steps=1, rows=1))
        end = v2_fused_state.append_round(out, 0, report, None)
        v2_fused.write_json(out / 'state.json', dict(row_order='file', declaration_sha256=v5_run._sha(fixture.declaration),
                            distribution=contract, round_ledger=dict(schema=v2_fused_state.SCHEMA, committed_bytes=end,
                            completed_rounds=1, initializer=asdict(initial), latest_snapshot=asdict(latest))))
    distribution.barrier()


def _rank(rank, root):
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank, world_size=4,
                            timeout=timedelta(seconds=120))
    try:
        checks = unittest.TestCase()
        distribution = Distribution(rank, 4, dist.group.WORLD)
        checkpoint = root / 'train-0.pt'
        digest = v2_fused.sha(checkpoint)
        anchor, other = 'a' * 64, 'b' * 64

        # 1. Changed shape: a run declared at 512x3/512 cannot resume under the second registered shape.
        three = Fixture(root, rank, distribution)
        six = Fixture(root, rank, distribution, layers=6, expert_width=2048)
        initial = snapshot(-1, 'initial.pt', anchor, three.model)
        events = [{'kind': 'SNAPSHOT', 'payload': asdict(initial)}]
        out = root / 'shape'
        argv = ['--config', 'unused.json']
        write_legacy_state(out, three, snapshot(0, checkpoint.name, digest, three.model), None, rank, distribution)
        contract = captured_contract(three, out, argv, events)
        write_legacy_state(out, three, snapshot(0, checkpoint.name, digest, three.model), contract, rank, distribution)
        refuses(checks, lambda: six.main(out, argv, events), 'initial snapshot model differs from plan')
        reaches_restore(checks, lambda: three.main(out, argv, events))

        # 2. Changed learner dropout on an ordinary resume: the contract differs, so the resume refuses.
        out = root / 'dropout'
        original = ['--config', 'unused.json', '--learner-dropout', '0.1']
        write_legacy_state(out, three, snapshot(0, checkpoint.name, digest, three.model), None, rank, distribution)
        contract = captured_contract(three, out, original, events)
        checks.assertEqual(contract['declared'].get('learner_dropout'), 0.1)
        write_legacy_state(out, three, snapshot(0, checkpoint.name, digest, three.model), contract, rank, distribution)
        for changed in (['--config', 'unused.json', '--learner-dropout', '0.0'], ['--config', 'unused.json']):
            refuses(checks, lambda: three.main(out, changed, events),
                    'resume requires identical source/runtime/rank/game/batch contract')
        reaches_restore(checks, lambda: three.main(out, original, events))

        # Fixed-reduction cases: a compact four-rank run started fixed from the scratch initializer `anchor`.
        fixed = Fixture(root, rank, distribution, compact=True)
        initial = snapshot(-1, 'initial.pt', anchor, fixed.model)
        latest = snapshot(0, checkpoint.name, digest, fixed.model)
        events = [{'kind': 'SNAPSHOT', 'payload': asdict(initial)}]
        packet = ['--declaration', 'unused.json', '--require-resume', '--learner-token-backward', MODE, anchor,
                  '--fixed-token-startup']
        out = root / 'fixed'
        placeholder = dict(declared=dict(learner_token_backward=MODE, fixed_token_startup_sha256=anchor))
        write_compact_state(out, fixed, initial, latest, placeholder, rank, distribution, fixed=True)
        contract = captured_contract(fixed, out, packet, events)
        checks.assertEqual((contract['declared'].get('learner_token_backward'),
                            contract['declared'].get('fixed_token_startup_sha256')), (MODE, anchor))
        write_compact_state(out, fixed, initial, latest, contract, rank, distribution, fixed=True)

        # 3. Changed anchor: the startup anchor must be the initializer the run started from.
        changed = [*packet[:-2], other, '--fixed-token-startup']
        refuses(checks, lambda: fixed.main(out, changed, events),
                'fixed startup requires the original reference checkpoint SHA-256')
        # 4. Fixed mode off on a fixed run: the contract no longer declares it, so the resume refuses.
        refuses(checks, lambda: fixed.main(out, ['--declaration', 'unused.json', '--require-resume'], events),
                'resume requires identical source/runtime/rank/game/batch contract')
        reaches_restore(checks, lambda: fixed.main(out, packet, events))

        # 5. Off-to-fixed adoption at a checkpoint other than the last committed one refuses.
        out = root / 'adoption'
        adopt = ['--declaration', 'unused.json', '--require-resume', '--learner-token-backward', MODE]
        write_compact_state(out, fixed, initial, latest, dict(declared={}), rank, distribution, fixed=False)
        contract = captured_contract(fixed, out, [*adopt, digest], events)
        write_compact_state(out, fixed, initial, latest, dict(contract, declared={
            k: v for k, v in contract['declared'].items() if k != 'learner_token_backward'}), rank, distribution, fixed=False)
        refuses(checks, lambda: fixed.main(out, [*adopt, other], events),
                'learner token backward activation checkpoint differs from the committed cut')
        reaches_restore(checks, lambda: fixed.main(out, [*adopt, digest], events))
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, 'torch required')
class LaunchRefusalTests(unittest.TestCase):
    """Five refusals, each before the learner touches a GPU, on four gloo CPU ranks (see the module docstring)."""
    def test_five_refusals_before_the_learner_touches_a_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from test_v2_trainer import configurations
            model, loss, train = configurations()
            v2_trainer.save_checkpoint(root / 'train-0.pt', v2_trainer.create(model, loss, train, enable_v5=True,
                                                                              device='cpu', self_moves=True))
            try:
                torch.multiprocessing.spawn(_rank, args=(root,), nprocs=4, join=True)
            except torch.multiprocessing.ProcessRaisedException as error:
                if 'AssertionError' in str(error):
                    self.fail(f'a rank failed an assertion:\n{error}')
                raise


if __name__ == '__main__':
    unittest.main()
