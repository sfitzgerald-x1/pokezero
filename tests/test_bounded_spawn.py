"""tests/_bounded_spawn.py: ranks that exit return, a rank's failure propagates as torch reports it, and a rank that
never exits fails the test by name within the bound, is killed and leaves no live child.

Torch only (CPU, no process group). The rank functions are module-level so a spawned child can import them.
"""
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest

import torch
import torch.multiprocessing as mp

from _bounded_spawn import spawn_bounded
from _torch_state import torch_state_module_setup

# Restores Torch's thread count, deterministic mode, mkldnn flag and default dtype after this module, and refuses a
# changed inter-op thread count or float32 matmul precision (see _torch_state).
setUpModule = torch_state_module_setup()


def _rank_writes(rank, directory, token, extra):
    (Path(directory) / f'rank{rank}.txt').write_text(f'{rank} {token} {extra!r}')


def _rank_fails(rank):
    raise AssertionError(f'rank {rank} failed on purpose')


def _rank_exits_nonzero(rank):
    os._exit(3)


def _rank_never_exits(rank, directory):
    (Path(directory) / f'rank{rank}.started').touch()
    time.sleep(3600)


def _live_children():
    return {process.pid for process in multiprocessing.active_children()}


class BoundedSpawnTests(unittest.TestCase):
    def test_ranks_that_exit_cleanly_return_and_receive_their_arguments_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(spawn_bounded(self, _rank_writes, (directory, 'token', (1, 'two')), nprocs=2,
                                            seconds=120, describe='two clean ranks'))
            for rank in range(2):
                self.assertEqual((Path(directory) / f'rank{rank}.txt').read_text(), f"{rank} token (1, 'two')")

    def test_a_rank_that_raises_surfaces_as_process_raised_exception_with_its_text(self):
        with self.assertRaises(mp.ProcessRaisedException) as caught:
            spawn_bounded(self, _rank_fails, (), nprocs=2, seconds=120, describe='two failing ranks')
        self.assertIn('AssertionError', str(caught.exception))
        self.assertIn('failed on purpose', str(caught.exception))

    def test_a_rank_that_exits_nonzero_surfaces_as_process_exited_exception(self):
        with self.assertRaises(mp.ProcessExitedException) as caught:
            spawn_bounded(self, _rank_exits_nonzero, (), nprocs=1, seconds=120, describe='a rank exiting 3')
        self.assertEqual(caught.exception.exit_code, 3)

    def test_a_rank_that_never_exits_fails_by_name_within_the_bound(self):
        before = _live_children()
        with tempfile.TemporaryDirectory() as directory:
            started = time.monotonic()
            with self.assertRaises(self.failureException) as caught:
                spawn_bounded(self, _rank_never_exits, (directory,), nprocs=1, seconds=5,
                              describe='the never-exiting rank')
            elapsed = time.monotonic() - started
        message = str(caught.exception)
        self.assertIn('the never-exiting rank', message)
        self.assertIn('rank 0', message)
        self.assertIn('within 5 s', message)
        # The bound (5 s), the dump wait (2 s) and the reap (at most 10 s), with room for a slow spawn.
        self.assertLess(elapsed, 60)
        self.assertEqual(_live_children() - before, set())


if __name__ == '__main__':
    unittest.main()
