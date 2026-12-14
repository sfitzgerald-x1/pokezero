"""The GPU-only case of the per-rank state digests; tests/test_v2_rank_state.py covers everything that runs on a CPU.

This module runs only on a machine with CUDA, and no routine workflow selects it: the CPU workflows' strict runner
refuses any skip, and on a CPU this case can only skip. It is a required pass in the launch qualification of any run
that uses rank-state digests.
"""
import unittest

try:
    import torch
except ImportError:
    torch = None

from pokezero import v2_rank_state as rs


class DigestCoverageTests(unittest.TestCase):
    """What the digest does not cover: the device."""
    @unittest.skipIf(torch is None or not torch.cuda.is_available(), 'needs CUDA')
    def test_the_device_is_not_covered(self):
        value = torch.arange(4, dtype=torch.float32)
        self.assertEqual(rs.digest(value), rs.digest(value.cuda()))


if __name__ == '__main__':
    unittest.main()
