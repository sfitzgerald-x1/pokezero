"""CompileStagger: rank 0 compiles first, then the other ranks at most ``slots`` at once (host-local flocks)."""
import tempfile
import threading
import time
import unittest

from gpu_engine.compile_stagger import CompileStagger


class CompileStaggerTests(unittest.TestCase):
    def test_rank0_first_then_at_most_slots_at_once(self):
        with tempfile.TemporaryDirectory() as directory:
            events, active, peak = [], [0], [0]
            lock = threading.Lock()

            def rank(r):
                with CompileStagger(directory, r, 2, key=('layout', 5000)) as stagger:
                    with lock:
                        events.append(('start', r))
                        active[0] += 1
                        peak[0] = max(peak[0], active[0])
                    time.sleep(0.3 if r == 0 else 0.2)
                    with lock:
                        active[0] -= 1
                        events.append(('end', r))
                self.assertGreaterEqual(stagger.report['compile_seconds'], 0.2)

            threads = [threading.Thread(target=rank, args=(r,)) for r in (3, 2, 1, 0)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
            self.assertEqual(events[:2], [('start', 0), ('end', 0)])
            self.assertEqual(sorted(r for kind, r in events if kind == 'start'), [0, 1, 2, 3])
            self.assertLessEqual(peak[0], 2)

    def test_a_new_key_waits_for_its_own_rank0_compile(self):
        with tempfile.TemporaryDirectory() as directory:
            with CompileStagger(directory, 0, None, key='a'):
                pass
            begin = time.perf_counter()
            with CompileStagger(directory, 1, None, key='a') as s:
                pass
            self.assertLess(time.perf_counter() - begin, 1.0)
            with CompileStagger(directory, 1, None, key='b', wait_seconds=0.2) as s:
                pass
            self.assertGreaterEqual(s.report['waited_for_rank0_seconds'], 0.2)

    def test_slots_must_be_positive(self):
        with self.assertRaises(ValueError):
            CompileStagger('/tmp', 0, 0)


if __name__ == '__main__':
    unittest.main()
