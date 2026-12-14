"""The coordinator's output lock (gpu_engine.v2_distributed): one coordinator, and the ranks it started, write an output
at a time.

The real coordinator main() runs with controlled child processes in place of ranks. Each child sleeps, may kill
itself, may leave a marker in a separate folder, then exits with a chosen code. Coordinators that must outlive the test
process's own state (a second coordinator, a killed coordinator, a launcher-held lock) run as separate processes
through a small driver.
"""
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from gpu_engine import v2_distributed

ROOT = Path(__file__).resolve().parents[1]
LOCK = v2_distributed.OUTPUT_LOCK

CHILD = r"""
import json, os, sys, time
plan = json.loads(sys.argv[1])
time.sleep(plan.get('sleep', 0))
if plan.get('kill_self'):
    os.kill(os.getpid(), 9)
if plan.get('done'):
    open(f"{plan['done']}-{plan['rank']}", 'w').close()
sys.exit(plan.get('code', 0))
"""

DRIVER = r"""
import json, os, sys
from pathlib import Path
from unittest.mock import patch
spec = json.loads(sys.argv[1])
import subprocess
import torch
from gpu_engine import v2_distributed
real = subprocess.Popen
spawned = []


def child(command, **kwargs):
    rank = int(command[command.index('--rank') + 1])
    spawned.append(rank)
    Path(spec['result'] + '.spawned').write_text(json.dumps(spawned))
    return real([sys.executable, '-c', spec['child'], json.dumps(dict(spec['plans'][rank], rank=rank))], **kwargs)


properties = [type('P', (), dict(uuid=f'{index:08x}-0000-0000-0000-000000000000'))() for index in range(2)]
argv = ['--ranks', '2', '--timeout-seconds', str(spec['timeout']), '--config', 'unused.json', '--reference-run',
        spec['out'], '--out', spec['out'], *spec['extra']]
with patch.object(v2_distributed.subprocess, 'Popen', side_effect=child), \
        patch.object(torch.cuda, 'device_count', return_value=2), \
        patch.object(torch.cuda, 'get_device_properties', side_effect=lambda index: properties[index]), \
        patch.object(v2_distributed, 'OUTPUT_LOCK_WAIT', spec['wait']):
    code = v2_distributed.main(argv)
try:
    held = os.fstat(9)
    fd9 = [held.st_dev, held.st_ino, held.st_rdev]
except OSError:
    fd9 = None
Path(spec['result']).write_text(json.dumps(dict(code=code, spawned=spawned, fd9=fd9)))
"""


def lock_free(out):
    """True when a new descriptor can take the output lock at once (and releases it again)."""
    fd = os.open(Path(out) / LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


@contextmanager
def holding(out):
    """Hold the output lock from this test process, as another coordinator would."""
    Path(out).mkdir(parents=True, exist_ok=True)
    fd = os.open(Path(out) / LOCK, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        yield fd
    finally:
        os.close(fd)


def snapshot(out):
    """Every entry under ``out`` with its bytes and modification time."""
    return {str(path.relative_to(out)): (path.read_bytes() if path.is_file() else None, path.lstat().st_mtime_ns)
            for path in sorted(Path(out).rglob('*'))}


def refusal_record(attempt='lock-r0'):
    return json.dumps(dict(codes={'0': 79, '1': 1}, attempt=attempt, world_size=2, wall_seconds=1.0,
                           gate_refusal=dict(refused=True), coordinator_exit=79))


@unittest.skipIf(torch is None, 'torch required')
class OutputLockTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp())
        self.out = self.scratch / 'out'
        self.marks = self.scratch / 'marks'
        self.marks.mkdir()
        self.spawned = []

    def tearDown(self):
        import shutil
        shutil.rmtree(self.scratch, ignore_errors=True)

    # -- running a coordinator ------------------------------------------------------------------------------------
    def coordinate(self, plans, *, extra=(), timeout=60, wait=None):
        """The real coordinator main() in this process, with controlled children."""
        real = subprocess.Popen
        self.spawned = []

        def child(command, **kwargs):
            rank = int(command[command.index('--rank') + 1])
            self.spawned.append(rank)
            return real([sys.executable, '-c', CHILD, json.dumps(dict(plans[rank], rank=rank))], **kwargs)
        argv = ['--ranks', '2', '--timeout-seconds', str(timeout), '--config', 'unused.json', '--reference-run',
                str(self.out), '--out', str(self.out), *extra]
        properties = [type('P', (), dict(uuid=f'{index:08x}-0000-0000-0000-000000000000'))() for index in range(2)]
        wait = v2_distributed.OUTPUT_LOCK_WAIT if wait is None else wait
        with patch.object(v2_distributed.subprocess, 'Popen', side_effect=child), \
                patch.object(torch.cuda, 'device_count', return_value=2), \
                patch.object(torch.cuda, 'get_device_properties', side_effect=lambda index: properties[index]), \
                patch.dict(os.environ, V2_RUN_NAME='lock-r1'), \
                patch.object(v2_distributed, 'OUTPUT_LOCK_WAIT', wait):
            return v2_distributed.main(argv)

    def driver(self, plans, *, extra=(), timeout=60, wait=5, shell=None):
        """The real coordinator main() in a separate process; ``shell`` wraps it as a launcher pod script would."""
        from _subproc_env import subproc_env
        result = self.scratch / f'result-{time.monotonic_ns()}.json'
        spec = dict(out=str(self.out), plans=plans, extra=list(extra), timeout=timeout, wait=wait, child=CHILD,
                    result=str(result))
        command = [sys.executable, '-c', DRIVER, json.dumps(spec)]
        if shell is not None:
            command = ['sh', '-c', shell, 'sh', *command]
        process = subprocess.Popen(command, cwd=ROOT, env=dict(subproc_env(), V2_RUN_NAME='lock-r2'),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return process, result

    def await_line(self, process, text, timeout=120):
        """Read the driver's stderr until a line containing ``text``; returns the lines read."""
        lines, deadline = [], time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = process.stderr.readline()
            if not line:
                break
            lines.append(line)
            if text in line:
                return lines
        self.fail(f'the driver never printed {text!r}:\n{"".join(lines)[-3000:]}')

    def finish(self, process, result, timeout=120):
        stdout, stderr = process.communicate(timeout=timeout)
        self.assertTrue(result.exists(), f'the driver wrote no result:\n{stderr[-3000:]}')
        return json.loads(result.read_text()), stderr

    # -- exclusion ------------------------------------------------------------------------------------------------
    def test_a_second_coordinator_is_refused_and_writes_nothing(self):
        for digests in ((), ('--rank-state-digests',)):
            with self.subTest(digests=bool(digests)):
                self.out = self.scratch / f'out-{len(digests)}'      # each case its own output
                first, first_result = self.driver([dict(sleep=6), dict(sleep=6)], extra=digests)
                deadline = time.monotonic() + 60
                while not Path(str(first_result) + '.spawned').exists():
                    self.assertLess(time.monotonic(), deadline, 'the first coordinator never started its ranks')
                    time.sleep(.2)
                time.sleep(.5)
                before = snapshot(self.out)
                code = self.coordinate([dict(), dict()], extra=digests, wait=1)
                self.assertEqual(code, v2_distributed.OUTPUT_LOCK_EXIT)
                self.assertEqual(self.spawned, [])
                after = snapshot(self.out)
                self.assertEqual({k: v for k, v in after.items() if not k.startswith('rank-')},
                                 {k: v for k, v in before.items() if not k.startswith('rank-')})
                outcome, _ = self.finish(first, first_result)
                self.assertEqual(outcome['code'], 0)

    def test_the_lock_outlives_a_killed_coordinator_until_the_last_rank_exits(self):
        done = self.marks / 'done'
        first, _ = self.driver([dict(sleep=6, done=str(done)), dict(sleep=8, done=str(done))])
        deadline = time.monotonic() + 60
        while not list(self.marks.parent.glob('result-*.spawned')):
            self.assertLess(time.monotonic(), deadline, 'the coordinator never started its ranks')
            time.sleep(.2)
        time.sleep(.5)
        first.send_signal(signal.SIGKILL)
        first.communicate(timeout=30)
        self.assertFalse(lock_free(self.out))                # the coordinator is gone; its ranks still hold it
        while not Path(f'{done}-0').exists():
            self.assertFalse(lock_free(self.out))
            time.sleep(.2)
        while not Path(f'{done}-1').exists():
            self.assertFalse(lock_free(self.out))            # one rank has exited, the last still holds it
            time.sleep(.2)
        deadline = time.monotonic() + 10
        while not lock_free(self.out):
            self.assertLess(time.monotonic(), deadline, 'the lock stayed held after the last rank exited')
            time.sleep(.2)

    def test_the_lock_is_released_on_every_exit_path(self):
        self.out.mkdir()
        cases = {
            'success': ([dict(), dict()], (), 0),
            'an ordinary rank failure': ([dict(code=1), dict(sleep=.3)], (), 1),
            'a killed rank': ([dict(kill_self=True), dict(sleep=.3)], (), 1),
            'the deadline': ([dict(sleep=30), dict(sleep=30)], (), 1),
        }
        for name, (plans, extra, expected) in cases.items():
            with self.subTest(name):
                timeout = 2 if name == 'the deadline' else 60
                self.assertEqual(self.coordinate(plans, extra=extra, timeout=timeout), expected)
                self.assertTrue(lock_free(self.out))
        with self.subTest('an admission refusal'):
            (self.out / 'rank-exit.json').write_text(refusal_record())
            self.assertEqual(self.coordinate([dict(), dict()], extra=('--rank-state-digests',)),
                             v2_distributed.GATE_REFUSAL_EXIT)
            self.assertTrue(lock_free(self.out))
            (self.out / 'rank-exit.json').unlink()
        with self.subTest('a freshness refusal'):
            (self.out / 'state.json').write_text('{}')
            self.assertEqual(self.coordinate([dict(), dict()], extra=('--rank-state-digests',)),
                             v2_distributed.OUTPUT_LOCK_EXIT)
            self.assertTrue(lock_free(self.out))
            (self.out / 'state.json').unlink()
        with self.subTest('a set-up error before any rank'):
            with patch.object(torch.cuda, 'device_count', return_value=3):
                try:
                    v2_distributed.main(['--ranks', '2', '--timeout-seconds', '60', '--config', 'unused.json',
                                         '--reference-run', str(self.out), '--out', str(self.out)])
                except ValueError as error:
                    self.assertIn('allocated CUDA devices', str(error))
                else:
                    self.fail('the set-up error did not occur')
            self.assertTrue(lock_free(self.out))

    # -- the wait, errors and precedence ---------------------------------------------------------------------------
    def test_a_busy_lock_is_waited_for_then_refused(self):
        with holding(self.out):
            start = time.monotonic()
            code = self.coordinate([dict(), dict()], wait=1.5)
            elapsed = time.monotonic() - start
        self.assertEqual(code, v2_distributed.OUTPUT_LOCK_EXIT)
        self.assertEqual(self.spawned, [])
        self.assertGreaterEqual(elapsed, 1.4)
        self.assertLess(elapsed, 10)

    def test_a_lock_released_within_the_wait_is_taken(self):
        self.out.mkdir(exist_ok=True)
        holder = subprocess.Popen([sys.executable, '-c', (
            'import fcntl, os, sys, time\n'
            'fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o644)\n'
            'fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
            'print("held", flush=True)\n'
            'time.sleep(1.5)\n'), str(self.out / LOCK)], stdout=subprocess.PIPE, text=True)
        self.assertEqual(holder.stdout.readline().strip(), 'held')
        self.assertEqual(self.coordinate([dict(), dict()], wait=10), 0)
        self.assertEqual(self.spawned, [0, 1])
        holder.wait(timeout=10)

    def test_the_wait_is_charged_against_the_execution_budget(self):
        self.out.mkdir(exist_ok=True)
        holder = subprocess.Popen([sys.executable, '-c', (
            'import fcntl, os, sys, time\n'
            'fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o644)\n'
            'fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
            'print("held", flush=True)\n'
            'time.sleep(2.5)\n'), str(self.out / LOCK)], stdout=subprocess.PIPE, text=True)
        self.assertEqual(holder.stdout.readline().strip(), 'held')
        start = time.monotonic()
        code = self.coordinate([dict(sleep=60), dict(sleep=60)], timeout=3, wait=10)
        elapsed = time.monotonic() - start
        holder.wait(timeout=10)
        self.assertEqual(code, 1)
        record = json.loads((self.out / 'rank-exit.json').read_text())
        self.assertEqual(record['codes'].get('deadline'), 124)
        self.assertLess(elapsed, 3 + 2.0)            # the 2.5 s wait came out of the 3 s budget, not on top of it

    def test_a_lock_error_fails_closed_and_is_not_retried(self):
        self.out.mkdir()
        calls = []

        def failing(fd, operation):
            calls.append(operation)
            raise OSError(errno.ENOLCK, 'No locks available')
        start = time.monotonic()
        with patch.object(v2_distributed.fcntl, 'flock', side_effect=failing):
            code = self.coordinate([dict(), dict()], wait=30)
        self.assertEqual(code, v2_distributed.OUTPUT_LOCK_EXIT)
        self.assertEqual((len(calls), self.spawned), (1, []))
        self.assertLess(time.monotonic() - start, 5)

    def test_a_linked_or_irregular_lock_path_is_refused(self):
        self.out.mkdir()
        elsewhere = self.scratch / 'elsewhere.lock'
        elsewhere.write_text('')
        (self.out / LOCK).symlink_to(elsewhere)
        self.assertEqual(self.coordinate([dict(), dict()], wait=1), v2_distributed.OUTPUT_LOCK_EXIT)
        self.assertEqual(self.spawned, [])
        (self.out / LOCK).unlink()
        (self.out / LOCK).mkdir()
        self.assertEqual(self.coordinate([dict(), dict()], wait=1), v2_distributed.OUTPUT_LOCK_EXIT)
        self.assertEqual(self.spawned, [])
        (self.out / LOCK).rmdir()
        os.mkfifo(self.out / LOCK)                     # opens read-write, but is not a regular file
        self.assertEqual(self.coordinate([dict(), dict()], wait=1), v2_distributed.OUTPUT_LOCK_EXIT)
        self.assertEqual(self.spawned, [])

    def test_an_admission_refusal_takes_precedence_over_a_busy_lock(self):
        with holding(self.out):
            (self.out / 'rank-exit.json').write_text(refusal_record())
            start = time.monotonic()
            code = self.coordinate([dict(), dict()], extra=('--rank-state-digests',), wait=30)
        self.assertEqual(code, v2_distributed.GATE_REFUSAL_EXIT)
        self.assertLess(time.monotonic() - start, 10)        # decided before waiting for the lock
        self.assertEqual(self.spawned, [])

    def test_admission_and_freshness_are_rechecked_under_the_lock(self):
        for name, publish, expected in (
                ('evidence published while waiting', lambda: (self.out / 'rank-exit.json').write_text(
                    refusal_record()), v2_distributed.GATE_REFUSAL_EXIT),
                ('state committed while waiting', lambda: (self.out / 'state.json').write_text('{}'),
                 v2_distributed.OUTPUT_LOCK_EXIT)):
            with self.subTest(name):
                for leftover in ('rank-exit.json', 'state.json'):
                    (self.out / leftover).unlink(missing_ok=True)
                with holding(self.out):
                    process, result = self.driver([dict(), dict()], extra=('--rank-state-digests',), wait=60)
                    self.await_line(process, 'waiting up to')   # it passed its first checks and now waits
                    publish()
                outcome, _ = self.finish(process, result)
                self.assertEqual((outcome['code'], outcome['spawned']), (expected, []))

    # -- the launcher's descriptor 9 ------------------------------------------------------------------------------
    LAUNCHER = 'exec 9>>"$0"; flock -n 9 || exit 70; "$@"; code=$?; echo "$code" > "$0.code"; sleep 3; exit $code'

    def test_a_resume_under_the_launchers_lock_is_unchanged(self):
        self.out.mkdir()
        (self.out / 'state.json').write_text('{}')
        shell = self.LAUNCHER.replace('"$0"', f'"{self.out / LOCK}"').replace('"$0.code"', f'"{self.marks / "code"}"')
        process, result = self.driver([dict(), dict()], extra=('--require-resume',), wait=0, shell=shell)
        deadline = time.monotonic() + 120
        while not (self.marks / 'code').exists():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.2)
        self.assertFalse(lock_free(self.out))        # the launcher's shell still holds it after the coordinator
        outcome, _ = self.finish(process, result)
        self.assertEqual((outcome['code'], outcome['spawned']), (0, [0, 1]))
        self.assertTrue(lock_free(self.out))

    def test_descriptor_9_does_not_decide_freshness(self):
        self.out.mkdir()
        (self.out / 'state.json').write_text('{}')
        shell = self.LAUNCHER.replace('"$0"', f'"{self.out / LOCK}"').replace('"$0.code"', f'"{self.marks / "code"}"')
        process, result = self.driver([dict(), dict()], extra=('--rank-state-digests',), wait=0, shell=shell)
        outcome, stderr = self.finish(process, result)
        self.assertEqual((outcome['code'], outcome['spawned']), (v2_distributed.OUTPUT_LOCK_EXIT, []))
        self.assertIn('found committed state', stderr)

    def test_an_unrelated_descriptor_9_is_left_alone(self):
        unrelated = self.scratch / 'unrelated'
        unrelated.write_text('kept')
        identity = unrelated.stat()
        shell = f'exec 9>>"{unrelated}"; exec "$@"'
        with holding(self.out):                      # the real lock is busy: borrowing fd 9 would not help
            process, result = self.driver([dict(), dict()], wait=1, shell=shell)
            outcome, _ = self.finish(process, result)
        self.assertEqual((outcome['code'], outcome['spawned']), (v2_distributed.OUTPUT_LOCK_EXIT, []))
        process, result = self.driver([dict(), dict()], wait=1, shell=shell)
        outcome, _ = self.finish(process, result)
        self.assertEqual((outcome['code'], outcome['spawned']), (0, [0, 1]))
        self.assertEqual(outcome['fd9'][:2], [identity.st_dev, identity.st_ino])   # still open on the same file
        self.assertEqual(unrelated.read_text(), 'kept')

    # -- set-up -------------------------------------------------------------------------------------------------
    def test_an_absent_output_is_created_and_the_lock_file_is_never_truncated(self):
        self.assertEqual(self.coordinate([dict(), dict()]), 0)
        self.assertTrue((self.out / LOCK).is_file())
        (self.out / LOCK).write_text('written by the launcher')
        self.assertEqual(self.coordinate([dict(), dict()]), 0)
        self.assertEqual((self.out / LOCK).read_text(), 'written by the launcher')

    def test_a_run_without_digests_is_otherwise_unchanged(self):
        self.out.mkdir()
        (self.out / 'state.json').write_text('{}')     # an unflagged relaunch still reaches its ranks (auto-resume)
        self.assertEqual(self.coordinate([dict(), dict()]), 0)
        self.assertEqual(self.spawned, [0, 1])
        record = json.loads((self.out / 'rank-exit.json').read_text())
        self.assertEqual(sorted(record), ['codes', 'wall_seconds', 'world_size'])
        self.assertTrue(lock_free(self.out))

    def test_the_lock_exit_is_its_own_code(self):
        self.assertEqual(v2_distributed.OUTPUT_LOCK_EXIT, 73)
        self.assertNotIn(v2_distributed.OUTPUT_LOCK_EXIT, (0, 1, 124, v2_distributed.GATE_REFUSAL_EXIT,
                                                           v2_distributed.CHECKPOINT_WRITE_EXIT,
                                                           v2_distributed.GPU_PREFLIGHT_EXIT))
        self.assertEqual(v2_distributed.OUTPUT_LOCK, '.resume.lock')   # the file the launcher's resume script locks
        self.assertEqual(v2_distributed.LAUNCHER_LOCK_FD, 9)
        self.assertEqual(v2_distributed.OUTPUT_LOCK_WAIT, 90)


if __name__ == '__main__':
    unittest.main()
